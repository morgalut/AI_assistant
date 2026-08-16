"""
Cross-document consistency checker.

The consistency layer validates that independently extracted documents
belong to the same patient/case.

Architecture:

    Extracted Documents
           │
           ▼
    DocumentIdentity[]
           │
           ▼
    ConsistencyChecker
           │
           ├── MRN
           ├── DOB
           ├── Patient Name
           └── Age (warning only)
           │
           ▼
    ConsistencyResult

This module is deterministic.

It must NOT:

- call an LLM;
- parse PDFs;
- make approval decisions;
- modify extracted facts;
- silently resolve material conflicts.

Important safety rule:

    Identity uncertainty must remain visible.

A material patient identity conflict is later consumed by the rule engine:

    Material Conflict
          ↓
    MANUAL_REVIEW
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Iterable

from app.domain.case import (
    ConflictSeverity,
    ConsistencyConflict,
    ConsistencyResult,
)
from app.domain.documents import DocumentType
from app.rules.config import ConsistencyConfig


# =============================================================================
# Input Model
# =============================================================================


@dataclass(frozen=True, slots=True)
class DocumentIdentity:
    """
    Patient/case identity extracted from one document.

    This is deliberately separate from ClinicalFacts.patient.

    Why?

    ClinicalFacts represents the normalized case-level view.

    Consistency checking needs the original per-document values:

        Prior Auth MRN = 847291
        CT MRN         = 847291
        Labs MRN       = 123456

    If those values were merged first, the conflict could disappear.

    Missing fields remain None.
    """

    document_id: str
    document_type: DocumentType

    patient_name: str | None = None
    date_of_birth: date | str | None = None
    mrn: str | None = None
    age: int | None = None


# =============================================================================
# Normalization Helpers
# =============================================================================


def normalize_mrn(value: str | None) -> str | None:
    """
    Normalize an MRN for deterministic comparison.

    Current prototype behavior:

        "847291"       -> "847291"
        " 847291 "     -> "847291"
        "MRN-847291"   -> "847291"
        "847-291"      -> "847291"

    We intentionally remove formatting characters.

    We do NOT perform fuzzy matching.
    """

    if value is None:
        return None

    normalized = "".join(
        character
        for character in value.strip()
        if character.isalnum()
    ).upper()

    # Common extraction may include an MRN prefix.
    if normalized.startswith("MRN"):
        normalized = normalized[3:]

    return normalized or None


def normalize_name(value: str | None) -> str | None:
    """
    Normalize patient names for deterministic comparison.

    Examples:

        "Margaret A. Johnson"
        "MARGARET A JOHNSON"
        "Margaret A Johnson"

    all normalize to approximately:

        "margaret a johnson"

    This handles formatting differences only.

    It deliberately does NOT perform:

        nickname matching,
        phonetic matching,
        edit-distance matching,
        LLM similarity.

    Those would require a separately defined policy.
    """

    if value is None:
        return None

    normalized = unicodedata.normalize(
        "NFKD",
        value,
    )

    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )

    normalized = normalized.casefold()

    normalized = re.sub(
        r"[^\w\s]",
        " ",
        normalized,
    )

    normalized = " ".join(
        normalized.split()
    )

    return normalized or None


def normalize_dob(
    value: date | str | None,
) -> str | None:
    """
    Normalize DOB to YYYY-MM-DD.

    Supported prototype formats:

        date(1952, 3, 15)
        "1952-03-15"
        "03/15/1952"
        "03-15-1952"

    Unsupported or invalid values return None.

    Date interpretation should normally happen during extraction /
    Pydantic validation. This helper exists only as a defensive boundary.
    """

    if value is None:
        return None

    if isinstance(value, date):
        return value.isoformat()

    raw = value.strip()

    if not raw:
        return None

    formats = (
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%m-%d-%Y",
    )

    from datetime import datetime

    for date_format in formats:
        try:
            parsed = datetime.strptime(
                raw,
                date_format,
            )

            return parsed.date().isoformat()

        except ValueError:
            continue

    return None


# =============================================================================
# Internal Comparison Helpers
# =============================================================================


def _group_values(
    identities: Iterable[DocumentIdentity],
    *,
    field_name: str,
    normalizer,
) -> dict[str, list[tuple[str, str]]]:
    """
    Group normalized values by their canonical representation.

    Returned structure:

        {
            "847291": [
                ("prior-auth-001", "847291"),
                ("ct-001", "847291"),
            ],
            "123456": [
                ("labs-001", "123456"),
            ],
        }

    Missing values are ignored here.

    Missing-field policy is handled separately.
    """

    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for identity in identities:
        raw_value = getattr(
            identity,
            field_name,
        )

        normalized = normalizer(raw_value)

        if normalized is None:
            continue

        grouped[normalized].append(
            (
                identity.document_id,
                str(raw_value),
            )
        )

    return dict(grouped)


def _build_conflict(
    *,
    field: str,
    severity: ConflictSeverity,
    grouped_values: dict[str, list[tuple[str, str]]],
    message: str,
) -> ConsistencyConflict:
    """
    Convert grouped conflicting values into the domain conflict model.
    """

    document_ids: list[str] = []
    values: list[str] = []

    for normalized_value in sorted(grouped_values):
        entries = grouped_values[normalized_value]

        for document_id, raw_value in sorted(entries):
            document_ids.append(document_id)
            values.append(raw_value)

    return ConsistencyConflict(
        field=field,
        severity=severity,
        document_ids=document_ids,
        values=values,
        message=message,
    )


def _configured_severity(
    *,
    field: str,
    config: ConsistencyConfig | None,
    default: ConflictSeverity,
) -> ConflictSeverity:
    """Resolve conflict severity from the active consistency policy.

    When no configuration is supplied, preserve the historical deterministic
    behavior used by low-level unit tests and standalone callers.
    """

    if config is None:
        return default

    if field in config.identity.material_fields:
        return ConflictSeverity.MATERIAL

    if field in config.identity.warning_fields:
        return ConflictSeverity.WARNING

    return default


# =============================================================================
# Individual Checks
# =============================================================================


def check_mrn_consistency(
    identities: list[DocumentIdentity],
    *,
    config: ConsistencyConfig | None = None,
) -> list[ConsistencyConflict]:
    """
    Compare MRNs across documents.

    Different non-empty normalized MRNs are always MATERIAL.

    Example:

        Prior Auth = 847291
        CT         = 847291
        Labs       = 123456

            -> MATERIAL
    """

    grouped = _group_values(
        identities,
        field_name="mrn",
        normalizer=normalize_mrn,
    )

    if len(grouped) <= 1:
        return []

    return [
        _build_conflict(
            field="patient.mrn",
            severity=_configured_severity(
                field="patient.mrn",
                config=config,
                default=ConflictSeverity.MATERIAL,
            ),
            grouped_values=grouped,
            message=(
                "Different patient MRNs were identified across "
                "the submitted documents."
            ),
        )
    ]


def check_dob_consistency(
    identities: list[DocumentIdentity],
    *,
    config: ConsistencyConfig | None = None,
) -> list[ConsistencyConflict]:
    """
    Compare patient DOB across documents.

    Different valid DOB values are MATERIAL.

    DOB is considered stronger identity evidence than age.
    """

    grouped = _group_values(
        identities,
        field_name="date_of_birth",
        normalizer=normalize_dob,
    )

    if len(grouped) <= 1:
        return []

    return [
        _build_conflict(
            field="patient.date_of_birth",
            severity=_configured_severity(
                field="patient.date_of_birth",
                config=config,
                default=ConflictSeverity.MATERIAL,
            ),
            grouped_values=grouped,
            message=(
                "Different patient dates of birth were identified "
                "across the submitted documents."
            ),
        )
    ]


def check_name_consistency(
    identities: list[DocumentIdentity],
    *,
    config: ConsistencyConfig | None = None,
) -> list[ConsistencyConflict]:
    """
    Compare normalized patient names.

    Exact normalized disagreement is classified as MATERIAL in the MVP.

    Examples that are considered equivalent:

        Margaret A. Johnson
        MARGARET A JOHNSON

    Example considered conflicting:

        Margaret A. Johnson
        Robert Johnson

    Future versions may introduce controlled alias/fuzzy matching, but
    that must not be silently added to this safety boundary.
    """

    grouped = _group_values(
        identities,
        field_name="patient_name",
        normalizer=normalize_name,
    )

    if len(grouped) <= 1:
        return []

    return [
        _build_conflict(
            field="patient.name",
            severity=_configured_severity(
                field="patient.name",
                config=config,
                default=ConflictSeverity.MATERIAL,
            ),
            grouped_values=grouped,
            message=(
                "Different patient names were identified across "
                "the submitted documents."
            ),
        )
    ]


def check_age_consistency(
    identities: list[DocumentIdentity],
    *,
    config: ConsistencyConfig | None = None,
) -> list[ConsistencyConflict]:
    """
    Compare explicitly documented ages.

    Age differences are weaker than DOB differences because age can vary
    around birthdays and may be rounded in narrative text.

    Current assignment behavior:

        72 vs 73
            -> WARNING

    Larger differences:

        72 vs 55
            -> MATERIAL

    The threshold is intentionally simple for the prototype.
    """

    age_entries = [
        (
            identity.document_id,
            identity.age,
        )
        for identity in identities
        if identity.age is not None
    ]

    if len(age_entries) <= 1:
        return []

    unique_ages = {
        age
        for _, age in age_entries
    }

    if len(unique_ages) <= 1:
        return []

    minimum_age = min(unique_ages)
    maximum_age = max(unique_ages)

    difference = maximum_age - minimum_age

    default_severity = (
        ConflictSeverity.WARNING
        if difference <= 1
        else ConflictSeverity.MATERIAL
    )

    severity = _configured_severity(
        field="patient.age",
        config=config,
        default=default_severity,
    )

    document_ids = [
        document_id
        for document_id, _ in age_entries
    ]

    values = [
        str(age)
        for _, age in age_entries
    ]

    if severity == ConflictSeverity.WARNING:
        message = (
            "Minor patient age variation was identified across "
            "documents. Verify DOB/MRN for authoritative identity."
        )
    else:
        message = (
            "Material patient age difference was identified across "
            "the submitted documents."
        )

    return [
        ConsistencyConflict(
            field="patient.age",
            severity=severity,
            document_ids=document_ids,
            values=values,
            message=message,
        )
    ]


# =============================================================================
# Missing Identity Checks
# =============================================================================


def check_missing_identity(
    identities: list[DocumentIdentity],
) -> list[ConsistencyConflict]:
    """
    Report documents containing insufficient patient identity.

    Missing identity is intentionally NOT treated the same as conflicting
    identity.

    Example:

        Prior Auth MRN = 847291
        CT MRN         = 847291
        PFT MRN        = missing

    This does not prove that the PFT belongs to another patient.

    Therefore we report a WARNING rather than inventing a conflict.

    Future production policy may require certain identity fields for every
    document. That requirement should be configuration-driven.
    """

    conflicts: list[ConsistencyConflict] = []

    for identity in identities:
        has_name = normalize_name(
            identity.patient_name
        ) is not None

        has_dob = normalize_dob(
            identity.date_of_birth
        ) is not None

        has_mrn = normalize_mrn(
            identity.mrn
        ) is not None

        if has_name or has_dob or has_mrn:
            continue

        conflicts.append(
            ConsistencyConflict(
                field="patient.identity",
                severity=ConflictSeverity.WARNING,
                document_ids=[
                    identity.document_id,
                ],
                values=[],
                message=(
                    "No reliable patient identity fields were extracted "
                    f"from document {identity.document_id}."
                ),
            )
        )

    return conflicts


# =============================================================================
# Public Checker
# =============================================================================


def check_consistency(
    identities: list[DocumentIdentity],
    *,
    config: ConsistencyConfig | None = None,
) -> ConsistencyResult:
    """
    Run all deterministic cross-document identity checks.

    Execution order is fixed:

        1. MRN
        2. DOB
        3. Name
        4. Age
        5. Missing identity

    The function does NOT make the PA decision.

    It only produces:

        ConsistencyResult

    which is consumed later by:

        evaluate_approval(...)
    """

    conflicts: list[ConsistencyConflict] = []

    conflicts.extend(
        check_mrn_consistency(
            identities,
            config=config,
        )
    )

    conflicts.extend(
        check_dob_consistency(
            identities,
            config=config,
        )
    )

    conflicts.extend(
        check_name_consistency(
            identities,
            config=config,
        )
    )

    conflicts.extend(
        check_age_consistency(
            identities,
            config=config,
        )
    )

    conflicts.extend(
        check_missing_identity(identities)
    )

    return ConsistencyResult(
        conflicts=conflicts,
    )


# =============================================================================
# Optional Service Wrapper
# =============================================================================


class ConsistencyChecker:
    """Application-friendly consistency service using active policy.

    The checker remains deterministic. Configuration controls whether a
    detected identity disagreement is a WARNING or MATERIAL conflict.
    """

    def __init__(
        self,
        config: ConsistencyConfig | None = None,
    ) -> None:
        self._config = config

    @property
    def config(self) -> ConsistencyConfig | None:
        return self._config

    def check(
        self,
        identities: list[DocumentIdentity],
    ) -> ConsistencyResult:
        return check_consistency(
            identities,
            config=self._config,
        )

