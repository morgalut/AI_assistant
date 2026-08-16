"""
Build traceable EvidenceCollection objects from normalized clinical facts.

This layer bridges:

    ClinicalFacts
        +
    explicit provenance
        ↓
    EvidenceCollection

Architectural rules
-------------------

1. Provenance is never inferred here.
2. Missing facts do not become evidence.
3. Facts without provenance do not become trusted evidence.
4. This module does not evaluate C1-C4 or make a decision.
5. Evidence IDs remain deterministic for the same fact/source ordering.

The extraction / orchestration layers must provide the document and page
supporting each canonical fact.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from app.domain.documents import DocumentType
from app.domain.evidence import (
    EvidenceCollection,
    EvidenceConfidence,
    EvidenceFact,
    EvidenceValueType,
    SourceReference,
)
from app.domain.facts import ClinicalFacts


@dataclass(frozen=True, slots=True)
class FactSource:
    """Provenance for one canonical ClinicalFacts field."""

    field: str
    document_id: str
    document_type: DocumentType
    page_number: int | None = None
    section: str | None = None
    excerpt: str | None = None
    confidence: EvidenceConfidence = EvidenceConfidence.UNKNOWN


def _value_type(value: object) -> EvidenceValueType:
    """Map Python values to evidence metadata types."""

    if isinstance(value, bool):
        return EvidenceValueType.BOOLEAN

    if isinstance(value, (int, float)):
        return EvidenceValueType.NUMBER

    if isinstance(value, (date, datetime)):
        return EvidenceValueType.DATE

    if isinstance(value, str):
        return EvidenceValueType.STRING

    if isinstance(value, (list, tuple)):
        return EvidenceValueType.LIST

    if isinstance(value, dict):
        return EvidenceValueType.OBJECT

    return EvidenceValueType.UNKNOWN


def _source_map(
    sources: list[FactSource],
) -> dict[str, list[FactSource]]:
    """Group provenance by canonical field."""

    result: dict[str, list[FactSource]] = {}

    for source in sources:
        result.setdefault(
            source.field,
            [],
        ).append(source)

    return result


def _add_fact(
    *,
    collection: list[EvidenceFact],
    source_index: dict[str, list[FactSource]],
    field: str,
    value: object,
    evidence_prefix: str,
) -> None:
    """
    Add evidence for one canonical field.

    - None does not produce evidence.
    - A fact without provenance does not produce evidence.
    - Explicit False and numeric zero remain valid evidence values.
    - Every supplied source creates one EvidenceFact.
    """

    if value is None:
        return

    sources = source_index.get(
        field,
        [],
    )

    if not sources:
        return

    for index, source in enumerate(
        sources,
        start=1,
    ):
        suffix = (
            ""
            if len(sources) == 1
            else f".{index}"
        )

        collection.append(
            EvidenceFact(
                evidence_id=f"{evidence_prefix}{suffix}",
                field=field,
                value=value,
                value_type=_value_type(value),
                source=SourceReference(
                    document_id=source.document_id,
                    document_type=source.document_type,
                    page_number=source.page_number,
                    section=source.section,
                    excerpt=source.excerpt,
                ),
                confidence=source.confidence,
            )
        )


def build_evidence(
    *,
    case_id: str,
    facts: ClinicalFacts,
    sources: list[FactSource],
) -> EvidenceCollection:
    """Build traceable decision-relevant evidence for one case."""

    source_index = _source_map(
        sources
    )

    evidence: list[EvidenceFact] = []

    # Patient identity
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="patient.name",
        value=facts.patient.name,
        evidence_prefix="patient.name",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="patient.date_of_birth",
        value=facts.patient.date_of_birth,
        evidence_prefix="patient.dob",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="patient.mrn",
        value=facts.patient.mrn,
        evidence_prefix="patient.mrn",
    )

    # Requested procedure
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="request.procedure_name",
        value=facts.request.procedure_name,
        evidence_prefix="prior_auth.procedure",
    )
    if facts.request.cpt_codes:
        _add_fact(
            collection=evidence,
            source_index=source_index,
            field="request.cpt_codes",
            value=facts.request.cpt_codes,
            evidence_prefix="prior_auth.cpt_codes",
        )

    # C1 imaging / PET
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="nodule.finding",
        value=facts.nodule.finding,
        evidence_prefix="ct.finding",
    )

    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="nodule.lung_rads",
        value=facts.nodule.lung_rads,
        evidence_prefix="ct.lung_rads",
    )
    if facts.nodule.morphology:
        _add_fact(
            collection=evidence,
            source_index=source_index,
            field="nodule.morphology",
            value=facts.nodule.morphology,
            evidence_prefix="ct.morphology",
        )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="nodule.size_long_axis_mm",
        value=facts.nodule.size_long_axis_mm,
        evidence_prefix="ct.nodule_size_long",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="nodule.size_short_axis_mm",
        value=facts.nodule.size_short_axis_mm,
        evidence_prefix="ct.nodule_size_short",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="pet.suv_max",
        value=facts.pet.suv_max,
        evidence_prefix="clinical.pet_suv",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="pet.fdg_avid",
        value=facts.pet.fdg_avid,
        evidence_prefix="clinical.pet_fdg_avid",
    )

    # C2 recommendation
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="recommendation.tissue_sampling_recommended",
        value=facts.recommendation.tissue_sampling_recommended,
        evidence_prefix="clinical.tissue_sampling_recommended",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="recommendation.biopsy_recommended",
        value=facts.recommendation.biopsy_recommended,
        evidence_prefix="clinical.biopsy_recommended",
    )

    # C3 procedure alignment
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="recommendation.robotic_bronchoscopy_rationale",
        value=facts.recommendation.robotic_bronchoscopy_rationale,
        evidence_prefix="clinical.procedure_rationale",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="recommendation.lower_pneumothorax_risk_documented",
        value=facts.recommendation.lower_pneumothorax_risk_documented,
        evidence_prefix="clinical.lower_pneumothorax_risk",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="history.copd_documented",
        value=facts.history.copd_documented,
        evidence_prefix="clinical.copd",
    )

    # C4 pulmonary function
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="pulmonary_function.fev1_percent_predicted",
        value=facts.pulmonary_function.fev1_percent_predicted,
        evidence_prefix="pft.fev1",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="pulmonary_function.dlco_percent_predicted",
        value=facts.pulmonary_function.dlco_percent_predicted,
        evidence_prefix="pft.dlco",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="pulmonary_function.procedure_tolerated",
        value=facts.pulmonary_function.procedure_tolerated,
        evidence_prefix="pft.procedure_tolerated",
    )

    # C4 coagulation
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="coagulation.pt_seconds",
        value=facts.coagulation.pt_seconds,
        evidence_prefix="labs.pt",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="coagulation.inr",
        value=facts.coagulation.inr,
        evidence_prefix="labs.inr",
    )
    _add_fact(
        collection=evidence,
        source_index=source_index,
        field="coagulation.ptt_seconds",
        value=facts.coagulation.ptt_seconds,
        evidence_prefix="labs.ptt",
    )

    return EvidenceCollection(
        case_id=case_id,
        facts=evidence,
    )