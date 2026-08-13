"""
Unit tests for app.consistency.checker.

The tests validate cross-document identity checking independently from:

- PDFs;
- LLM extraction;
- evidence construction;
- approval rules;
- FastAPI.

Important design scenarios:

    T07
        different patient MRN
            -> MATERIAL

    T08
        age 72 vs 73
        same DOB/MRN
            -> WARNING
            -> no material conflict
"""

from datetime import date

import pytest

from app.consistency.checker import (
    ConsistencyChecker,
    DocumentIdentity,
    check_age_consistency,
    check_consistency,
    check_dob_consistency,
    check_missing_identity,
    check_mrn_consistency,
    check_name_consistency,
    normalize_dob,
    normalize_mrn,
    normalize_name,
)
from app.domain.case import ConflictSeverity
from app.domain.documents import DocumentType


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def golden_identities() -> list[DocumentIdentity]:
    """
    Identity values representing a consistent five-document case.
    """

    return [
        DocumentIdentity(
            document_id="prior-auth-001",
            document_type=DocumentType.PRIOR_AUTH,
            patient_name="Margaret A. Johnson",
            date_of_birth=date(1952, 3, 15),
            mrn="847291",
            age=73,
        ),
        DocumentIdentity(
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
            patient_name="Margaret A Johnson",
            date_of_birth=date(1952, 3, 15),
            mrn="847291",
            age=73,
        ),
        DocumentIdentity(
            document_id="ct-001",
            document_type=DocumentType.CT_CHEST,
            patient_name="MARGARET A. JOHNSON",
            date_of_birth=date(1952, 3, 15),
            mrn="847291",
            age=73,
        ),
        DocumentIdentity(
            document_id="labs-001",
            document_type=DocumentType.LAB_RESULTS,
            patient_name="Margaret A. Johnson",
            date_of_birth=date(1952, 3, 15),
            mrn="847291",
            age=73,
        ),
        DocumentIdentity(
            document_id="pft-001",
            document_type=DocumentType.PFT,
            patient_name="Margaret A Johnson",
            date_of_birth=date(1952, 3, 15),
            mrn="847291",
            age=73,
        ),
    ]


# =============================================================================
# Normalization
# =============================================================================


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("847291", "847291"),
        (" 847291 ", "847291"),
        ("847-291", "847291"),
        ("MRN-847291", "847291"),
        ("mrn 847291", "847291"),
        (None, None),
        ("", None),
    ],
)
def test_normalize_mrn(
    raw: str | None,
    expected: str | None,
) -> None:
    assert normalize_mrn(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Margaret A. Johnson",
            "margaret a johnson",
        ),
        (
            "MARGARET A JOHNSON",
            "margaret a johnson",
        ),
        (
            "  Margaret   A.   Johnson ",
            "margaret a johnson",
        ),
        (
            None,
            None,
        ),
        (
            "",
            None,
        ),
    ],
)
def test_normalize_name(
    raw: str | None,
    expected: str | None,
) -> None:
    assert normalize_name(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            date(1952, 3, 15),
            "1952-03-15",
        ),
        (
            "1952-03-15",
            "1952-03-15",
        ),
        (
            "03/15/1952",
            "1952-03-15",
        ),
        (
            "03-15-1952",
            "1952-03-15",
        ),
        (
            None,
            None,
        ),
        (
            "",
            None,
        ),
    ],
)
def test_normalize_dob(
    raw: date | str | None,
    expected: str | None,
) -> None:
    assert normalize_dob(raw) == expected


# =============================================================================
# Golden Case
# =============================================================================


def test_golden_case_has_no_conflicts(
    golden_identities: list[DocumentIdentity],
) -> None:
    """
    Same patient represented with harmless formatting differences should
    remain consistent.
    """

    result = check_consistency(
        golden_identities
    )

    assert result.conflicts == []
    assert result.has_material_conflict is False
    assert result.has_warnings is False


# =============================================================================
# MRN
# =============================================================================


def test_same_mrn_with_formatting_is_consistent() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            mrn="847291",
        ),
        DocumentIdentity(
            document_id="labs",
            document_type=DocumentType.LAB_RESULTS,
            mrn="MRN-847291",
        ),
    ]

    conflicts = check_mrn_consistency(
        identities
    )

    assert conflicts == []


def test_t07_different_mrn_is_material(
    golden_identities: list[DocumentIdentity],
) -> None:
    """
    T07 from the design:

        Prior Auth MRN = 847291
        Lab MRN        = 123456

            -> MATERIAL_CONFLICT
    """

    identities = list(
        golden_identities
    )

    labs = identities[3]

    identities[3] = DocumentIdentity(
        document_id=labs.document_id,
        document_type=labs.document_type,
        patient_name=labs.patient_name,
        date_of_birth=labs.date_of_birth,
        mrn="123456",
        age=labs.age,
    )

    result = check_consistency(
        identities
    )

    assert result.has_material_conflict is True

    mrn_conflicts = [
        conflict
        for conflict in result.conflicts
        if conflict.field == "patient.mrn"
    ]

    assert len(mrn_conflicts) == 1

    conflict = mrn_conflicts[0]

    assert conflict.severity == ConflictSeverity.MATERIAL

    assert "847291" in conflict.values
    assert "123456" in conflict.values

    assert "prior-auth-001" in conflict.document_ids
    assert "labs-001" in conflict.document_ids


# =============================================================================
# DOB
# =============================================================================


def test_same_dob_different_format_is_consistent() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            date_of_birth="1952-03-15",
        ),
        DocumentIdentity(
            document_id="clinical",
            document_type=DocumentType.CLINICAL_NOTES,
            date_of_birth="03/15/1952",
        ),
    ]

    conflicts = check_dob_consistency(
        identities
    )

    assert conflicts == []


def test_different_dob_is_material() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            date_of_birth="1952-03-15",
        ),
        DocumentIdentity(
            document_id="labs",
            document_type=DocumentType.LAB_RESULTS,
            date_of_birth="1953-03-15",
        ),
    ]

    conflicts = check_dob_consistency(
        identities
    )

    assert len(conflicts) == 1

    assert (
        conflicts[0].severity
        == ConflictSeverity.MATERIAL
    )

    assert (
        conflicts[0].field
        == "patient.date_of_birth"
    )


# =============================================================================
# Patient Name
# =============================================================================


def test_name_formatting_difference_is_consistent() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            patient_name="Margaret A. Johnson",
        ),
        DocumentIdentity(
            document_id="ct",
            document_type=DocumentType.CT_CHEST,
            patient_name="MARGARET A JOHNSON",
        ),
    ]

    conflicts = check_name_consistency(
        identities
    )

    assert conflicts == []


def test_different_patient_name_is_material() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            patient_name="Margaret A. Johnson",
        ),
        DocumentIdentity(
            document_id="labs",
            document_type=DocumentType.LAB_RESULTS,
            patient_name="Robert Johnson",
        ),
    ]

    conflicts = check_name_consistency(
        identities
    )

    assert len(conflicts) == 1

    assert conflicts[0].field == "patient.name"

    assert (
        conflicts[0].severity
        == ConflictSeverity.MATERIAL
    )


# =============================================================================
# Age
# =============================================================================


def test_t08_age_72_vs_73_is_warning() -> None:
    """
    T08 from the design.

    One-year age difference may result from birthday timing or narrative
    rounding.

    It must not automatically become a material identity conflict.
    """

    identities = [
        DocumentIdentity(
            document_id="clinical",
            document_type=DocumentType.CLINICAL_NOTES,
            patient_name="Margaret A Johnson",
            date_of_birth="1952-03-15",
            mrn="847291",
            age=72,
        ),
        DocumentIdentity(
            document_id="ct",
            document_type=DocumentType.CT_CHEST,
            patient_name="Margaret A Johnson",
            date_of_birth="1952-03-15",
            mrn="847291",
            age=73,
        ),
    ]

    result = check_consistency(
        identities
    )

    assert result.has_material_conflict is False
    assert result.has_warnings is True

    age_conflicts = [
        conflict
        for conflict in result.conflicts
        if conflict.field == "patient.age"
    ]

    assert len(age_conflicts) == 1

    assert (
        age_conflicts[0].severity
        == ConflictSeverity.WARNING
    )


def test_large_age_difference_is_material() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            age=73,
        ),
        DocumentIdentity(
            document_id="labs",
            document_type=DocumentType.LAB_RESULTS,
            age=55,
        ),
    ]

    conflicts = check_age_consistency(
        identities
    )

    assert len(conflicts) == 1

    assert (
        conflicts[0].severity
        == ConflictSeverity.MATERIAL
    )


def test_same_age_has_no_conflict() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            age=73,
        ),
        DocumentIdentity(
            document_id="clinical",
            document_type=DocumentType.CLINICAL_NOTES,
            age=73,
        ),
    ]

    conflicts = check_age_consistency(
        identities
    )

    assert conflicts == []


# =============================================================================
# Missing Identity
# =============================================================================


def test_document_without_any_identity_creates_warning() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            patient_name="Margaret A Johnson",
            date_of_birth="1952-03-15",
            mrn="847291",
        ),
        DocumentIdentity(
            document_id="pft",
            document_type=DocumentType.PFT,
        ),
    ]

    conflicts = check_missing_identity(
        identities
    )

    assert len(conflicts) == 1

    conflict = conflicts[0]

    assert conflict.field == "patient.identity"

    assert (
        conflict.severity
        == ConflictSeverity.WARNING
    )

    assert conflict.document_ids == [
        "pft",
    ]


def test_missing_mrn_alone_does_not_create_material_conflict() -> None:
    """
    Missing != conflicting.

    A missing MRN cannot prove that the document belongs to another patient.
    """

    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            patient_name="Margaret A Johnson",
            date_of_birth="1952-03-15",
            mrn="847291",
        ),
        DocumentIdentity(
            document_id="pft",
            document_type=DocumentType.PFT,
            patient_name="Margaret A Johnson",
            date_of_birth="1952-03-15",
            mrn=None,
        ),
    ]

    result = check_consistency(
        identities
    )

    assert result.has_material_conflict is False


# =============================================================================
# Multiple Independent Conflicts
# =============================================================================


def test_checker_reports_multiple_conflict_types() -> None:
    """
    The checker must not stop after the first conflict.

    Observability requires seeing every detected identity problem.
    """

    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            patient_name="Margaret Johnson",
            date_of_birth="1952-03-15",
            mrn="847291",
        ),
        DocumentIdentity(
            document_id="labs",
            document_type=DocumentType.LAB_RESULTS,
            patient_name="Robert Smith",
            date_of_birth="1960-01-01",
            mrn="123456",
        ),
    ]

    result = check_consistency(
        identities
    )

    fields = {
        conflict.field
        for conflict in result.conflicts
    }

    assert "patient.mrn" in fields
    assert "patient.date_of_birth" in fields
    assert "patient.name" in fields

    assert result.has_material_conflict is True


# =============================================================================
# Empty / Partial Input
# =============================================================================


def test_empty_identity_list_is_safe() -> None:
    """
    The checker itself should not crash on empty input.

    Whether an empty medical packet is acceptable belongs to ingestion,
    not consistency.
    """

    result = check_consistency([])

    assert result.conflicts == []
    assert result.has_material_conflict is False
    assert result.has_warnings is False


def test_single_document_has_no_cross_document_conflict() -> None:
    identities = [
        DocumentIdentity(
            document_id="prior-auth",
            document_type=DocumentType.PRIOR_AUTH,
            patient_name="Margaret A Johnson",
            date_of_birth="1952-03-15",
            mrn="847291",
        )
    ]

    result = check_consistency(
        identities
    )

    assert result.conflicts == []
    assert result.has_material_conflict is False


# =============================================================================
# Wrapper
# =============================================================================


def test_consistency_checker_wrapper_matches_function(
    golden_identities: list[DocumentIdentity],
) -> None:
    """
    Class wrapper must not introduce different behavior.
    """

    expected = check_consistency(
        golden_identities
    )

    checker = ConsistencyChecker()

    actual = checker.check(
        golden_identities
    )

    assert actual == expected


# =============================================================================
# Determinism
# =============================================================================


def test_consistency_check_is_deterministic(
    golden_identities: list[DocumentIdentity],
) -> None:
    """
    Same extracted identities must always produce the same result.
    """

    first = check_consistency(
        golden_identities
    )

    second = check_consistency(
        golden_identities
    )

    assert first == second