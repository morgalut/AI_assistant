"""
Unit tests for the CT Chest extraction schema.

These tests verify the schema boundary only.

They do NOT test:

- PDF parsing;
- LLM extraction;
- consistency checking;
- evidence construction;
- C1 evaluation;
- authorization decisions.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from app.extraction.schemas.ct import (
    CTExtraction,
    CTNodule,
    CTPatient,
    CTReportContext,
)


# =============================================================================
# Empty / Unknown State
# =============================================================================


def test_empty_ct_extraction_preserves_unknown_information() -> None:
    extraction = CTExtraction()

    assert extraction.patient.name is None
    assert extraction.patient.date_of_birth is None
    assert extraction.patient.mrn is None

    assert extraction.nodule.location is None
    assert extraction.nodule.size_long_axis_mm is None
    assert extraction.nodule.size_short_axis_mm is None
    assert extraction.nodule.morphology == ()
    assert extraction.nodule.lung_rads is None
    assert extraction.nodule.interval_growth is None

    assert extraction.report.study_date is None
    assert extraction.report.comparison_text is None
    assert extraction.report.impression is None


# =============================================================================
# Patient
# =============================================================================


def test_ct_patient_identity_can_be_represented() -> None:
    patient = CTPatient(
        name="Margaret A. Johnson",
        date_of_birth=date(
            1958,
            4,
            12,
        ),
        mrn="847291",
    )

    assert patient.name == "Margaret A. Johnson"

    assert patient.date_of_birth == date(
        1958,
        4,
        12,
    )

    assert patient.mrn == "847291"


# =============================================================================
# Nodule
# =============================================================================


def test_ct_nodule_can_represent_normalized_dimensions() -> None:
    nodule = CTNodule(
        location="RUL",
        size_long_axis_mm=18.0,
        size_short_axis_mm=15.0,
    )

    assert nodule.location == "RUL"
    assert nodule.size_long_axis_mm == 18.0
    assert nodule.size_short_axis_mm == 15.0


def test_ct_nodule_can_represent_morphology() -> None:
    nodule = CTNodule(
        morphology=(
            "part-solid",
            "spiculated",
        ),
    )

    assert nodule.morphology == (
        "part-solid",
        "spiculated",
    )


def test_ct_nodule_can_represent_lung_rads() -> None:
    nodule = CTNodule(
        lung_rads="4B",
    )

    assert nodule.lung_rads == "4B"


def test_interval_growth_unknown_is_not_false() -> None:
    """
    Absence of interval-growth information must remain UNKNOWN.

    This protects us from the dangerous transformation:

        missing
            ↓
        False
    """

    nodule = CTNodule()

    assert nodule.interval_growth is None


def test_explicit_interval_growth_can_be_true() -> None:
    nodule = CTNodule(
        interval_growth=True,
    )

    assert nodule.interval_growth is True


def test_explicit_no_interval_growth_can_be_false() -> None:
    """
    False is valid when the source explicitly establishes the negative fact.
    """

    nodule = CTNodule(
        interval_growth=False,
    )

    assert nodule.interval_growth is False


# =============================================================================
# Numeric Validation
# =============================================================================


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1.0,
        -18.0,
    ],
)
def test_negative_long_axis_dimension_is_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        CTNodule(
            size_long_axis_mm=value,
        )


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1.0,
        -15.0,
    ],
)
def test_negative_short_axis_dimension_is_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        CTNodule(
            size_short_axis_mm=value,
        )


# =============================================================================
# Report Context
# =============================================================================


def test_ct_report_context_can_be_represented() -> None:
    report = CTReportContext(
        study_date=date(
            2025,
            1,
            15,
        ),
        comparison_text=(
            "Compared with prior CT chest."
        ),
        impression=(
            "Right upper lobe pulmonary nodule."
        ),
    )

    assert report.study_date == date(
        2025,
        1,
        15,
    )

    assert report.comparison_text == (
        "Compared with prior CT chest."
    )

    assert report.impression == (
        "Right upper lobe pulmonary nodule."
    )


# =============================================================================
# Complete Extraction
# =============================================================================


def test_complete_ct_extraction() -> None:
    extraction = CTExtraction(
        patient=CTPatient(
            name="Margaret A. Johnson",
            mrn="847291",
        ),
        nodule=CTNodule(
            location="RUL",
            size_long_axis_mm=18.0,
            size_short_axis_mm=15.0,
            morphology=(
                "part-solid",
                "spiculated",
            ),
            lung_rads="4B",
        ),
        report=CTReportContext(
            impression=(
                "Suspicious right upper lobe pulmonary nodule."
            ),
        ),
    )

    assert extraction.patient.name == "Margaret A. Johnson"

    assert extraction.nodule.location == "RUL"

    assert extraction.nodule.size_long_axis_mm == 18.0

    assert extraction.nodule.size_short_axis_mm == 15.0

    assert "part-solid" in extraction.nodule.morphology
    assert "spiculated" in extraction.nodule.morphology

    assert extraction.nodule.lung_rads == "4B"


# =============================================================================
# Strict Schema Boundary
# =============================================================================


def test_ct_extraction_rejects_extra_fields() -> None:
    with pytest.raises(
        ValidationError,
    ):
        CTExtraction(
            authorization_status="APPROVE",
        )


def test_ct_nodule_rejects_c1_result() -> None:
    """
    C1 belongs to the deterministic criterion evaluator.

    Extraction must never emit rule-engine state.
    """

    with pytest.raises(
        ValidationError,
    ):
        CTNodule(
            location="RUL",
            c1_pass=True,
        )


def test_ct_nodule_rejects_medical_necessity() -> None:
    with pytest.raises(
        ValidationError,
    ):
        CTNodule(
            location="RUL",
            medically_necessary=True,
        )


def test_ct_nodule_rejects_synthetic_suspicion_flag() -> None:
    """
    We preserve source facts such as morphology and Lung-RADS.

    A generic `suspicious=True` field would collapse clinical interpretation
    into the extraction layer.
    """

    with pytest.raises(
        ValidationError,
    ):
        CTNodule(
            location="RUL",
            suspicious=True,
        )


# =============================================================================
# Immutability
# =============================================================================


def test_ct_extraction_is_frozen() -> None:
    extraction = CTExtraction()

    with pytest.raises(
        ValidationError,
    ):
        extraction.nodule = CTNodule(
            location="LUL",
        )


def test_ct_nodule_is_frozen() -> None:
    nodule = CTNodule(
        location="RUL",
    )

    with pytest.raises(
        ValidationError,
    ):
        nodule.location = "LUL"


# =============================================================================
# Serialization
# =============================================================================


def test_ct_extraction_serializes_for_structured_llm_output() -> None:
    extraction = CTExtraction(
        nodule=CTNodule(
            location="RUL",
            size_long_axis_mm=18.0,
            size_short_axis_mm=15.0,
            morphology=(
                "part-solid",
                "spiculated",
            ),
            lung_rads="4B",
        ),
    )

    payload = extraction.model_dump(
        mode="json",
    )

    assert payload["nodule"]["location"] == "RUL"

    assert (
        payload["nodule"]["size_long_axis_mm"]
        == 18.0
    )

    assert (
        payload["nodule"]["size_short_axis_mm"]
        == 15.0
    )

    assert payload["nodule"]["morphology"] == [
        "part-solid",
        "spiculated",
    ]

    assert payload["nodule"]["lung_rads"] == "4B"


# =============================================================================
# Decision Isolation
# =============================================================================


def test_ct_extraction_contains_no_decision_state() -> None:
    extraction = CTExtraction()

    assert not hasattr(
        extraction,
        "decision",
    )

    assert not hasattr(
        extraction,
        "status",
    )

    assert not hasattr(
        extraction,
        "approved",
    )

    assert not hasattr(
        extraction,
        "criteria",
    )


# =============================================================================
# Determinism
# =============================================================================


def test_same_input_produces_same_schema_value() -> None:
    first = CTExtraction(
        nodule=CTNodule(
            location="RUL",
            size_long_axis_mm=18.0,
            size_short_axis_mm=15.0,
            morphology=(
                "part-solid",
                "spiculated",
            ),
            lung_rads="4B",
        ),
    )

    second = CTExtraction(
        nodule=CTNodule(
            location="RUL",
            size_long_axis_mm=18.0,
            size_short_axis_mm=15.0,
            morphology=(
                "part-solid",
                "spiculated",
            ),
            lung_rads="4B",
        ),
    )

    assert first == second

    assert (
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
    )