"""
Unit tests for the Clinical Notes extraction schema.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from app.extraction.schemas.clinical_notes import (
    ClinicalNotesExtraction,
    ClinicalNotesHistory,
    ClinicalNotesNodule,
    ClinicalNotesPatient,
    ClinicalNotesPET,
    ClinicalNotesProcedure,
    ClinicalNotesRecommendation,
)


# =============================================================================
# Missing Information
# =============================================================================


def test_empty_extraction_preserves_unknown_information() -> None:
    extraction = ClinicalNotesExtraction()

    assert extraction.patient.name is None

    assert extraction.nodule.location is None
    assert extraction.nodule.size_long_axis_mm is None
    assert extraction.nodule.size_short_axis_mm is None
    assert extraction.nodule.morphology == ()
    assert extraction.nodule.lung_rads is None
    assert extraction.nodule.interval_growth is None

    assert extraction.pet.suv_max is None
    assert extraction.pet.fdg_avid is None

    assert extraction.history.copd_documented is None
    assert extraction.history.smoking_history_documented is None
    assert extraction.history.prior_malignancy_documented is None

    assert (
        extraction.recommendation.tissue_sampling_recommended
        is None
    )

    assert extraction.recommendation.biopsy_recommended is None

    assert (
        extraction.recommendation.lower_pneumothorax_risk_documented
        is None
    )


# =============================================================================
# Complete Example
# =============================================================================


def test_complete_clinical_notes_extraction() -> None:
    extraction = ClinicalNotesExtraction(
        patient=ClinicalNotesPatient(
            name="Margaret A. Johnson",
            date_of_birth=date(
                1958,
                4,
                12,
            ),
            mrn="847291",
        ),
        nodule=ClinicalNotesNodule(
            location="RUL",
            size_long_axis_mm=18.0,
            size_short_axis_mm=15.0,
            morphology=(
                "part-solid",
                "spiculated",
            ),
            lung_rads="4B",
        ),
        pet=ClinicalNotesPET(
            suv_max=4.2,
            fdg_avid=True,
        ),
        history=ClinicalNotesHistory(
            copd_documented=True,
            smoking_history_documented=True,
        ),
        recommendation=ClinicalNotesRecommendation(
            tissue_sampling_recommended=True,
            biopsy_recommended=True,
            robotic_bronchoscopy_rationale=(
                "Robotic bronchoscopy recommended for tissue sampling."
            ),
            lower_pneumothorax_risk_documented=True,
        ),
        procedure=ClinicalNotesProcedure(
            procedure_name=(
                "Robotic-Assisted Transbronchial Lung Biopsy"
            ),
            planned=True,
        ),
    )

    assert extraction.patient.name == "Margaret A. Johnson"

    assert extraction.nodule.location == "RUL"

    assert extraction.nodule.size_long_axis_mm == 18.0
    assert extraction.nodule.size_short_axis_mm == 15.0

    assert extraction.nodule.morphology == (
        "part-solid",
        "spiculated",
    )

    assert extraction.nodule.lung_rads == "4B"

    assert extraction.pet.suv_max == 4.2
    assert extraction.pet.fdg_avid is True

    assert extraction.history.copd_documented is True

    assert (
        extraction.recommendation.tissue_sampling_recommended
        is True
    )

    assert extraction.recommendation.biopsy_recommended is True


# =============================================================================
# Unknown != False
# =============================================================================


def test_missing_history_does_not_become_false() -> None:
    """
    This is a critical extraction invariant.

    An omitted fact is UNKNOWN, not a documented negative.
    """

    extraction = ClinicalNotesExtraction()

    assert extraction.history.copd_documented is None

    assert (
        extraction.history.smoking_history_documented
        is None
    )

    assert (
        extraction.history.prior_malignancy_documented
        is None
    )


def test_explicit_negative_can_be_preserved() -> None:
    """
    False remains valid when the source explicitly establishes a negative.
    """

    history = ClinicalNotesHistory(
        prior_malignancy_documented=False,
    )

    assert history.prior_malignancy_documented is False


# =============================================================================
# Numeric Validation
# =============================================================================


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1,
        -100,
    ],
)
def test_negative_suv_is_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        ClinicalNotesPET(
            suv_max=value,
        )


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1,
        -100,
    ],
)
def test_negative_nodule_dimensions_are_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        ClinicalNotesNodule(
            size_long_axis_mm=value,
        )


# =============================================================================
# Strictness
# =============================================================================


def test_root_schema_rejects_unexpected_fields() -> None:
    with pytest.raises(
        ValidationError,
    ):
        ClinicalNotesExtraction(
            authorization_decision="APPROVE",
        )


def test_recommendation_rejects_rule_result() -> None:
    """
    Rule-engine state must not leak into extraction.
    """

    with pytest.raises(
        ValidationError,
    ):
        ClinicalNotesRecommendation(
            biopsy_recommended=True,
            c2_pass=True,
        )


def test_nodule_rejects_rule_result() -> None:
    with pytest.raises(
        ValidationError,
    ):
        ClinicalNotesNodule(
            location="RUL",
            suspicious=True,
        )


# =============================================================================
# Immutability
# =============================================================================


def test_root_schema_is_frozen() -> None:
    extraction = ClinicalNotesExtraction()

    with pytest.raises(
        ValidationError,
    ):
        extraction.patient = ClinicalNotesPatient(
            name="Different Patient",
        )


def test_nested_schema_is_frozen() -> None:
    nodule = ClinicalNotesNodule(
        location="RUL",
    )

    with pytest.raises(
        ValidationError,
    ):
        nodule.location = "LUL"


# =============================================================================
# Decision Isolation
# =============================================================================


def test_extraction_has_no_authorization_decision() -> None:
    """
    Decision ownership belongs exclusively to deterministic application/rules
    logic.
    """

    extraction = ClinicalNotesExtraction()

    assert not hasattr(
        extraction,
        "decision",
    )

    assert not hasattr(
        extraction,
        "approved",
    )

    assert not hasattr(
        extraction,
        "criterion_states",
    )


# =============================================================================
# Serialization
# =============================================================================


def test_extraction_can_be_serialized_for_structured_output() -> None:
    extraction = ClinicalNotesExtraction(
        nodule=ClinicalNotesNodule(
            location="RUL",
            size_long_axis_mm=18.0,
            size_short_axis_mm=15.0,
        ),
        pet=ClinicalNotesPET(
            suv_max=4.2,
            fdg_avid=True,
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

    assert payload["pet"]["suv_max"] == 4.2

    assert payload["pet"]["fdg_avid"] is True