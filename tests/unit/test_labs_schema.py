"""
Unit tests for the laboratory extraction schema.

These tests verify only the extraction contract.

They deliberately do NOT test:

- PDF parsing;
- LLM behavior;
- reference-range interpretation;
- coagulation-status calculation;
- evidence construction;
- C4;
- authorization decisions.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from app.extraction.schemas.labs import (
    CoagulationMeasurements,
    LaboratoryExtraction,
    LaboratoryPatient,
    LaboratoryReportContext,
)


# =============================================================================
# Empty / Unknown State
# =============================================================================


def test_empty_laboratory_extraction_preserves_unknown_values() -> None:
    """
    Missing measurements must remain None.

    In particular, absence of a value must never silently become zero.
    """

    extraction = LaboratoryExtraction()

    assert extraction.patient.name is None
    assert extraction.patient.date_of_birth is None
    assert extraction.patient.mrn is None

    assert extraction.coagulation.pt_seconds is None
    assert extraction.coagulation.inr is None
    assert extraction.coagulation.ptt_seconds is None

    assert extraction.report.collection_date is None
    assert extraction.report.report_date is None


# =============================================================================
# Patient
# =============================================================================


def test_laboratory_patient_can_be_represented() -> None:
    patient = LaboratoryPatient(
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
# Measurements
# =============================================================================


def test_coagulation_measurements_can_be_represented() -> None:
    measurements = CoagulationMeasurements(
        pt_seconds=12.1,
        inr=1.0,
        ptt_seconds=28.4,
    )

    assert measurements.pt_seconds == 12.1
    assert measurements.inr == 1.0
    assert measurements.ptt_seconds == 28.4


def test_partial_measurements_are_allowed() -> None:
    """
    Extraction must support incomplete documents.

    Completeness is evaluated downstream rather than fabricating missing
    measurements.
    """

    measurements = CoagulationMeasurements(
        inr=1.0,
    )

    assert measurements.pt_seconds is None
    assert measurements.inr == 1.0
    assert measurements.ptt_seconds is None


def test_missing_inr_does_not_become_zero() -> None:
    measurements = CoagulationMeasurements(
        pt_seconds=12.1,
        ptt_seconds=28.4,
    )

    assert measurements.inr is None


# =============================================================================
# Numeric Validation
# =============================================================================


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1.0,
        -12.1,
    ],
)
def test_negative_pt_is_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        CoagulationMeasurements(
            pt_seconds=value,
        )


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1.0,
        -2.5,
    ],
)
def test_negative_inr_is_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        CoagulationMeasurements(
            inr=value,
        )


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1.0,
        -28.4,
    ],
)
def test_negative_ptt_is_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        CoagulationMeasurements(
            ptt_seconds=value,
        )


# =============================================================================
# Report Context
# =============================================================================


def test_laboratory_report_context_can_be_represented() -> None:
    context = LaboratoryReportContext(
        collection_date=date(
            2025,
            1,
            20,
        ),
        report_date=date(
            2025,
            1,
            20,
        ),
    )

    assert context.collection_date == date(
        2025,
        1,
        20,
    )

    assert context.report_date == date(
        2025,
        1,
        20,
    )


# =============================================================================
# Complete Extraction
# =============================================================================


def test_complete_laboratory_extraction() -> None:
    extraction = LaboratoryExtraction(
        patient=LaboratoryPatient(
            name="Margaret A. Johnson",
            mrn="847291",
        ),
        coagulation=CoagulationMeasurements(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
        ),
    )

    assert extraction.patient.name == "Margaret A. Johnson"
    assert extraction.patient.mrn == "847291"

    assert extraction.coagulation.pt_seconds == 12.1
    assert extraction.coagulation.inr == 1.0
    assert extraction.coagulation.ptt_seconds == 28.4


# =============================================================================
# Strict Schema Boundary
# =============================================================================


def test_laboratory_extraction_rejects_extra_fields() -> None:
    with pytest.raises(
        ValidationError,
    ):
        LaboratoryExtraction(
            authorization_status="APPROVE",
        )


def test_measurements_reject_coagulation_status() -> None:
    """
    NORMAL / ABNORMAL / UNKNOWN is a deterministic downstream classification.

    The extraction model must not be allowed to supply it.
    """

    with pytest.raises(
        ValidationError,
    ):
        CoagulationMeasurements(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
            status="NORMAL",
        )


def test_measurements_reject_c4_result() -> None:
    """
    C4 belongs to the criterion evaluator, not extraction.
    """

    with pytest.raises(
        ValidationError,
    ):
        CoagulationMeasurements(
            inr=1.0,
            c4_pass=True,
        )


def test_measurements_reject_procedure_safety() -> None:
    """
    The extraction LLM cannot determine procedural suitability.
    """

    with pytest.raises(
        ValidationError,
    ):
        CoagulationMeasurements(
            inr=1.0,
            safe_for_procedure=True,
        )


def test_laboratory_extraction_contains_no_decision_state() -> None:
    extraction = LaboratoryExtraction()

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
# Immutability
# =============================================================================


def test_laboratory_extraction_is_frozen() -> None:
    extraction = LaboratoryExtraction()

    with pytest.raises(
        ValidationError,
    ):
        extraction.coagulation = CoagulationMeasurements(
            inr=1.0,
        )


def test_coagulation_measurements_are_frozen() -> None:
    measurements = CoagulationMeasurements(
        inr=1.0,
    )

    with pytest.raises(
        ValidationError,
    ):
        measurements.inr = 2.0


# =============================================================================
# Serialization
# =============================================================================


def test_laboratory_extraction_serializes_for_structured_output() -> None:
    extraction = LaboratoryExtraction(
        coagulation=CoagulationMeasurements(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
        ),
    )

    payload = extraction.model_dump(
        mode="json",
    )

    assert payload["coagulation"]["pt_seconds"] == 12.1
    assert payload["coagulation"]["inr"] == 1.0
    assert payload["coagulation"]["ptt_seconds"] == 28.4


# =============================================================================
# Determinism
# =============================================================================


def test_same_input_produces_same_schema_value() -> None:
    first = LaboratoryExtraction(
        coagulation=CoagulationMeasurements(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
        ),
    )

    second = LaboratoryExtraction(
        coagulation=CoagulationMeasurements(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
        ),
    )

    assert first == second

    assert (
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
    )