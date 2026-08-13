"""
Unit tests for the pulmonary-function extraction schema.

These tests protect the boundary between:

    source-document extraction

and:

    deterministic medical criteria.

They deliberately do NOT test:

- PDF parsing;
- LLM provider behavior;
- C4 thresholds;
- evidence construction;
- authorization decisions.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from app.extraction.schemas.pft import (
    PulmonaryFunctionExtraction,
    PulmonaryFunctionInterpretation,
    PulmonaryFunctionMeasurements,
    PulmonaryFunctionPatient,
    PulmonaryFunctionReportContext,
)


# =============================================================================
# Unknown / Missing State
# =============================================================================


def test_empty_pft_extraction_preserves_unknown_values() -> None:
    extraction = PulmonaryFunctionExtraction()

    assert extraction.patient.name is None
    assert extraction.patient.date_of_birth is None
    assert extraction.patient.mrn is None

    assert extraction.measurements.fev1_percent_predicted is None
    assert extraction.measurements.dlco_percent_predicted is None

    assert extraction.interpretation.procedure_tolerated is None
    assert extraction.interpretation.interpretation_text is None

    assert extraction.report.test_date is None
    assert extraction.report.report_date is None


def test_missing_measurements_do_not_become_zero() -> None:
    extraction = PulmonaryFunctionExtraction()

    assert extraction.measurements.fev1_percent_predicted is None
    assert extraction.measurements.dlco_percent_predicted is None

    assert extraction.measurements.fev1_percent_predicted != 0
    assert extraction.measurements.dlco_percent_predicted != 0


# =============================================================================
# Patient Identity
# =============================================================================


def test_pft_patient_can_be_represented() -> None:
    patient = PulmonaryFunctionPatient(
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


def test_pft_measurements_can_be_represented() -> None:
    measurements = PulmonaryFunctionMeasurements(
        fev1_percent_predicted=62.0,
        dlco_percent_predicted=58.0,
    )

    assert measurements.fev1_percent_predicted == 62.0
    assert measurements.dlco_percent_predicted == 58.0


def test_partial_pft_measurements_are_allowed() -> None:
    measurements = PulmonaryFunctionMeasurements(
        fev1_percent_predicted=62.0,
    )

    assert measurements.fev1_percent_predicted == 62.0
    assert measurements.dlco_percent_predicted is None


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1.0,
        -62.0,
    ],
)
def test_negative_fev1_percent_predicted_is_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionMeasurements(
            fev1_percent_predicted=value,
        )


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        -1.0,
        -58.0,
    ],
)
def test_negative_dlco_percent_predicted_is_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionMeasurements(
            dlco_percent_predicted=value,
        )


# =============================================================================
# Explicit Interpretation
# =============================================================================


def test_explicit_procedure_tolerance_can_be_represented() -> None:
    interpretation = PulmonaryFunctionInterpretation(
        procedure_tolerated=True,
        interpretation_text=(
            "Pulmonary reserve is considered adequate for the planned "
            "bronchoscopic procedure."
        ),
    )

    assert interpretation.procedure_tolerated is True

    assert (
        interpretation.interpretation_text
        == (
            "Pulmonary reserve is considered adequate for the planned "
            "bronchoscopic procedure."
        )
    )


def test_procedure_tolerance_can_remain_unknown() -> None:
    interpretation = PulmonaryFunctionInterpretation()

    assert interpretation.procedure_tolerated is None


def test_numeric_measurements_do_not_automatically_create_tolerance() -> None:
    """
    This is one of the most important extraction-boundary tests.

    Having FEV1 and DLCO values must not automatically create a clinical
    conclusion.
    """

    extraction = PulmonaryFunctionExtraction(
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            dlco_percent_predicted=58.0,
        ),
    )

    assert extraction.interpretation.procedure_tolerated is None


# =============================================================================
# Report Metadata
# =============================================================================


def test_pft_report_context_can_be_represented() -> None:
    report = PulmonaryFunctionReportContext(
        test_date=date(
            2025,
            1,
            21,
        ),
        report_date=date(
            2025,
            1,
            21,
        ),
    )

    assert report.test_date == date(
        2025,
        1,
        21,
    )

    assert report.report_date == date(
        2025,
        1,
        21,
    )


# =============================================================================
# Complete Extraction
# =============================================================================


def test_complete_pft_extraction() -> None:
    extraction = PulmonaryFunctionExtraction(
        patient=PulmonaryFunctionPatient(
            name="Margaret A. Johnson",
            mrn="847291",
        ),
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            dlco_percent_predicted=58.0,
        ),
        interpretation=PulmonaryFunctionInterpretation(
            procedure_tolerated=True,
            interpretation_text=(
                "Patient is expected to tolerate bronchoscopic procedure."
            ),
        ),
    )

    assert extraction.patient.name == "Margaret A. Johnson"
    assert extraction.patient.mrn == "847291"

    assert extraction.measurements.fev1_percent_predicted == 62.0
    assert extraction.measurements.dlco_percent_predicted == 58.0

    assert extraction.interpretation.procedure_tolerated is True


# =============================================================================
# Extraction / Decision Separation
# =============================================================================


def test_pft_extraction_rejects_decision_status() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionExtraction(
            decision="APPROVE",
        )


def test_pft_extraction_rejects_c4_result() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionExtraction(
            c4_pass=True,
        )


def test_measurements_reject_c4_result() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            c4_pass=True,
        )


def test_measurements_reject_medical_suitability() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            medically_suitable=True,
        )


def test_measurements_reject_authorization_recommendation() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionMeasurements(
            dlco_percent_predicted=58.0,
            approve=True,
        )


def test_pft_extraction_has_no_decision_fields() -> None:
    extraction = PulmonaryFunctionExtraction()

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
        "criteria",
    )

    assert not hasattr(
        extraction,
        "c4_pass",
    )


# =============================================================================
# Strictness
# =============================================================================


def test_pft_extraction_rejects_extra_fields() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionExtraction(
            unexpected_field="value",
        )


def test_measurements_reject_extra_fields() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            unknown_measurement=100,
        )


# =============================================================================
# Immutability
# =============================================================================


def test_pft_extraction_is_frozen() -> None:
    extraction = PulmonaryFunctionExtraction()

    with pytest.raises(
        ValidationError,
    ):
        extraction.measurements = PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
        )


def test_pft_measurements_are_frozen() -> None:
    measurements = PulmonaryFunctionMeasurements(
        fev1_percent_predicted=62.0,
    )

    with pytest.raises(
        ValidationError,
    ):
        measurements.fev1_percent_predicted = 70.0


# =============================================================================
# Serialization
# =============================================================================


def test_pft_extraction_serializes_for_structured_output() -> None:
    extraction = PulmonaryFunctionExtraction(
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            dlco_percent_predicted=58.0,
        ),
    )

    payload = extraction.model_dump(
        mode="json",
    )

    assert (
        payload["measurements"]["fev1_percent_predicted"]
        == 62.0
    )

    assert (
        payload["measurements"]["dlco_percent_predicted"]
        == 58.0
    )


# =============================================================================
# Determinism
# =============================================================================


def test_same_pft_input_produces_same_schema_value() -> None:
    first = PulmonaryFunctionExtraction(
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            dlco_percent_predicted=58.0,
        ),
    )

    second = PulmonaryFunctionExtraction(
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            dlco_percent_predicted=58.0,
        ),
    )

    assert first == second

    assert (
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
    )