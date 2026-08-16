"""
Contract tests for the public medical-review API schemas.

These tests protect the assignment response structure.

They intentionally do not test:

- PDF parsing;
- extraction;
- C1-C4;
- FastAPI routing;
- LLM behavior.

Their purpose is to prevent accidental changes to the public JSON contract.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from app.api.schemas import (
    CaseReviewResponse,
    ClinicalSummaryResponse,
    PatientResponse,
    ProcedureRequestResponse,
    RecommendationResponse,
)
from app.domain.decisions import DecisionStatus


def build_response() -> CaseReviewResponse:
    return CaseReviewResponse(
        case_id="PA-2025-847291",
        patient=PatientResponse(
            name="Margaret A. Johnson",
            date_of_birth=date(1952, 3, 15),
            mrn="847291",
        ),
        request=ProcedureRequestResponse(
            procedure=(
                "Robotic-Assisted Transbronchial Lung Biopsy"
            ),
            cpt_codes=(
                "31629",
                "31632",
                "77012",
            ),
            requested_date=date(2025, 12, 10),
        ),
        clinical_summary=ClinicalSummaryResponse(
            finding=(
                "Suspicious right upper lobe pulmonary nodule"
            ),
            nodule_size="18 x 15 mm",
            lung_rads="4B",
            suv_max=4.2,
            fev1_percent=62,
            dlco_percent=58,
            coagulation_status="Normal",
        ),
        recommendation=RecommendationResponse(
            status=DecisionStatus.APPROVE,
            reason=(
                "The clinical findings support tissue diagnosis, "
                "and the requested procedure is appropriate based "
                "on the lesion location and the patient's pulmonary "
                "condition."
            ),
        ),
    )


def test_response_has_exact_top_level_contract() -> None:
    response = build_response()

    payload = response.model_dump(
        mode="json",
    )

    assert set(payload) == {
        "case_id",
        "patient",
        "request",
        "clinical_summary",
        "recommendation",
    }


def test_patient_has_exact_contract() -> None:
    payload = build_response().model_dump(
        mode="json",
    )

    assert payload["patient"] == {
        "name": "Margaret A. Johnson",
        "date_of_birth": "1952-03-15",
        "mrn": "847291",
    }


def test_request_has_exact_contract() -> None:
    payload = build_response().model_dump(
        mode="json",
    )

    assert payload["request"] == {
        "procedure": (
            "Robotic-Assisted Transbronchial Lung Biopsy"
        ),
        "cpt_codes": [
            "31629",
            "31632",
            "77012",
        ],
        "requested_date": "2025-12-10",
    }


def test_clinical_summary_has_exact_contract() -> None:
    payload = build_response().model_dump(
        mode="json",
    )

    assert payload["clinical_summary"] == {
        "finding": (
            "Suspicious right upper lobe pulmonary nodule"
        ),
        "nodule_size": "18 x 15 mm",
        "lung_rads": "4B",
        "suv_max": 4.2,
        "fev1_percent": 62.0,
        "dlco_percent": 58.0,
        "coagulation_status": "Normal",
    }


def test_recommendation_has_exact_contract() -> None:
    payload = build_response().model_dump(
        mode="json",
    )

    recommendation = payload["recommendation"]

    assert set(recommendation) == {
        "status",
        "reason",
    }

    assert recommendation["status"] == "APPROVE"

    assert recommendation["reason"]


def test_response_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        PatientResponse(
            name="Margaret A. Johnson",
            unexpected_field="must fail",
        )


def test_recommendation_rejects_invalid_status() -> None:
    with pytest.raises(ValidationError):
        RecommendationResponse(
            status="DENY",
            reason="Invalid status.",
        )


def test_manual_review_is_valid_public_status() -> None:
    recommendation = RecommendationResponse(
        status=DecisionStatus.MANUAL_REVIEW,
        reason="Manual review is required.",
    )

    assert (
        recommendation.status
        == DecisionStatus.MANUAL_REVIEW
    )