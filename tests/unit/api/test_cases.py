"""
Unit tests for the case-review API layer.

These tests verify the boundary between:

    HTTP/API models
        ↓
    ReviewCase application service
        ↓
    ReviewCaseResult
        ↓
    public assignment response

The tests intentionally do NOT test:

- real PDF parsing;
- PyMuPDF;
- real structured extraction;
- real LLM calls;
- C1-C4 algorithms;
- FastAPI application startup;
- Docker;
- the complete five-document golden case.

Those concerns belong to integration/E2E tests.

The important invariants here are:

1. HTTP input maps correctly to ReviewCaseRequest.
2. Internal fields do not leak into the public response.
3. recommendation.status comes only from deterministic evaluation.
4. recommendation.reason comes only from the reason layer.
5. formatting does not become medical reasoning.
6. technical pipeline failures remain HTTP failures.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.api.cases import (
    CaseReviewRequest,
    CaseReviewResponseMapper,
    ReviewDocumentRequest,
    _application_error_to_http,
    _to_application_request,
)
from app.application.review_case import (
    ParsingQualityGateError,
    ProvenanceContractError,
)
from app.domain.case import ConsistencyResult
from app.domain.decisions import (
    DecisionCause,
    DecisionStatus,
)
from app.domain.documents import DocumentType
from app.domain.evidence import EvidenceCollection
from app.domain.facts import ClinicalFacts
from app.reasoning.base import ReasonResult
from app.domain.facts import CoagulationStatus
from app.rules.coagulation import CoagulationAssessment


# =============================================================================
# Generic Test Helper
# =============================================================================


class Object:
    """
    Tiny attribute container.

    Used only where constructing an unrelated internal object would make the
    API mapper test unnecessarily dependent on another layer.

    Domain objects that are part of the public mapping contract use their real
    production models.
    """

    def __init__(
        self,
        **values: Any,
    ) -> None:
        self.__dict__.update(values)


# =============================================================================
# Request Fixtures / Builders
# =============================================================================


def document_request(
    *,
    document_id: str = "04_Laboratory_Results",
    document_type: DocumentType = DocumentType.LAB_RESULTS,
) -> ReviewDocumentRequest:
    return ReviewDocumentRequest(
        document_id=document_id,
        document_type=document_type,
        path=Path(
            f"/data/{document_id}.pdf"
        ),
    )


def api_request(
    *documents: ReviewDocumentRequest,
) -> CaseReviewRequest:
    return CaseReviewRequest(
        documents=documents,
        run_id="run-test",
        trace_id="trace-test",
    )


# =============================================================================
# Public Result Builder
# =============================================================================


def review_result(
    *,
    status: DecisionStatus = DecisionStatus.APPROVE,
    reason: str = (
        "The clinical findings support tissue diagnosis, "
        "and the requested procedure is appropriate."
    ),
) -> Any:
    """
    Build the minimum ReviewCaseResult-like object needed by the API mapper.

    The API mapper depends on the public ReviewCaseResult contract:

        case_id
        facts
        evaluation.status
        reason.reason

    The mapper must not depend on private orchestration state.
    """

    facts = ClinicalFacts.model_validate(
        {
            "patient": {
                "name": "Margaret A. Johnson",
                "date_of_birth": "1952-03-15",
                "mrn": "847291",
            },
            "request": {
                "procedure_name": (
                    "Robotic-Assisted Transbronchial Lung Biopsy"
                ),
                "cpt_codes": [
                    "31629",
                    "31632",
                    "77012",
                ],
            },
            "nodule": {
                "finding": "Suspicious right upper lobe pulmonary nodule",
                "lung_rads": "4B",
                "size_long_axis_mm": 18.0,
                "size_short_axis_mm": 15.0,
            },
            "pet": {
                "suv_max": 4.2,
            },
            "pulmonary_function": {
                "fev1_percent_predicted": 62.0,
                "dlco_percent_predicted": 58.0,
            },
            "coagulation": {
                "pt_seconds": 12.1,
                "inr": 1.0,
                "ptt_seconds": 28.4,
            },
        }
    )

    return Object(
        case_id="PA-2025-847291",
        run_id="run-test",
        trace_id="trace-test",
        facts=facts,
        consistency=ConsistencyResult(
            conflicts=[],
        ),
        evidence=EvidenceCollection(
            case_id="PA-2025-847291",
            facts=[],
        ),
        evaluation=Object(
            case_id="PA-2025-847291",
            status=status,
            cause=(
                DecisionCause.ALL_CRITERIA_PASSED
                if status == DecisionStatus.APPROVE
                else DecisionCause.INSUFFICIENT_EVIDENCE
            ),
            rule_version="test-rules",
            coagulation=CoagulationAssessment(
                status=CoagulationStatus.NORMAL,
            ),
        ),
        reason=ReasonResult(
            case_id="PA-2025-847291",
            status=status,
            reason=reason,
            generator="template",
        ),
    )


# =============================================================================
# Request Validation
# =============================================================================


def test_request_requires_at_least_one_document() -> None:
    with pytest.raises(ValidationError):
        CaseReviewRequest(
            documents=(),
        )


def test_request_rejects_duplicate_document_ids() -> None:
    with pytest.raises(
        ValidationError,
        match="Duplicate document_id",
    ):
        CaseReviewRequest(
            documents=(
                document_request(
                    document_id="same",
                    document_type=DocumentType.LAB_RESULTS,
                ),
                document_request(
                    document_id="same",
                    document_type=DocumentType.PFT,
                ),
            ),
        )


def test_request_rejects_duplicate_document_types() -> None:
    with pytest.raises(
        ValidationError,
        match="Duplicate document types",
    ):
        CaseReviewRequest(
            documents=(
                document_request(
                    document_id="labs-001",
                    document_type=DocumentType.LAB_RESULTS,
                ),
                document_request(
                    document_id="labs-002",
                    document_type=DocumentType.LAB_RESULTS,
                ),
            ),
        )


def test_request_rejects_unknown_document_type() -> None:
    with pytest.raises(
        ValidationError,
        match="UNKNOWN",
    ):
        CaseReviewRequest(
            documents=(
                document_request(
                    document_id="unknown-001",
                    document_type=DocumentType.UNKNOWN,
                ),
            ),
        )


# =============================================================================
# HTTP -> Application Mapping
# =============================================================================


def test_api_request_maps_to_review_case_request() -> None:
    request = api_request(
        document_request(
            document_id="04_Laboratory_Results",
            document_type=DocumentType.LAB_RESULTS,
        ),
        document_request(
            document_id="05_Pulmonary_Function_Tests",
            document_type=DocumentType.PFT,
        ),
    )

    result = _to_application_request(
        case_id="PA-2025-847291",
        request=request,
    )

    assert result.case_id == "PA-2025-847291"

    assert result.run_id == "run-test"

    assert result.trace_id == "trace-test"

    assert len(result.documents) == 2

    assert (
        result.documents[0].document_id
        == "04_Laboratory_Results"
    )

    assert (
        result.documents[0].document_type
        == DocumentType.LAB_RESULTS
    )

    assert result.documents[0].path == Path(
        "/data/04_Laboratory_Results.pdf"
    )

    assert (
        result.documents[1].document_type
        == DocumentType.PFT
    )


# =============================================================================
# Response Contract
# =============================================================================


def test_mapper_returns_exact_top_level_assignment_contract() -> None:
    response = CaseReviewResponseMapper.map(
        review_result()
    )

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

    # Internal orchestration/audit fields must not leak.
    assert "run_id" not in payload
    assert "trace_id" not in payload
    assert "evidence" not in payload
    assert "consistency" not in payload
    assert "criteria" not in payload
    assert "rule_version" not in payload


def test_mapper_preserves_case_id() -> None:
    response = CaseReviewResponseMapper.map(
        review_result()
    )

    assert response.case_id == "PA-2025-847291"


def test_mapper_maps_patient_identity() -> None:
    response = CaseReviewResponseMapper.map(
        review_result()
    )

    payload = response.model_dump(
        mode="json",
    )

    assert payload["patient"] == {
        "name": "Margaret A. Johnson",
        "date_of_birth": "1952-03-15",
        "mrn": "847291",
    }


def test_mapper_maps_requested_procedure() -> None:
    response = CaseReviewResponseMapper.map(
        review_result()
    )

    assert response.request.procedure == (
        "Robotic-Assisted Transbronchial Lung Biopsy"
    )

    assert response.request.cpt_codes == (
        "31629",
        "31632",
        "77012",
    )


# =============================================================================
# Clinical Summary Formatting
# =============================================================================


def test_mapper_formats_two_nodule_dimensions() -> None:
    response = CaseReviewResponseMapper.map(
        review_result()
    )

    assert (
        response.clinical_summary.nodule_size
        == "18 x 15 mm"
    )


def test_mapper_maps_clinical_measurements() -> None:
    response = CaseReviewResponseMapper.map(
        review_result()
    )

    summary = response.clinical_summary

    assert summary.lung_rads == "4B"
    assert summary.suv_max == 4.2
    assert summary.fev1_percent == 62.0
    assert summary.dlco_percent == 58.0


def test_nodule_size_returns_none_when_dimensions_missing() -> None:
    facts = ClinicalFacts()

    result = Object(
        case_id="PA-001",
        facts=facts,
        evaluation=Object(
            status=DecisionStatus.MANUAL_REVIEW,
        ),
        reason=ReasonResult(
            case_id="PA-001",
            status=DecisionStatus.MANUAL_REVIEW,
            reason="Insufficient evidence.",
            generator="template",
        ),
    )

    response = CaseReviewResponseMapper.map(
        result
    )

    assert response.clinical_summary.nodule_size is None


def test_nodule_size_can_format_single_available_dimension() -> None:
    facts = ClinicalFacts.model_validate(
        {
            "nodule": {
                "size_long_axis_mm": 18.0,
            },
        }
    )

    result = Object(
        case_id="PA-001",
        facts=facts,
        evaluation=Object(
            status=DecisionStatus.MANUAL_REVIEW,
        ),
        reason=ReasonResult(
            case_id="PA-001",
            status=DecisionStatus.MANUAL_REVIEW,
            reason="Additional review is required.",
            generator="template",
        ),
    )

    response = CaseReviewResponseMapper.map(
        result
    )

    assert (
        response.clinical_summary.nodule_size
        == "18 mm"
    )


# =============================================================================
# Decision Authority Boundary
# =============================================================================


def test_recommendation_status_comes_from_evaluation() -> None:
    """
    Critical safety/architecture test.

    The API mapper must preserve the deterministic decision exactly.
    """

    response = CaseReviewResponseMapper.map(
        review_result(
            status=DecisionStatus.MANUAL_REVIEW,
        )
    )

    assert (
        response.recommendation.status
        == DecisionStatus.MANUAL_REVIEW
    )


def test_recommendation_reason_comes_from_reason_layer() -> None:
    """
    The API must not manufacture its own explanation.
    """

    expected = (
        "Exact explanation produced by the reason generator."
    )

    response = CaseReviewResponseMapper.map(
        review_result(
            reason=expected,
        )
    )

    assert response.recommendation.reason == expected


def test_mapper_uses_deterministic_coagulation_assessment() -> None:
    """
    The API must render the status already produced by deterministic rules.

    It must not recalculate PT/INR/PTT thresholds in the response layer.
    """

    result = review_result()

    response = CaseReviewResponseMapper.map(
        result
    )

    assert (
        response.clinical_summary.coagulation_status
        == "Normal"
    )



# =============================================================================
# Assignment JSON Shape
# =============================================================================


def test_mapper_serializes_assignment_response_shape() -> None:
    payload = CaseReviewResponseMapper.map(
        review_result()
    ).model_dump(
        mode="json",
    )

    assert payload["case_id"] == "PA-2025-847291"

    assert payload["patient"] == {
        "name": "Margaret A. Johnson",
        "date_of_birth": "1952-03-15",
        "mrn": "847291",
    }

    assert payload["request"]["procedure"] == (
        "Robotic-Assisted Transbronchial Lung Biopsy"
    )

    assert payload["request"]["cpt_codes"] == [
        "31629",
        "31632",
        "77012",
    ]

    assert payload["clinical_summary"]["nodule_size"] == (
        "18 x 15 mm"
    )

    assert payload["clinical_summary"]["lung_rads"] == "4B"

    assert payload["clinical_summary"]["suv_max"] == 4.2

    assert payload["clinical_summary"]["fev1_percent"] == 62.0

    assert payload["clinical_summary"]["dlco_percent"] == 58.0

    assert payload["recommendation"]["status"] == "APPROVE"

    assert payload["recommendation"]["reason"]


# =============================================================================
# Technical Failure Translation
# =============================================================================


def test_parsing_failure_becomes_422_not_manual_review() -> None:
    error = ParsingQualityGateError(
        "Parsed document quality is insufficient."
    )

    http_error = _application_error_to_http(
        error
    )

    assert isinstance(
        http_error,
        HTTPException,
    )

    assert http_error.status_code == 422

    assert http_error.detail["code"] == (
        "PARSING_QUALITY_INSUFFICIENT"
    )

    assert "recommendation" not in http_error.detail


def test_provenance_failure_becomes_422_not_medical_decision() -> None:
    error = ProvenanceContractError(
        "Provenance document_id mismatch."
    )

    http_error = _application_error_to_http(
        error
    )

    assert http_error.status_code == 422

    assert http_error.detail["code"] == (
        "PROVENANCE_CONTRACT_ERROR"
    )

    assert "recommendation" not in http_error.detail


def test_unknown_application_failure_is_sanitized() -> None:
    """
    Unexpected internal exceptions should not leak arbitrary implementation
    details to the API client.
    """

    error = RuntimeError(
        "database password=secret-value"
    )

    http_error = _application_error_to_http(
        error
    )

    assert http_error.status_code == 500

    assert http_error.detail == {
        "code": "CASE_REVIEW_FAILED",
        "message": "Case review failed.",
    }

    assert (
        "secret-value"
        not in str(http_error.detail)
    )