"""
Public API schemas for medical case review.

This module defines the external response contract required by the
AI Medical Case Review assignment.

Important architectural boundary:

    Internal pipeline models
        ↓
    API mapping
        ↓
    CaseReviewResponse
        ↓
    JSON response

The public API must not expose internal orchestration objects such as:

- ReviewCaseResult
- EvidenceCollection
- ConsistencyResult
- CriteriaResult
- provenance records
- rule versions
- internal run metadata

Those objects remain available through internal/diagnostic APIs.

This module contains API contracts only.

It does NOT:

- parse PDFs;
- call an LLM;
- evaluate C1-C4;
- make approval decisions;
- generate recommendation reasons;
- infer clinical facts.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from app.domain.decisions import DecisionStatus


# =============================================================================
# Shared API Model
# =============================================================================


class APIModel(BaseModel):
    """
    Strict base model for public API contracts.

    extra="forbid":
        prevents accidental fields from leaking into the API.

    frozen=True:
        responses represent immutable snapshots of completed reviews.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Patient
# =============================================================================


class PatientResponse(APIModel):
    """
    Patient identity exposed in the assignment response.

    Values originate from validated ClinicalFacts.
    """

    name: str | None = None

    date_of_birth: date | None = None

    mrn: str | None = None


# =============================================================================
# Request
# =============================================================================


class ProcedureRequestResponse(APIModel):
    """
    Requested procedure information.

    `procedure` intentionally follows the field name required by the
    assignment even though the internal domain model may call this
    `procedure_name`.
    """

    procedure: str | None = None

    cpt_codes: tuple[str, ...] = ()

    requested_date: date | None = None


# =============================================================================
# Clinical Summary
# =============================================================================


class ClinicalSummaryResponse(APIModel):
    """
    Concise decision-relevant clinical summary.

    Every field must be derived from validated ClinicalFacts.

    This model must never independently interpret medical evidence.
    """

    finding: str | None = None

    nodule_size: str | None = None

    lung_rads: str | None = None

    suv_max: float | None = None

    fev1_percent: float | None = None

    dlco_percent: float | None = None

    coagulation_status: str | None = None


# =============================================================================
# Recommendation
# =============================================================================


class RecommendationResponse(APIModel):
    """
    Final recommendation exposed by the public API.

    status:
        Comes exclusively from deterministic CaseEvaluationResult.

    reason:
        Comes from the reason-generation layer after the decision exists.

    This model has no decision authority.
    """

    status: DecisionStatus

    reason: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )


# =============================================================================
# Complete Assignment Response
# =============================================================================


class CaseReviewResponse(APIModel):
    """
    Required external response contract.

    Example:

        {
            "case_id": "PA-2025-847291",
            "patient": {
                "name": "Margaret A. Johnson",
                "date_of_birth": "1952-03-15",
                "mrn": "847291"
            },
            "request": {
                "procedure":
                    "Robotic-Assisted Transbronchial Lung Biopsy",
                "cpt_codes": [
                    "31629",
                    "31632",
                    "77012"
                ],
                "requested_date": "2025-12-10"
            },
            "clinical_summary": {
                "finding":
                    "Suspicious right upper lobe pulmonary nodule",
                "nodule_size": "18 x 15 mm",
                "lung_rads": "4B",
                "suv_max": 4.2,
                "fev1_percent": 62,
                "dlco_percent": 58,
                "coagulation_status": "Normal"
            },
            "recommendation": {
                "status": "APPROVE",
                "reason": "..."
            }
        }

    Internal audit information is intentionally absent.
    """

    case_id: str = Field(
        ...,
        min_length=1,
    )

    patient: PatientResponse

    request: ProcedureRequestResponse

    clinical_summary: ClinicalSummaryResponse

    recommendation: RecommendationResponse