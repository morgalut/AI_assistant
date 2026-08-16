"""
Case-review HTTP API.

This module exposes the main Prior Authorization review endpoint.

Architecture:

    HTTP request
        ↓
    CaseReviewRequest
        ↓
    ReviewCase
        ↓
    ReviewCaseResult
        ↓
    CaseReviewResponseMapper
        ↓
    CaseReviewResponse
        ↓
    JSON

Important boundary:

The API layer does NOT make medical decisions.

It may:

- validate HTTP input;
- translate HTTP input into ReviewCaseRequest;
- execute ReviewCase;
- translate ReviewCaseResult into the public assignment response;
- translate known application failures into HTTP errors.

It must NOT:

- calculate C1-C4;
- change APPROVE / MANUAL_REVIEW;
- call an LLM directly;
- parse PDFs directly;
- invent clinical facts;
- infer missing evidence;
- override deterministic evaluation.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.api.schemas import (
    CaseReviewResponse,
    ClinicalSummaryResponse,
    PatientResponse,
    ProcedureRequestResponse,
    RecommendationResponse,
)
from app.application.review_case import (
    ExtractionContractError,
    ParsingQualityGateError,
    ProvenanceContractError,
    ReviewCase,
    ReviewCaseRequest,
    ReviewCaseResult,
    ReviewDocument,
)
from app.domain.documents import DocumentType


# =============================================================================
# Router
# =============================================================================


router = APIRouter(
    prefix="/api/v1/cases",
    tags=["cases"],
)


# =============================================================================
# Request Models
# =============================================================================


class CaseAPIModel(BaseModel):
    """
    Strict base model for case API requests.
    """

    model_config = ConfigDict(
        extra="forbid",
    )


class ReviewDocumentRequest(CaseAPIModel):
    """
    One medical document submitted for review.

    Example:

        {
            "document_id": "03_CT_Chest_Report",
            "document_type": "CT_CHEST",
            "path": "/data/03_CT_Chest_Report.pdf"
        }

    `path` is appropriate for the current filesystem-based MVP.

    Multipart upload support can be introduced later without changing
    ReviewCase itself.
    """

    document_id: str = Field(
        ...,
        min_length=1,
    )

    document_type: DocumentType

    path: Path


class CaseReviewRequest(CaseAPIModel):
    """
    HTTP request body for one Prior Authorization review.

    case_id is intentionally taken from the URL rather than duplicated here.
    """

    documents: tuple[ReviewDocumentRequest, ...] = Field(
        ...,
        min_length=1,
    )

    run_id: str | None = Field(
        default=None,
        min_length=1,
    )

    trace_id: str | None = Field(
        default=None,
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_documents(
        self,
    ) -> "CaseReviewRequest":
        """
        Reject obviously ambiguous packets at the HTTP boundary.

        ReviewCase performs its own validation as well.

        Keeping this validation here gives API callers an earlier and clearer
        error while preserving the application-layer invariant.
        """

        document_ids = [
            document.document_id
            for document in self.documents
        ]

        if len(document_ids) != len(set(document_ids)):
            raise ValueError(
                "Duplicate document_id values are not allowed."
            )

        document_types = [
            document.document_type
            for document in self.documents
        ]

        if len(document_types) != len(set(document_types)):
            raise ValueError(
                "Duplicate document types are not allowed."
            )

        if DocumentType.UNKNOWN in document_types:
            raise ValueError(
                "Document type UNKNOWN cannot be reviewed."
            )

        return self


# =============================================================================
# Dependency Boundary
# =============================================================================


ReviewCaseProvider = Callable[[], ReviewCase]


def get_review_case() -> ReviewCase:
    """
    Resolve the configured ReviewCase application service.

    The concrete dependency graph belongs in app/main.py.

    app/main.py should override this dependency with the fully composed
    ReviewCase instance during application startup.

    Keeping construction outside this module prevents the HTTP layer from
    depending directly on:

        PyMuPDF
        extraction providers
        LLM providers
        rule-engine implementations
        tracing implementations
    """

    raise RuntimeError(
        "ReviewCase dependency has not been configured. "
        "Configure get_review_case in app/main.py."
    )


ReviewCaseDependency = Annotated[
    ReviewCase,
    Depends(get_review_case),
]


# =============================================================================
# Public Response Mapping
# =============================================================================


class CaseReviewResponseMapper:
    """
    Map internal ReviewCaseResult into the assignment response contract.

    This mapper performs representation transformations only.

    Examples of allowed transformations:

        procedure_name
            ↓
        procedure

        long_axis=18, short_axis=15
            ↓
        "18 x 15 mm"

    It must NOT perform clinical reasoning.

    For example, it must not independently decide that coagulation is normal
    unless the domain model already exposes that conclusion or a dedicated
    deterministic domain policy is supplied.
    """

    @classmethod
    def map(
        cls,
        result: ReviewCaseResult,
    ) -> CaseReviewResponse:
        """
        Build the public response.

        The authoritative recommendation status comes exclusively from:

            result.evaluation.status

        The explanatory text comes exclusively from:

            result.reason.reason
        """

        facts = result.facts

        return CaseReviewResponse(
            case_id=result.case_id,
            patient=PatientResponse(
                name=facts.patient.name,
                date_of_birth=facts.patient.date_of_birth,
                mrn=facts.patient.mrn,
            ),
            request=ProcedureRequestResponse(
                procedure=cls._procedure_name(
                    facts
                ),
                cpt_codes=tuple(
                    facts.request.cpt_codes
                ),
                requested_date=cls._requested_date(
                    facts
                ),
            ),
            clinical_summary=ClinicalSummaryResponse(
                finding=facts.nodule.finding,
                nodule_size=cls._nodule_size(
                    facts
                ),
                lung_rads=facts.nodule.lung_rads,
                suv_max=facts.pet.suv_max,
                fev1_percent=(
                    facts
                    .pulmonary_function
                    .fev1_percent_predicted
                ),
                dlco_percent=(
                    facts
                    .pulmonary_function
                    .dlco_percent_predicted
                ),
                coagulation_status=(
                    cls._coagulation_status(
                        result
                    )
                ),
            ),
            recommendation=RecommendationResponse(
                status=result.evaluation.status,
                reason=result.reason.reason,
            ),
        )

    # =========================================================================
    # Request Mapping
    # =========================================================================

    @staticmethod
    def _procedure_name(
        facts: object,
    ) -> str | None:
        """
        Map the canonical procedure name.

        No fallback text is fabricated.
        """

        request = getattr(
            facts,
            "request",
            None,
        )

        if request is None:
            return None

        return getattr(
            request,
            "procedure_name",
            None,
        )

    @staticmethod
    def _requested_date(
        facts: object,
    ):
        """
        Return requested_date only when the domain currently exposes it.

        This compatibility boundary is temporary.

        Once ProcedureRequest is confirmed to contain requested_date,
        this method should use direct typed access instead.
        """

        request = getattr(
            facts,
            "request",
            None,
        )

        if request is None:
            return None

        return getattr(
            request,
            "requested_date",
            None,
        )

    # =========================================================================
    # Clinical Summary Mapping
    # =========================================================================

    @classmethod
    def _nodule_size(
        cls,
        facts: object,
    ) -> str | None:
        """
        Format nodule dimensions for the assignment response.

        Example:

            18.0 + 15.0
                ↓
            "18 x 15 mm"

        This is formatting, not medical interpretation.
        """

        nodule = getattr(
            facts,
            "nodule",
            None,
        )

        if nodule is None:
            return None

        long_axis = getattr(
            nodule,
            "size_long_axis_mm",
            None,
        )

        short_axis = getattr(
            nodule,
            "size_short_axis_mm",
            None,
        )

        if (
            long_axis is None
            and short_axis is None
        ):
            return None

        if (
            long_axis is not None
            and short_axis is not None
        ):
            return (
                f"{cls._format_number(long_axis)} x "
                f"{cls._format_number(short_axis)} mm"
            )

        value = (
            long_axis
            if long_axis is not None
            else short_axis
        )

        return (
            f"{cls._format_number(value)} mm"
        )

    @staticmethod
    def _format_number(
        value: int | float,
    ) -> str:
        """
        Format measurements without unnecessary trailing zeros.

        Examples:

            18.0 -> "18"
            15.5 -> "15.5"
        """

        return f"{value:g}"

    @staticmethod
    def _coagulation_status(
        result: ReviewCaseResult,
    ) -> str | None:
        """
        Map the deterministic coagulation assessment to the public contract.

        The API performs representation formatting only. PT/INR/PTT ranges
        are evaluated by app.rules.coagulation using the active RuleConfig.
        """

        assessment = getattr(
            result.evaluation,
            "coagulation",
            None,
        )

        if assessment is None:
            return None

        value = assessment.status.value

        if value == "UNKNOWN":
            return None

        return value.title()


# =============================================================================
# Application Request Mapping
# =============================================================================


def _to_application_request(
    *,
    case_id: str,
    request: CaseReviewRequest,
) -> ReviewCaseRequest:
    """
    Translate the HTTP contract into the application contract.

    No business logic occurs here.
    """

    documents = tuple(
        ReviewDocument(
            document_id=document.document_id,
            document_type=document.document_type,
            path=document.path,
        )
        for document in request.documents
    )

    return ReviewCaseRequest(
        case_id=case_id,
        documents=documents,
        run_id=request.run_id,
        trace_id=request.trace_id,
    )


# =============================================================================
# Error Translation
# =============================================================================


def _application_error_to_http(
    error: Exception,
) -> HTTPException:
    """
    Translate known application failures into stable HTTP semantics.

    A technical pipeline failure must never be represented as:

        recommendation.status = MANUAL_REVIEW

    unless the deterministic medical application layer explicitly made that
    decision.

    Technical failure and clinical/manual-review outcome are different states.
    """

    if isinstance(
        error,
        ParsingQualityGateError,
    ):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "PARSING_QUALITY_INSUFFICIENT",
                "message": str(error),
            },
        )

    if isinstance(
        error,
        ExtractionContractError,
    ):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "EXTRACTION_CONTRACT_ERROR",
                "message": str(error),
            },
        )

    if isinstance(
        error,
        ProvenanceContractError,
    ):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "PROVENANCE_CONTRACT_ERROR",
                "message": str(error),
            },
        )

    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "code": "CASE_REVIEW_FAILED",
            "message": "Case review failed.",
        },
    )


# =============================================================================
# Review Endpoint
# =============================================================================


@router.post(
    "/{case_id}/review",
    response_model=CaseReviewResponse,
    status_code=status.HTTP_200_OK,
    summary="Review a Prior Authorization case",
    description=(
        "Run the configured deterministic medical-review pipeline and "
        "return the assignment-compatible recommendation response."
    ),
)
async def review_case(
    case_id: str,
    request: CaseReviewRequest,
    review_service: ReviewCaseDependency,
) -> CaseReviewResponse:
    """
    Review one Prior Authorization case.

    The endpoint is deliberately small:

        validate HTTP input
            ↓
        construct ReviewCaseRequest
            ↓
        ReviewCase.execute(...)
            ↓
        map internal result
            ↓
        public response

    Decision authority remains entirely below this HTTP layer.
    """

    application_request = _to_application_request(
        case_id=case_id,
        request=request,
    )

    try:
        result = await review_service.execute(
            application_request
        )

    except (
        ParsingQualityGateError,
        ExtractionContractError,
        ProvenanceContractError,
    ) as error:
        raise _application_error_to_http(
            error
        ) from error

    return CaseReviewResponseMapper.map(
        result
    )