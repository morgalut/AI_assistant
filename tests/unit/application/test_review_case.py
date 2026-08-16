"""
Unit tests for the ReviewCase application orchestrator.

These tests verify orchestration boundaries and invariants:

    ReviewCaseRequest
        ↓
    parsing
        ↓
    parsing-quality gate
        ↓
    structured extraction
        ↓
    consistency
        ↓
    ClinicalFacts assembly
        ↓
    provenance -> evidence
        ↓
    deterministic evaluation
        ↓
    reason generation

These tests intentionally do NOT test:

- real PDF parsing;
- PyMuPDF behavior;
- real LLM calls;
- prompt quality;
- the internal C1-C4 rule algorithms;
- FastAPI endpoints;
- Docker/runtime configuration.

Those concerns have their own unit/integration/E2E tests.

The central goal here is to prove that ReviewCase coordinates the existing
components in the correct order without acquiring decision authority itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.application.evaluate_case import CaseEvaluationResult
from app.domain.case import ConsistencyResult
from app.domain.evidence import EvidenceCollection
from app.domain.facts import ClinicalFacts
from app.domain.decisions import (
    DecisionCause,
    DecisionStatus,
)
from app.reasoning.base import ReasonResult
from app.application.review_case import (
    ExtractionContractError,
    ParsingQualityGateError,
    ProvenanceContractError,
    ReviewCase,
    ReviewCaseRequest,
    ReviewDocument,
)
from app.domain.documents import DocumentType
from app.extraction.base import (
    ExtractedDocument,
    ExtractedFieldReference,
    ExtractionMetadata,
    ExtractionSource,
    ExtractionStatus,
)
from app.extraction.schemas.labs import (
    CoagulationMeasurements,
    LaboratoryExtraction,
)
from app.extraction.schemas.pft import (
    PulmonaryFunctionExtraction,
    PulmonaryFunctionMeasurements,
)
from app.parsing.quality import (
    ParsingQuality,
    ParsingQualityIssue,
    ParsingQualityIssueCode,
    ParsingQualityResult,
)
from app.parsing.base import (
    ParsedDocument,
    ParsedPage,
    ParserMetadata,
)

# =============================================================================
# Minimal Test Doubles
# =============================================================================

# =============================================================================
# Minimal Test Doubles
# =============================================================================


class FakeParser:
    """
    Parser test double.

    It returns pre-built ParsedDocument objects while recording the order
    in which documents were parsed.

    Important:
        The returned objects are real ParsedDocument instances because
        ReviewCase later passes them through the strict ExtractionRequest
        Pydantic boundary.
    """

    def __init__(
        self,
        documents: dict[str, ParsedDocument],
        calls: list[str],
    ) -> None:
        self.documents = documents
        self.calls = calls

    async def parse(
        self,
        request: Any,
    ) -> ParsedDocument:
        self.calls.append(
            f"parse:{request.document_id}"
        )

        return self.documents[
            request.document_id
        ]


class FakeQualityEvaluator:
    """
    Parsing-quality evaluator test double.

    Returns deterministic quality results while recording execution order.
    """

    def __init__(
        self,
        results: dict[str, ParsingQualityResult],
        calls: list[str],
    ) -> None:
        self.results = results
        self.calls = calls

    def evaluate(
        self,
        document: ParsedDocument,
    ) -> ParsingQualityResult:
        self.calls.append(
            f"quality:{document.document_id}"
        )

        return self.results[
            document.document_id
        ]


class FakeExtractor:
    def __init__(
        self,
        results: dict[str, ExtractedDocument[Any]],
        calls: list[str],
    ) -> None:
        self.results = results
        self.calls = calls

    async def extract(
        self,
        request: Any,
    ) -> ExtractedDocument[Any]:
        document_id = request.document.document_id

        self.calls.append(
            f"extract:{document_id}"
        )

        return self.results[
            document_id
        ]

class FakeConsistencyChecker:
    def __init__(
        self,
        result: Any,
        calls: list[str],
    ) -> None:
        self.result = result
        self.calls = calls
        self.identities: list[Any] | None = None

    def check(
        self,
        identities: list[Any],
    ) -> Any:
        self.calls.append("consistency")
        self.identities = identities
        return self.result


class FakeAssembler:
    def __init__(
        self,
        facts: Any,
        calls: list[str],
    ) -> None:
        self.facts = facts
        self.calls = calls
        self.source: Any | None = None

    def assemble(
        self,
        source: Any,
    ) -> Any:
        self.calls.append("assembly")
        self.source = source
        return self.facts


class FakeEvaluator:
    def __init__(
        self,
        result: Any,
        calls: list[str],
    ) -> None:
        self.result = result
        self.calls = calls
        self.kwargs: dict[str, Any] | None = None

    def evaluate(
        self,
        **kwargs: Any,
    ) -> Any:
        self.calls.append("evaluation")
        self.kwargs = kwargs
        return self.result


class FakeReasonBuilder:
    def __init__(
        self,
        result: Any,
        calls: list[str],
    ) -> None:
        self.result = result
        self.calls = calls
        self.kwargs: dict[str, Any] | None = None

    async def build(
        self,
        **kwargs: Any,
    ) -> Any:
        self.calls.append("reason")
        self.kwargs = kwargs
        return self.result


class _NoopSpan:
    def __enter__(self) -> "_NoopSpan":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc: Any,
        traceback: Any,
    ) -> bool:
        return False




class FakeRunRecorder:
    """No-op operational recorder for ReviewCase unit tests."""

    async def start_run(self, **_kwargs: Any) -> None:
        return None

    async def complete_run(self, **_kwargs: Any) -> None:
        return None

    async def fail_run(self, **_kwargs: Any) -> None:
        return None

    async def record_event(self, **_kwargs: Any) -> None:
        return None

class FakeTracer:
    """
    Tracer double implementing only the span contract required by ReviewCase.
    """

    def span(
        self,
        *_args: Any,
        **_kwargs: Any,
    ) -> _NoopSpan:
        return _NoopSpan()


# =============================================================================
# Generic Object Helpers
# =============================================================================


class Object:
    """
    Tiny attribute container used where constructing the real domain result
    would make an orchestration test unnecessarily dependent on rule details.
    """

    def __init__(
        self,
        **values: Any,
    ) -> None:
        self.__dict__.update(values)


def parsed_document(
    *,
    document_id: str,
    document_type: DocumentType,
) -> ParsedDocument:
    """
    Build a valid ParsedDocument for orchestration tests.

    This fixture intentionally uses the real parsing-domain contract.

    Why:
        ReviewCase eventually constructs an ExtractionRequest, whose
        `document` field is strictly typed as ParsedDocument.

    We therefore should not replace ParsedDocument with an arbitrary
    attribute container in tests that exercise the extraction boundary.

    The text is synthetic and contains no clinical information because these
    tests verify orchestration, not PDF parsing or clinical extraction.
    """

    text = "Synthetic parsed document text. " * 20

    page = ParsedPage(
        page_number=1,
        text=text,
        markdown=None,
        character_count=len(text),
    )

    return ParsedDocument(
        document_id=document_id,
        document_type=document_type,
        filename=f"{document_id}.pdf",
        page_count=1,
        pages=(page,),
        total_character_count=len(text),
        parser=ParserMetadata(
            parser_name="fake-parser",
            parser_version="1",
        ),
        source_path=f"/tmp/{document_id}.pdf",
    )

def acceptable_quality(
    document_id: str,
) -> ParsingQualityResult:
    return ParsingQualityResult(
        document_id=document_id,
        quality=ParsingQuality.ACCEPTABLE,
        total_characters=500,
        page_count=1,
        empty_page_count=0,
        empty_page_ratio=0.0,
        issues=(),
        requires_fallback=False,
    )


def degraded_quality(
    document_id: str,
) -> ParsingQualityResult:
    return ParsingQualityResult(
        document_id=document_id,
        quality=ParsingQuality.DEGRADED,
        total_characters=500,
        page_count=2,
        empty_page_count=1,
        empty_page_ratio=0.5,
        issues=(
            ParsingQualityIssue(
                code=ParsingQualityIssueCode.EMPTY_PAGE,
                page_number=2,
                message="Page 2 contains no extracted text.",
            ),
        ),
        requires_fallback=False,
    )


def insufficient_quality(
    document_id: str,
) -> ParsingQualityResult:
    return ParsingQualityResult(
        document_id=document_id,
        quality=ParsingQuality.INSUFFICIENT,
        total_characters=0,
        page_count=1,
        empty_page_count=1,
        empty_page_ratio=1.0,
        issues=(
            ParsingQualityIssue(
                code=ParsingQualityIssueCode.NO_EXTRACTED_TEXT,
                message="No readable text.",
            ),
        ),
        requires_fallback=True,
    )


def laboratory_document(
    *,
    document_id: str = "labs-001",
    status: ExtractionStatus = ExtractionStatus.SUCCESS,
    source_document_id: str | None = None,
    source_document_type: DocumentType | None = None,
) -> ExtractedDocument[LaboratoryExtraction]:
    return ExtractedDocument[LaboratoryExtraction](
        document_id=document_id,
        document_type=DocumentType.LAB_RESULTS,
        status=status,
        data=LaboratoryExtraction(
            coagulation=CoagulationMeasurements(
                inr=1.0,
            ),
        ),
        provenance=(
            ExtractedFieldReference(
                field_path="coagulation.inr",
                source=ExtractionSource(
                    document_id=(
                        source_document_id
                        if source_document_id is not None
                        else document_id
                    ),
                    document_type=(
                        source_document_type
                        if source_document_type is not None
                        else DocumentType.LAB_RESULTS
                    ),
                    page_number=1,
                ),
            ),
        ),
        metadata=ExtractionMetadata(
            extractor_name="fake-extractor",
            model="fake-model",
            attempt=1,
        ),
    )


def pft_document(
    *,
    document_id: str = "pft-001",
) -> ExtractedDocument[PulmonaryFunctionExtraction]:
    return ExtractedDocument[PulmonaryFunctionExtraction](
        document_id=document_id,
        document_type=DocumentType.PFT,
        status=ExtractionStatus.SUCCESS,
        data=PulmonaryFunctionExtraction(
            measurements=PulmonaryFunctionMeasurements(
                fev1_percent_predicted=62.0,
            ),
        ),
        provenance=(
            ExtractedFieldReference(
                field_path="measurements.fev1_percent_predicted",
                source=ExtractionSource(
                    document_id=document_id,
                    document_type=DocumentType.PFT,
                    page_number=1,
                ),
            ),
        ),
        metadata=ExtractionMetadata(
            extractor_name="fake-extractor",
            model="fake-model",
            attempt=1,
        ),
    )


def request_for(
    *documents: ReviewDocument,
) -> ReviewCaseRequest:
    return ReviewCaseRequest(
        case_id="PA-001",
        run_id="run-test",
        trace_id="trace-test",
        documents=documents,
    )


def review_document(
    *,
    document_id: str,
    document_type: DocumentType,
) -> ReviewDocument:
    return ReviewDocument(
        document_id=document_id,
        document_type=document_type,
        path=Path(
            f"/tmp/{document_id}.pdf"
        ),
    )


def build_review_case(
    *,
    parser: Any,
    quality: Any,
    extractor: Any,
    consistency: Any,
    assembler: Any,
    evaluator: Any,
    reason_builder: Any,
) -> ReviewCase:
    return ReviewCase(
        parser=parser,
        parsing_quality=quality,
        extractor=extractor,
        consistency_checker=consistency,
        assembler=assembler,
        evaluator=evaluator,
        reason_builder=reason_builder,
        tracer=FakeTracer(),
        run_recorder=FakeRunRecorder(),
    )


# =============================================================================
# Request Validation
# =============================================================================


def test_request_rejects_duplicate_document_ids() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate document_id",
    ):
        ReviewCaseRequest(
            case_id="PA-001",
            documents=(
                review_document(
                    document_id="same",
                    document_type=DocumentType.LAB_RESULTS,
                ),
                review_document(
                    document_id="same",
                    document_type=DocumentType.PFT,
                ),
            ),
        )


def test_request_rejects_duplicate_document_types() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate document type",
    ):
        ReviewCaseRequest(
            case_id="PA-001",
            documents=(
                review_document(
                    document_id="labs-001",
                    document_type=DocumentType.LAB_RESULTS,
                ),
                review_document(
                    document_id="labs-002",
                    document_type=DocumentType.LAB_RESULTS,
                ),
            ),
        )


def test_request_rejects_unknown_document_type() -> None:
    with pytest.raises(
        ValueError,
        match="UNKNOWN",
    ):
        ReviewCaseRequest(
            case_id="PA-001",
            documents=(
                review_document(
                    document_id="unknown-001",
                    document_type=DocumentType.UNKNOWN,
                ),
            ),
        )


# =============================================================================
# Parser Boundary
# =============================================================================


@pytest.mark.asyncio
async def test_parser_output_must_preserve_document_id() -> None:
    calls: list[str] = []

    source = review_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    parser = FakeParser(
        {
            "labs-001": parsed_document(
                document_id="different-id",
                document_type=DocumentType.LAB_RESULTS,
            ),
        },
        calls,
    )

    review = build_review_case(
        parser=parser,
        quality=Object(),
        extractor=Object(),
        consistency=Object(),
        assembler=Object(),
        evaluator=Object(),
        reason_builder=Object(),
    )

    with pytest.raises(
        RuntimeError,
        match="Parser changed document_id",
    ):
        await review._parse_documents(
            (source,)
        )


@pytest.mark.asyncio
async def test_parser_output_must_preserve_document_type() -> None:
    calls: list[str] = []

    source = review_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    parser = FakeParser(
        {
            "labs-001": parsed_document(
                document_id="labs-001",
                document_type=DocumentType.PFT,
            ),
        },
        calls,
    )

    review = build_review_case(
        parser=parser,
        quality=Object(),
        extractor=Object(),
        consistency=Object(),
        assembler=Object(),
        evaluator=Object(),
        reason_builder=Object(),
    )

    with pytest.raises(
        RuntimeError,
        match="Parser changed document_type",
    ):
        await review._parse_documents(
            (source,)
        )


# =============================================================================
# Parsing Quality Gate
# =============================================================================


def test_degraded_parsing_is_allowed_to_continue() -> None:
    calls: list[str] = []

    document = parsed_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    quality = FakeQualityEvaluator(
        {
            "labs-001": degraded_quality(
                "labs-001"
            ),
        },
        calls,
    )

    review = build_review_case(
        parser=Object(),
        quality=quality,
        extractor=Object(),
        consistency=Object(),
        assembler=Object(),
        evaluator=Object(),
        reason_builder=Object(),
    )

    review._validate_parsing_quality(
        (document,)
    )

    assert calls == [
        "quality:labs-001",
    ]


def test_insufficient_parsing_stops_before_extraction() -> None:
    calls: list[str] = []

    document = parsed_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    quality = FakeQualityEvaluator(
        {
            "labs-001": insufficient_quality(
                "labs-001"
            ),
        },
        calls,
    )

    review = build_review_case(
        parser=Object(),
        quality=quality,
        extractor=Object(),
        consistency=Object(),
        assembler=Object(),
        evaluator=Object(),
        reason_builder=Object(),
    )

    with pytest.raises(
        ParsingQualityGateError,
        match="insufficient",
    ):
        review._validate_parsing_quality(
            (document,)
        )


# =============================================================================
# Extraction Boundary
# =============================================================================


def test_failed_extraction_result_is_rejected() -> None:
    parsed = parsed_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    extracted = laboratory_document(
        status=ExtractionStatus.FAILED,
    )

    with pytest.raises(
        ExtractionContractError,
        match="FAILED",
    ):
        ReviewCase._validate_extracted_document(
            parsed=parsed,
            extracted=extracted,
            expected_schema=LaboratoryExtraction,
        )


def test_partial_extraction_result_is_allowed() -> None:
    parsed = parsed_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    extracted = laboratory_document(
        status=ExtractionStatus.PARTIAL,
    )

    ReviewCase._validate_extracted_document(
        parsed=parsed,
        extracted=extracted,
        expected_schema=LaboratoryExtraction,
    )


def test_extractor_must_preserve_document_identity() -> None:
    parsed = parsed_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    extracted = laboratory_document(
        document_id="different-id",
    )

    with pytest.raises(
        ExtractionContractError,
        match="document_id",
    ):
        ReviewCase._validate_extracted_document(
            parsed=parsed,
            extracted=extracted,
            expected_schema=LaboratoryExtraction,
        )


# =============================================================================
# Provenance Mapping
# =============================================================================


def test_laboratory_provenance_maps_to_canonical_field() -> None:
    assert (
        ReviewCase._canonical_field_path(
            document_type=DocumentType.LAB_RESULTS,
            field_path="coagulation.inr",
        )
        == "coagulation.inr"
    )


def test_pft_schema_path_maps_to_canonical_pulmonary_function_field() -> None:
    assert (
        ReviewCase._canonical_field_path(
            document_type=DocumentType.PFT,
            field_path="measurements.fev1_percent_predicted",
        )
        == "pulmonary_function.fev1_percent_predicted"
    )


def test_unknown_provenance_field_is_not_inferred() -> None:
    assert (
        ReviewCase._canonical_field_path(
            document_type=DocumentType.LAB_RESULTS,
            field_path="some.unrecognized.field",
        )
        is None
    )


def test_provenance_document_id_mismatch_is_rejected() -> None:
    packet = Object(
        documents=lambda: (
            laboratory_document(
                source_document_id="other-document",
            ),
        )
    )

    review = build_review_case(
        parser=Object(),
        quality=Object(),
        extractor=Object(),
        consistency=Object(),
        assembler=Object(),
        evaluator=Object(),
        reason_builder=Object(),
    )

    with pytest.raises(
        ProvenanceContractError,
        match="document_id",
    ):
        review._build_fact_sources(
            packet
        )


def test_provenance_document_type_mismatch_is_rejected() -> None:
    packet = Object(
        documents=lambda: (
            laboratory_document(
                source_document_type=DocumentType.PFT,
            ),
        )
    )

    review = build_review_case(
        parser=Object(),
        quality=Object(),
        extractor=Object(),
        consistency=Object(),
        assembler=Object(),
        evaluator=Object(),
        reason_builder=Object(),
    )

    with pytest.raises(
        ProvenanceContractError,
        match="document_type",
    ):
        review._build_fact_sources(
            packet
        )


# =============================================================================
# Identity Before Canonical Assembly
# =============================================================================


def test_consistency_uses_real_extracted_document_ids() -> None:
    laboratory = laboratory_document(
        document_id="04_Laboratory_Results",
    )

    packet = Object(
        documents=lambda: (
            laboratory,
        )
    )

    identities = ReviewCase._build_document_identities(
        packet
    )

    assert len(identities) == 1
    assert (
        identities[0].document_id
        == "04_Laboratory_Results"
    )

    assert (
        identities[0].document_type
        == DocumentType.LAB_RESULTS
    )


# =============================================================================
# Evidence Boundary
# =============================================================================


def test_fact_source_from_extraction_provenance_builds_evidence() -> None:
    """
    This test covers the important provenance bridge:

        ExtractedFieldReference
            ↓
        FactSource
            ↓
        EvidenceFact

    without involving the LLM or PDF parser.
    """

    calls: list[str] = []

    laboratory = laboratory_document()

    packet = Object(
        documents=lambda: (
            laboratory,
        )
    )

    facts = Object(
        patient=Object(
            name=None,
            date_of_birth=None,
            mrn=None,
        ),
        request=Object(
            procedure_name=None,
            cpt_codes=(),
        ),
        nodule=Object(
            finding=None,
            lung_rads=None,
            morphology=(),
            size_long_axis_mm=None,
            size_short_axis_mm=None,
        ),
        pet=Object(
            suv_max=None,
            fdg_avid=None,
        ),
        recommendation=Object(
            tissue_sampling_recommended=None,
            biopsy_recommended=None,
            robotic_bronchoscopy_rationale=None,
            lower_pneumothorax_risk_documented=None,
        ),
        history=Object(
            copd_documented=None,
        ),
        pulmonary_function=Object(
            fev1_percent_predicted=None,
            dlco_percent_predicted=None,
            procedure_tolerated=None,
        ),
        coagulation=Object(
            pt_seconds=None,
            inr=1.0,
            ptt_seconds=None,
        ),
    )

    review = build_review_case(
        parser=Object(),
        quality=Object(),
        extractor=Object(),
        consistency=Object(),
        assembler=Object(),
        evaluator=Object(),
        reason_builder=Object(),
    )

    sources = review._build_fact_sources(
        packet
    )

    evidence = review._build_evidence(
        case_id="PA-001",
        facts=facts,
        sources=sources,
    )

    assert len(evidence.facts) == 1

    fact = evidence.facts[0]

    assert fact.field == "coagulation.inr"
    assert fact.value == 1.0
    assert fact.source.document_id == "labs-001"
    assert fact.source.page_number == 1


# =============================================================================
# Pipeline Ordering
# =============================================================================
@pytest.mark.asyncio
async def test_pipeline_runs_evaluation_before_reason_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify the most important ReviewCase orchestration invariant.

    Deterministic evaluation must complete before reason generation.

    The exact deterministic evaluation object must then be supplied to the
    reason builder. The reason layer therefore consumes a decision; it does
    not make one.
    """

    calls: list[str] = []

    source = review_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    parsed = parsed_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    extracted = laboratory_document()

    consistency_result = ConsistencyResult(
        conflicts=[],
    )

    facts = ClinicalFacts()

    evidence = EvidenceCollection(
        case_id="PA-001",
        facts=[],
    )

    evaluation = CaseEvaluationResult.model_construct(
        case_id="PA-001",
        status=DecisionStatus.APPROVE,
        cause=DecisionCause.ALL_CRITERIA_PASSED,
        criteria=None,
        consistency=consistency_result,
        evidence=evidence,
        rule_version="test-rules",
    )

    reason = ReasonResult(
        case_id="PA-001",
        status=DecisionStatus.APPROVE,
        reason=(
            "All deterministic authorization criteria "
            "were satisfied."
        ),
        generator="template",
    )

    parser = FakeParser(
        {
            "labs-001": parsed,
        },
        calls,
    )

    quality = FakeQualityEvaluator(
        {
            "labs-001": acceptable_quality(
                "labs-001"
            ),
        },
        calls,
    )

    extractor = FakeExtractor(
        {
            "labs-001": extracted,
        },
        calls,
    )

    consistency = FakeConsistencyChecker(
        consistency_result,
        calls,
    )

    assembler = FakeAssembler(
        facts,
        calls,
    )

    evaluator = FakeEvaluator(
        evaluation,
        calls,
    )

    reason_builder = FakeReasonBuilder(
        reason,
        calls,
    )

    review = build_review_case(
        parser=parser,
        quality=quality,
        extractor=extractor,
        consistency=consistency,
        assembler=assembler,
        evaluator=evaluator,
        reason_builder=reason_builder,
    )

    # This test validates orchestration rather than provenance mapping.
    monkeypatch.setattr(
        review,
        "_build_fact_sources",
        lambda _packet: [],
    )

    # Return a real application/domain contract rather than an arbitrary
    # test object because ReviewCaseResult validates this boundary.
    monkeypatch.setattr(
        review,
        "_build_evidence",
        lambda **_kwargs: evidence,
    )

    result = await review._execute_pipeline(
        request=request_for(source),
        run_id="run-test",
        trace_id="trace-test",
    )

    assert calls == [
        "parse:labs-001",
        "quality:labs-001",
        "extract:labs-001",
        "consistency",
        "assembly",
        "evaluation",
        "reason",
    ]

    # ------------------------------------------------------------------
    # Ordering invariant
    # ------------------------------------------------------------------

    assert (
        calls.index("evaluation")
        < calls.index("reason")
    )

    # ------------------------------------------------------------------
    # Evaluation boundary
    # ------------------------------------------------------------------

    assert evaluator.kwargs is not None

    assert evaluator.kwargs["case_id"] == "PA-001"
    assert evaluator.kwargs["facts"] is facts
    assert evaluator.kwargs["evidence"] is evidence
    assert (
        evaluator.kwargs["consistency"]
        is consistency_result
    )

    # ------------------------------------------------------------------
    # Reason-generation boundary
    # ------------------------------------------------------------------

    assert reason_builder.kwargs is not None

    assert reason_builder.kwargs["facts"] is facts
    assert (
        reason_builder.kwargs["evaluation"]
        is evaluation
    )

    # ------------------------------------------------------------------
    # Final result
    # ------------------------------------------------------------------

    assert result.case_id == "PA-001"
    assert result.run_id == "run-test"
    assert result.trace_id == "trace-test"

    assert result.facts is facts
    assert result.consistency is consistency_result
    assert result.evidence is evidence
    assert result.evaluation is evaluation
    assert result.reason is reason
# =============================================================================
# Failure Short-Circuiting
# =============================================================================


@pytest.mark.asyncio
async def test_insufficient_parsing_prevents_extraction_and_decision() -> None:
    """
    A technical parsing failure must not be converted into a clinical result.
    """

    calls: list[str] = []

    source = review_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    parsed = parsed_document(
        document_id="labs-001",
        document_type=DocumentType.LAB_RESULTS,
    )

    parser = FakeParser(
        {
            "labs-001": parsed,
        },
        calls,
    )

    quality = FakeQualityEvaluator(
        {
            "labs-001": insufficient_quality(
                "labs-001"
            ),
        },
        calls,
    )

    review = build_review_case(
        parser=parser,
        quality=quality,
        extractor=FakeExtractor({}, calls),
        consistency=Object(),
        assembler=Object(),
        evaluator=Object(),
        reason_builder=Object(),
    )

    with pytest.raises(
        ParsingQualityGateError,
    ):
        await review._execute_pipeline(
            request=request_for(source),
            run_id="run-test",
            trace_id="trace-test",
        )

    assert calls == [
        "parse:labs-001",
        "quality:labs-001",
    ]

    assert not any(
        call.startswith("extract:")
        for call in calls
    )

    assert "evaluation" not in calls
    assert "reason" not in calls