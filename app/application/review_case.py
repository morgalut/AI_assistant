"""
Application orchestrator for one Prior Authorization medical review.

ReviewCase coordinates existing components. It does not reimplement them.

Pipeline:

    ReviewCaseRequest
            ↓
        Parse documents
            ↓
      Parsing quality
            ↓
    Structured extraction
            ↓
    Consistency checking
            ↓
 ClinicalFacts assembly
            ↓
    Evidence construction
            ↓
 Deterministic evaluation
            ↓
      Reason generation
            ↓
    ReviewCaseResult

Critical invariants
-------------------

- Technical failures are not converted into MANUAL_REVIEW.
- Consistency is evaluated before canonical identity is collapsed.
- Complete ExtractedDocument objects are preserved so provenance is not lost.
- The deterministic evaluation exists before reason generation.
- The reason layer has no decision authority.
- Raw clinical payloads are not placed in logs or trace attributes.
"""

from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, TypeVar, cast, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.application.build_evidence import FactSource, build_evidence
from app.application.build_reason import ReasonBuilder
from app.application.evaluate_case import CaseEvaluationResult, CaseEvaluator
from app.consistency.checker import ConsistencyChecker, DocumentIdentity
from app.domain.case import ConsistencyResult
from app.domain.documents import DocumentType
from app.domain.evidence import EvidenceCollection
from app.domain.facts import ClinicalFacts
from app.extraction.assembler import ClinicalFactsAssembler, ClinicalFactsAssemblyInput
from app.extraction.base import (
    DocumentExtractor,
    ExtractedDocument,
    ExtractionRequest,
    ExtractionStatus,
)
from app.extraction.registry import get_extraction_definition
from app.extraction.schemas.clinical_notes import ClinicalNotesExtraction
from app.extraction.schemas.ct import CTExtraction
from app.extraction.schemas.labs import LaboratoryExtraction
from app.extraction.schemas.pft import PulmonaryFunctionExtraction
from app.extraction.schemas.prior_auth import PriorAuthExtraction
from app.infrastructure.observability.logging import (
    PipelineStage,
    get_logger,
    log_context,
    log_event,
    log_exception,
)
from app.infrastructure.observability.tracing import Tracer, generate_trace_id, traced_stage
from app.parsing.base import DocumentParseRequest, DocumentParser, ParsedDocument
from app.parsing.quality import ParsingQuality, ParsingQualityEvaluator
from app.reasoning.base import ReasonResult


logger = get_logger("review_case")
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class ReviewModel(BaseModel):
    """Strict immutable base model for application DTOs."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


class ReviewDocument(ReviewModel):
    """One already-classified source document."""

    document_id: str = Field(min_length=1)
    document_type: DocumentType
    path: Path


class ReviewCaseRequest(ReviewModel):
    """Input for one complete review execution."""

    case_id: str = Field(min_length=1)
    documents: tuple[ReviewDocument, ...] = Field(min_length=1)
    run_id: str | None = Field(default=None, min_length=1)
    trace_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_packet(self) -> "ReviewCaseRequest":
        """
        Validate current-MVP packet invariants.

        The MVP supports one source document per supported DocumentType.
        This prevents silent replacement inside the typed extracted packet.
        """

        seen_ids: set[str] = set()
        seen_types: set[DocumentType] = set()

        for document in self.documents:
            if document.document_type == DocumentType.UNKNOWN:
                raise ValueError(
                    "UNKNOWN document type cannot enter structured review."
                )

            if document.document_id in seen_ids:
                raise ValueError(
                    f"Duplicate document_id: {document.document_id!r}."
                )

            if document.document_type in seen_types:
                raise ValueError(
                    "Duplicate document type in current MVP packet: "
                    f"{document.document_type.value!r}."
                )

            seen_ids.add(document.document_id)
            seen_types.add(document.document_type)

        return self


class ReviewCaseResult(ReviewModel):
    """
    Complete application result.

    evaluation is authoritative deterministic state.
    reason is presentation generated after evaluation.
    """

    case_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)

    facts: ClinicalFacts
    consistency: ConsistencyResult
    evidence: EvidenceCollection
    evaluation: CaseEvaluationResult
    reason: ReasonResult


@dataclass(frozen=True, slots=True)
class ExtractedPacket:
    """
    Preserve complete ExtractedDocument objects.

    `.data` feeds assembly.
    `.provenance` feeds evidence.
    document identity feeds consistency.
    """

    prior_auth: ExtractedDocument[PriorAuthExtraction] | None = None
    clinical_notes: ExtractedDocument[ClinicalNotesExtraction] | None = None
    ct: ExtractedDocument[CTExtraction] | None = None
    laboratory: ExtractedDocument[LaboratoryExtraction] | None = None
    pulmonary_function: ExtractedDocument[PulmonaryFunctionExtraction] | None = None

    def documents(self) -> tuple[ExtractedDocument[Any], ...]:
        values = (
            self.prior_auth,
            self.clinical_notes,
            self.ct,
            self.laboratory,
            self.pulmonary_function,
        )

        return tuple(
            value
            for value in values
            if value is not None
        )


class ReviewCaseError(RuntimeError):
    """Base application orchestration failure."""


class ParsingQualityGateError(ReviewCaseError):
    """Parsed content is technically insufficient for normal extraction."""


class ExtractionContractError(ReviewCaseError):
    """The extractor violated the registered extraction contract."""


class ProvenanceContractError(ReviewCaseError):
    """Extraction provenance contradicts its enclosing document."""


@runtime_checkable
class RunRecorder(Protocol):
    """Write-side port for safe operational run metadata.

    ReviewCase depends only on primitive operational values so the application
    layer does not depend on HTTP/API persistence models. Implementations must
    not require PHI or complete clinical payloads.
    """

    async def start_run(
        self,
        *,
        run_id: str,
        case_id: str,
        trace_id: str,
        document_count: int,
    ) -> None: ...

    async def complete_run(
        self,
        *,
        run_id: str,
        decision_status: str,
    ) -> None: ...

    async def fail_run(
        self,
        *,
        run_id: str,
        error_type: str,
    ) -> None: ...

    async def record_event(
        self,
        *,
        run_id: str,
        trace_id: str,
        stage: str,
        status: str,
        duration_ms: float | None = None,
        document_id: str | None = None,
        document_type: str | None = None,
        error_type: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> None: ...


class ReviewCase:
    """Coordinate one complete Prior Authorization review."""

    def __init__(
        self,
        *,
        parser: DocumentParser,
        parsing_quality: ParsingQualityEvaluator,
        extractor: DocumentExtractor,
        consistency_checker: ConsistencyChecker,
        assembler: ClinicalFactsAssembler,
        evaluator: CaseEvaluator,
        reason_builder: ReasonBuilder,
        tracer: Tracer,
        run_recorder: RunRecorder,
    ) -> None:
        self._parser = parser
        self._parsing_quality = parsing_quality
        self._extractor = extractor
        self._consistency_checker = consistency_checker
        self._assembler = assembler
        self._evaluator = evaluator
        self._reason_builder = reason_builder
        self._tracer = tracer
        self._run_recorder = run_recorder

    async def execute(
        self,
        request: ReviewCaseRequest,
    ) -> ReviewCaseResult:
        """Execute the complete workflow and persist safe run metadata.

        Technical failures propagate to the caller and are recorded as FAILED.
        A completed MANUAL_REVIEW remains a technically COMPLETED run.
        """

        run_id = request.run_id or self._new_run_id()
        trace_id = request.trace_id or generate_trace_id()

        await self._run_recorder.start_run(
            run_id=run_id,
            case_id=request.case_id,
            trace_id=trace_id,
            document_count=len(request.documents),
        )

        await self._run_recorder.record_event(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.REVIEW.value,
            status="STARTED",
            attributes={
                "document_count": len(request.documents),
            },
        )

        review_started = time.perf_counter()

        with log_context(
            case_id=request.case_id,
            run_id=run_id,
            trace_id=trace_id,
        ):
            with self._tracer.span(
                "review_case",
                stage=PipelineStage.REVIEW,
                trace_id=trace_id,
                attributes={
                    "document_count": len(request.documents),
                },
            ):
                log_event(
                    logger,
                    "review_started",
                    stage=PipelineStage.REVIEW,
                    attributes={
                        "document_count": len(request.documents),
                    },
                )

                try:
                    result = await self._execute_pipeline(
                        request=request,
                        run_id=run_id,
                        trace_id=trace_id,
                    )
                except Exception as exc:
                    duration_ms = (
                        time.perf_counter() - review_started
                    ) * 1000.0

                    await self._run_recorder.record_event(
                        run_id=run_id,
                        trace_id=trace_id,
                        stage=PipelineStage.REVIEW.value,
                        status="FAILED",
                        duration_ms=duration_ms,
                        error_type=type(exc).__name__,
                    )
                    await self._run_recorder.fail_run(
                        run_id=run_id,
                        error_type=type(exc).__name__,
                    )

                    log_exception(
                        logger,
                        "review_failed",
                        exc,
                        stage=PipelineStage.REVIEW,
                    )
                    raise

                duration_ms = (
                    time.perf_counter() - review_started
                ) * 1000.0

                await self._run_recorder.record_event(
                    run_id=run_id,
                    trace_id=trace_id,
                    stage=PipelineStage.REVIEW.value,
                    status="COMPLETED",
                    duration_ms=duration_ms,
                    attributes={
                        "decision_status": result.evaluation.status.value,
                        "decision_cause": result.evaluation.cause.value,
                    },
                )
                await self._run_recorder.complete_run(
                    run_id=run_id,
                    decision_status=result.evaluation.status.value,
                )

                log_event(
                    logger,
                    "review_completed",
                    stage=PipelineStage.REVIEW,
                    attributes={
                        "decision_status": result.evaluation.status.value,
                        "decision_cause": result.evaluation.cause.value,
                    },
                )

                return result

    async def _execute_pipeline(
        self,
        *,
        request: ReviewCaseRequest,
        run_id: str,
        trace_id: str,
    ) -> ReviewCaseResult:
        """Run the pipeline linearly while recording safe stage metadata."""

        parsed_documents = await self._run_operational_stage(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.PARSING,
            operation=lambda: self._parse_documents(request.documents),
            attributes={"document_count": len(request.documents)},
        )

        await self._run_operational_stage(
            run_id=run_id,
            trace_id=trace_id,
            stage_name="parsing_quality",
            operation=lambda: self._validate_parsing_quality(parsed_documents),
            attributes={"document_count": len(parsed_documents)},
        )

        extracted_packet = await self._run_operational_stage(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.EXTRACTION,
            operation=lambda: self._extract_documents(parsed_documents),
            attributes={"document_count": len(parsed_documents)},
        )

        consistency = await self._run_operational_stage(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.CONSISTENCY,
            operation=lambda: self._check_consistency(extracted_packet),
        )

        facts = await self._run_operational_stage(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.ASSEMBLY,
            operation=lambda: self._assemble_facts(extracted_packet),
        )

        fact_sources = self._build_fact_sources(
            extracted_packet
        )

        evidence = await self._run_operational_stage(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.EVIDENCE,
            operation=lambda: self._build_evidence(
                case_id=request.case_id,
                facts=facts,
                sources=fact_sources,
            ),
        )

        evaluation = await self._run_operational_stage(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.CRITERIA,
            operation=lambda: self._evaluate(
                case_id=request.case_id,
                facts=facts,
                evidence=evidence,
                consistency=consistency,
            ),
        )

        # The evaluator owns the deterministic criteria + decision transition.
        # Record the resulting decision as operational metadata without
        # duplicating or re-evaluating any medical logic here.
        await self._run_recorder.record_event(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.DECISION.value,
            status="COMPLETED",
            attributes={
                "decision_status": evaluation.status.value,
                "decision_cause": evaluation.cause.value,
            },
        )

        reason = await self._run_operational_stage(
            run_id=run_id,
            trace_id=trace_id,
            stage=PipelineStage.REASON,
            operation=lambda: self._build_reason(
                facts=facts,
                evaluation=evaluation,
            ),
        )

        return ReviewCaseResult(
            case_id=request.case_id,
            run_id=run_id,
            trace_id=trace_id,
            facts=facts,
            consistency=consistency,
            evidence=evidence,
            evaluation=evaluation,
            reason=reason,
        )

    async def _run_operational_stage(
        self,
        *,
        run_id: str,
        trace_id: str,
        operation: Callable[[], Any],
        stage: PipelineStage | None = None,
        stage_name: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Any:
        """Execute one stage while persisting STARTED/COMPLETED/FAILED events."""

        resolved_stage = (
            stage.value
            if stage is not None
            else (stage_name or "unknown")
        )

        await self._run_recorder.record_event(
            run_id=run_id,
            trace_id=trace_id,
            stage=resolved_stage,
            status="STARTED",
            attributes=attributes,
        )

        started = time.perf_counter()

        try:
            value = operation()
            if inspect.isawaitable(value):
                value = await cast(Awaitable[Any], value)
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000.0
            await self._run_recorder.record_event(
                run_id=run_id,
                trace_id=trace_id,
                stage=resolved_stage,
                status="FAILED",
                duration_ms=duration_ms,
                error_type=type(exc).__name__,
                attributes=attributes,
            )
            raise

        duration_ms = (time.perf_counter() - started) * 1000.0
        await self._run_recorder.record_event(
            run_id=run_id,
            trace_id=trace_id,
            stage=resolved_stage,
            status="COMPLETED",
            duration_ms=duration_ms,
            attributes=attributes,
        )
        return value

    async def _parse_documents(
        self,
        documents: tuple[ReviewDocument, ...],
    ) -> tuple[ParsedDocument, ...]:
        parsed: list[ParsedDocument] = []

        with traced_stage(
            self._tracer,
            PipelineStage.PARSING,
            attributes={
                "document_count": len(documents),
            },
        ):
            for document in documents:
                with log_context(
                    document_id=document.document_id,
                    document_type=document.document_type.value,
                ):
                    with self._tracer.span(
                        "parse_document",
                        stage=PipelineStage.PARSING,
                        attributes={
                            "document_type": document.document_type.value,
                        },
                    ):
                        result = await self._parser.parse(
                            DocumentParseRequest(
                                document_id=document.document_id,
                                document_type=document.document_type,
                                path=document.path,
                            )
                        )

                        if result.document_id != document.document_id:
                            raise ReviewCaseError(
                                "Parser changed document_id: "
                                f"{result.document_id!r} != "
                                f"{document.document_id!r}."
                            )

                        if result.document_type != document.document_type:
                            raise ReviewCaseError(
                                "Parser changed document_type: "
                                f"{result.document_type.value!r} != "
                                f"{document.document_type.value!r}."
                            )

                        parsed.append(result)

                        log_event(
                            logger,
                            "document_parsed",
                            stage=PipelineStage.PARSING,
                            attributes={
                                "page_count": result.page_count,
                                "character_count": result.total_character_count,
                                "parser": result.parser.parser_name,
                            },
                        )

        return tuple(parsed)

    def _validate_parsing_quality(
        self,
        documents: tuple[ParsedDocument, ...],
    ) -> None:
        """
        ACCEPTABLE -> continue.
        DEGRADED -> continue with warning.
        INSUFFICIENT -> stop until a fallback parser/OCR path exists.
        """

        with self._tracer.span(
            "parsing_quality",
            stage=PipelineStage.PARSING,
            attributes={
                "document_count": len(documents),
            },
        ):
            for document in documents:
                with log_context(
                    document_id=document.document_id,
                    document_type=document.document_type.value,
                ):
                    result = self._parsing_quality.evaluate(
                        document
                    )

                    level = (
                        logging.WARNING
                        if result.quality == ParsingQuality.DEGRADED
                        else logging.INFO
                    )

                    log_event(
                        logger,
                        "parsing_quality_evaluated",
                        level=level,
                        stage=PipelineStage.PARSING,
                        attributes={
                            "quality": result.quality.value,
                            "issue_count": len(result.issues),
                            "requires_fallback": result.requires_fallback,
                        },
                    )

                    if not result.acceptable_for_extraction:
                        raise ParsingQualityGateError(
                            "Parsed document is insufficient for structured "
                            "extraction and no fallback parser/OCR path is "
                            f"configured: {document.document_id!r}."
                        )

    async def _extract_documents(
        self,
        documents: tuple[ParsedDocument, ...],
    ) -> ExtractedPacket:
        results: dict[
            DocumentType,
            ExtractedDocument[Any],
        ] = {}

        with traced_stage(
            self._tracer,
            PipelineStage.EXTRACTION,
            attributes={
                "document_count": len(documents),
            },
        ):
            for document in documents:
                definition = get_extraction_definition(
                    document.document_type
                )

                with log_context(
                    document_id=document.document_id,
                    document_type=document.document_type.value,
                ):
                    with self._tracer.span(
                        "extract_document",
                        stage=PipelineStage.EXTRACTION,
                        attributes={
                            "document_type": document.document_type.value,
                            "schema": definition.response_schema.__name__,
                        },
                    ):
                        extracted = await self._extractor.extract(
                            ExtractionRequest(
                                document=document,
                                response_schema=definition.response_schema,
                            )
                        )

                        self._validate_extracted_document(
                            parsed=document,
                            extracted=extracted,
                            expected_schema=definition.response_schema,
                        )

                        results[document.document_type] = extracted

                        attributes: dict[str, Any] = {
                            "status": extracted.status.value,
                            "extractor": extracted.metadata.extractor_name,
                            "attempt": extracted.metadata.attempt,
                            "provenance_count": len(extracted.provenance),
                        }

                        if extracted.metadata.model is not None:
                            attributes["model"] = extracted.metadata.model

                        log_event(
                            logger,
                            "document_extracted",
                            stage=PipelineStage.EXTRACTION,
                            attributes=attributes,
                        )

        return ExtractedPacket(
            prior_auth=self._get_typed_document(
                results,
                DocumentType.PRIOR_AUTH,
                PriorAuthExtraction,
            ),
            clinical_notes=self._get_typed_document(
                results,
                DocumentType.CLINICAL_NOTES,
                ClinicalNotesExtraction,
            ),
            ct=self._get_typed_document(
                results,
                DocumentType.CT_CHEST,
                CTExtraction,
            ),
            laboratory=self._get_typed_document(
                results,
                DocumentType.LAB_RESULTS,
                LaboratoryExtraction,
            ),
            pulmonary_function=self._get_typed_document(
                results,
                DocumentType.PFT,
                PulmonaryFunctionExtraction,
            ),
        )

    @staticmethod
    def _validate_extracted_document(
        *,
        parsed: ParsedDocument,
        extracted: ExtractedDocument[Any],
        expected_schema: type[BaseModel],
    ) -> None:
        """
        Enforce identity/schema preservation across extraction.

        PARTIAL is allowed. FAILED must not be returned as a successful normal
        artifact; it is treated as an orchestration failure.
        """

        if extracted.status == ExtractionStatus.FAILED:
            raise ExtractionContractError(
                "Extractor returned FAILED as a normal result for "
                f"{parsed.document_id!r}."
            )

        if extracted.document_id != parsed.document_id:
            raise ExtractionContractError(
                "Extractor changed document_id: "
                f"{extracted.document_id!r} != {parsed.document_id!r}."
            )

        if extracted.document_type != parsed.document_type:
            raise ExtractionContractError(
                "Extractor changed document_type: "
                f"{extracted.document_type.value!r} != "
                f"{parsed.document_type.value!r}."
            )

        if not isinstance(extracted.data, expected_schema):
            raise ExtractionContractError(
                "Extractor returned wrong schema for "
                f"{parsed.document_type.value!r}: expected "
                f"{expected_schema.__name__}, received "
                f"{type(extracted.data).__name__}."
            )

    def _check_consistency(
        self,
        packet: ExtractedPacket,
    ) -> ConsistencyResult:
        with traced_stage(
            self._tracer,
            PipelineStage.CONSISTENCY,
        ):
            identities = self._build_document_identities(
                packet
            )

            result = self._consistency_checker.check(
                identities
            )

            log_event(
                logger,
                "consistency_completed",
                stage=PipelineStage.CONSISTENCY,
                attributes={
                    "identity_count": len(identities),
                    "conflict_count": len(result.conflicts),
                },
            )

            return result

    @staticmethod
    def _build_document_identities(
        packet: ExtractedPacket,
    ) -> list[DocumentIdentity]:
        """Project real per-document identity before canonical assembly."""

        identities: list[DocumentIdentity] = []

        for extracted in packet.documents():
            patient = getattr(
                extracted.data,
                "patient",
                None,
            )

            if patient is None:
                continue

            identities.append(
                DocumentIdentity(
                    document_id=extracted.document_id,
                    document_type=extracted.document_type,
                    patient_name=getattr(patient, "name", None),
                    date_of_birth=getattr(patient, "date_of_birth", None),
                    mrn=getattr(patient, "mrn", None),
                    age=getattr(patient, "age", None),
                )
            )

        return identities

    def _assemble_facts(
        self,
        packet: ExtractedPacket,
    ) -> ClinicalFacts:
        with traced_stage(
            self._tracer,
            PipelineStage.ASSEMBLY,
        ):
            facts = self._assembler.assemble(
                ClinicalFactsAssemblyInput(
                    prior_auth=(
                        packet.prior_auth.data
                        if packet.prior_auth
                        else None
                    ),
                    clinical_notes=(
                        packet.clinical_notes.data
                        if packet.clinical_notes
                        else None
                    ),
                    ct=(
                        packet.ct.data
                        if packet.ct
                        else None
                    ),
                    laboratory=(
                        packet.laboratory.data
                        if packet.laboratory
                        else None
                    ),
                    pulmonary_function=(
                        packet.pulmonary_function.data
                        if packet.pulmonary_function
                        else None
                    ),
                )
            )

            log_event(
                logger,
                "clinical_facts_assembled",
                stage=PipelineStage.ASSEMBLY,
            )

            return facts

    def _build_fact_sources(
        self,
        packet: ExtractedPacket,
    ) -> list[FactSource]:
        """
        Convert extraction provenance into canonical evidence provenance.

        Unknown/non-evidence fields are ignored. Provenance that contradicts
        its enclosing extracted document is rejected.
        """

        sources: list[FactSource] = []

        for extracted in packet.documents():
            for reference in extracted.provenance:
                if reference.source.document_id != extracted.document_id:
                    raise ProvenanceContractError(
                        "Provenance document_id does not match enclosing "
                        f"extraction: {reference.source.document_id!r} != "
                        f"{extracted.document_id!r}."
                    )

                if reference.source.document_type != extracted.document_type:
                    raise ProvenanceContractError(
                        "Provenance document_type does not match enclosing "
                        f"extraction: {reference.source.document_type.value!r} "
                        f"!= {extracted.document_type.value!r}."
                    )

                canonical_field = self._canonical_field_path(
                    document_type=extracted.document_type,
                    field_path=reference.field_path,
                )

                if canonical_field is None:
                    log_event(
                        logger,
                        "provenance_field_not_used",
                        level=logging.DEBUG,
                        stage=PipelineStage.EVIDENCE,
                        attributes={
                            "document_type": extracted.document_type.value,
                            "field_path": reference.field_path,
                        },
                    )
                    continue

                sources.append(
                    FactSource(
                        field=canonical_field,
                        document_id=reference.source.document_id,
                        document_type=reference.source.document_type,
                        page_number=reference.source.page_number,
                        excerpt=reference.excerpt,
                    )
                )

        return sources

    def _build_evidence(
        self,
        *,
        case_id: str,
        facts: ClinicalFacts,
        sources: list[FactSource],
    ) -> EvidenceCollection:
        with traced_stage(
            self._tracer,
            PipelineStage.EVIDENCE,
            attributes={
                "source_count": len(sources),
            },
        ):
            evidence = build_evidence(
                case_id=case_id,
                facts=facts,
                sources=sources,
            )

            log_event(
                logger,
                "evidence_built",
                stage=PipelineStage.EVIDENCE,
                attributes={
                    "evidence_count": len(evidence.facts),
                },
            )

            return evidence

    def _evaluate(
        self,
        *,
        case_id: str,
        facts: ClinicalFacts,
        evidence: EvidenceCollection,
        consistency: ConsistencyResult,
    ) -> CaseEvaluationResult:
        """CaseEvaluator remains the only decision authority used here."""

        with traced_stage(
            self._tracer,
            PipelineStage.CRITERIA,
            name="evaluate_case",
        ):
            evaluation = self._evaluator.evaluate(
                case_id=case_id,
                facts=facts,
                evidence=evidence,
                consistency=consistency,
            )

            log_event(
                logger,
                "case_evaluated",
                stage=PipelineStage.CRITERIA,
                attributes={
                    "decision_status": evaluation.status.value,
                    "decision_cause": evaluation.cause.value,
                    "rule_version": evaluation.rule_version,
                },
            )

            return evaluation

    async def _build_reason(
        self,
        *,
        facts: ClinicalFacts,
        evaluation: CaseEvaluationResult,
    ) -> ReasonResult:
        """Generate explanation only after deterministic evaluation exists."""

        with traced_stage(
            self._tracer,
            PipelineStage.REASON,
        ):
            result = await self._reason_builder.build(
                facts=facts,
                evaluation=evaluation,
            )

            log_event(
                logger,
                "reason_built",
                stage=PipelineStage.REASON,
                attributes={
                    "generator": result.generator,
                    "decision_status": result.status.value,
                },
            )

            return result

    @staticmethod
    def _canonical_field_path(
        *,
        document_type: DocumentType,
        field_path: str,
    ) -> str | None:
        """Translate document-schema paths into canonical ClinicalFacts paths."""

        mappings: dict[DocumentType, dict[str, str]] = {
            DocumentType.PRIOR_AUTH: {
                "patient.name": "patient.name",
                "patient.date_of_birth": "patient.date_of_birth",
                "patient.mrn": "patient.mrn",
                "procedure.procedure_name": "request.procedure_name",
                "procedure.cpt_codes": "request.cpt_codes",
                "procedure.diagnosis_codes": "request.diagnosis_codes",
                "procedure.requested_date": "request.requested_date",
            },
            DocumentType.CLINICAL_NOTES: {
                "patient.name": "patient.name",
                "patient.date_of_birth": "patient.date_of_birth",
                "patient.mrn": "patient.mrn",
                "pet.suv_max": "pet.suv_max",
                "pet.fdg_avid": "pet.fdg_avid",
                "recommendation.tissue_sampling_recommended": (
                    "recommendation.tissue_sampling_recommended"
                ),
                "recommendation.biopsy_recommended": (
                    "recommendation.biopsy_recommended"
                ),
                "recommendation.robotic_bronchoscopy_rationale": (
                    "recommendation.robotic_bronchoscopy_rationale"
                ),
                "recommendation.lower_pneumothorax_risk_documented": (
                    "recommendation.lower_pneumothorax_risk_documented"
                ),
                "history.copd_documented": "history.copd_documented",
                "history.smoking_history_documented": (
                    "history.smoking_history_documented"
                ),
                "history.prior_malignancy_documented": (
                    "history.prior_malignancy_documented"
                ),
            },
            DocumentType.CT_CHEST: {
                "patient.name": "patient.name",
                "patient.date_of_birth": "patient.date_of_birth",
                "patient.mrn": "patient.mrn",
                "nodule.location": "nodule.location",
                "nodule.size_long_axis_mm": "nodule.size_long_axis_mm",
                "nodule.size_short_axis_mm": "nodule.size_short_axis_mm",
                "nodule.morphology": "nodule.morphology",
                "nodule.lung_rads": "nodule.lung_rads",
                "nodule.interval_growth": "nodule.interval_growth",
                "report.impression": "nodule.finding",
            },
            DocumentType.LAB_RESULTS: {
                "patient.name": "patient.name",
                "patient.date_of_birth": "patient.date_of_birth",
                "patient.mrn": "patient.mrn",
                "coagulation.pt_seconds": "coagulation.pt_seconds",
                "coagulation.inr": "coagulation.inr",
                "coagulation.ptt_seconds": "coagulation.ptt_seconds",
            },
            DocumentType.PFT: {
                "patient.name": "patient.name",
                "patient.date_of_birth": "patient.date_of_birth",
                "patient.mrn": "patient.mrn",
                "measurements.fev1_percent_predicted": (
                    "pulmonary_function.fev1_percent_predicted"
                ),
                "measurements.dlco_percent_predicted": (
                    "pulmonary_function.dlco_percent_predicted"
                ),
                "interpretation.procedure_tolerated": (
                    "pulmonary_function.procedure_tolerated"
                ),
                "pulmonary_function.fev1_percent_predicted": (
                    "pulmonary_function.fev1_percent_predicted"
                ),
                "pulmonary_function.dlco_percent_predicted": (
                    "pulmonary_function.dlco_percent_predicted"
                ),
                "pulmonary_function.procedure_tolerated": (
                    "pulmonary_function.procedure_tolerated"
                ),
            },
        }

        document_mapping = mappings.get(
            document_type
        )

        if document_mapping is None:
            return None

        return document_mapping.get(
            field_path
        )

    @staticmethod
    def _get_typed_document(
        results: Mapping[
            DocumentType,
            ExtractedDocument[Any],
        ],
        document_type: DocumentType,
        expected_type: type[SchemaT],
    ) -> ExtractedDocument[SchemaT] | None:
        extracted = results.get(
            document_type
        )

        if extracted is None:
            return None

        if not isinstance(extracted.data, expected_type):
            raise ExtractionContractError(
                "Unexpected extraction schema for "
                f"{document_type.value!r}: expected "
                f"{expected_type.__name__}, received "
                f"{type(extracted.data).__name__}."
            )

        return cast(
            ExtractedDocument[SchemaT],
            extracted,
        )

    @staticmethod
    def _new_run_id() -> str:
        """Generate an opaque execution identifier containing no PHI."""

        return f"run-{uuid4().hex}"