"""
Unit tests for provider-independent tracing.

These tests protect the tracing boundary:

    Review execution
          │
          ▼
       Tracer
          │
          ▼
      TraceSpan
          │
          ├── trace_id
          ├── span_id
          ├── parent_span_id
          ├── stage
          ├── status
          ├── duration
          └── normalized error


Architectural guarantees
------------------------

Tracing must:

- remain independent from OpenTelemetry or another vendor;
- support parent/child spans;
- preserve one trace across nested operations;
- integrate with structured logging correlation;
- isolate concurrent asynchronous executions;
- finish successful spans as OK;
- finish failed spans as ERROR;
- preserve normalized failure metadata;
- re-raise original application exceptions;
- restore previous span context;
- avoid requiring application code to branch when tracing is disabled.


These tests deliberately do NOT verify:

- OpenTelemetry export;
- Jaeger;
- LangSmith;
- Langfuse;
- Datadog;
- network transmission;
- FastAPI middleware;
- persistence;
- medical rules;
- PDF parsing;
- LLM execution.


PHI boundary
------------

Tracing infrastructure must not automatically introduce fields for:

- patient name;
- MRN;
- date of birth;
- PDF text;
- prompt text;
- LLM output;
- ClinicalFacts;
- evidence text.

Callers remain responsible for passing only safe operational span attributes.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from app.infrastructure.observability.logging import (
    PipelineStage,
    get_log_context,
    log_context,
)
from app.infrastructure.observability.tracing import (
    InMemoryTracer,
    NoOpTracer,
    SpanError,
    SpanStatus,
    TraceSpan,
    Tracer,
    generate_span_id,
    generate_trace_id,
    get_current_span,
    get_tracer,
    reset_current_span,
    set_current_span,
    set_tracer,
    traced_stage,
)


# =============================================================================
# Identifier Generation
# =============================================================================


def test_generate_trace_id_returns_non_empty_string() -> None:
    trace_id = generate_trace_id()

    assert isinstance(
        trace_id,
        str,
    )

    assert trace_id


def test_generate_trace_id_uses_uuid_hex_shape() -> None:
    trace_id = generate_trace_id()

    assert re.fullmatch(
        r"[0-9a-f]{32}",
        trace_id,
    )


def test_generate_trace_ids_are_distinct() -> None:
    first = generate_trace_id()
    second = generate_trace_id()

    assert first != second


def test_generate_span_id_returns_non_empty_string() -> None:
    span_id = generate_span_id()

    assert isinstance(
        span_id,
        str,
    )

    assert span_id


def test_generate_span_id_uses_uuid_hex_shape() -> None:
    span_id = generate_span_id()

    assert re.fullmatch(
        r"[0-9a-f]{32}",
        span_id,
    )


def test_generate_span_ids_are_distinct() -> None:
    first = generate_span_id()
    second = generate_span_id()

    assert first != second


# =============================================================================
# SpanStatus
# =============================================================================


def test_span_status_values_are_stable() -> None:
    assert SpanStatus.ACTIVE.value == "ACTIVE"
    assert SpanStatus.OK.value == "OK"
    assert SpanStatus.ERROR.value == "ERROR"


# =============================================================================
# TraceSpan Construction
# =============================================================================


def test_new_span_is_active() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="review",
    )

    assert span.status == SpanStatus.ACTIVE
    assert span.finished is False
    assert span.ended_at_ns is None
    assert span.duration_ms is None
    assert span.error is None


def test_span_preserves_operational_metadata() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        parent_span_id="parent-001",
        name="extract_document",
        stage=PipelineStage.EXTRACTION,
        case_id="case-001",
        run_id="run-001",
        document_id="document-001",
        document_type="CT_CHEST",
        attributes={
            "extractor": "structured-llm",
            "attempt": 1,
        },
    )

    assert span.trace_id == "trace-001"
    assert span.span_id == "span-001"
    assert span.parent_span_id == "parent-001"
    assert span.name == "extract_document"
    assert span.stage == PipelineStage.EXTRACTION
    assert span.case_id == "case-001"
    assert span.run_id == "run-001"
    assert span.document_id == "document-001"
    assert span.document_type == "CT_CHEST"

    assert span.attributes == {
        "extractor": "structured-llm",
        "attempt": 1,
    }


# =============================================================================
# TraceSpan Finish
# =============================================================================


def test_successful_span_can_be_finished() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="assembly",
    )

    span.finish(
        status=SpanStatus.OK,
    )

    assert span.finished is True
    assert span.status == SpanStatus.OK
    assert span.error is None

    assert span.ended_at_ns is not None
    assert span.duration_ms is not None
    assert span.duration_ms >= 0


def test_failed_span_requires_error_metadata() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="extraction",
    )

    with pytest.raises(
        ValueError,
        match="requires error metadata",
    ):
        span.finish(
            status=SpanStatus.ERROR,
        )


def test_successful_span_rejects_error_metadata() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="decision",
    )

    with pytest.raises(
        ValueError,
        match="cannot contain error metadata",
    ):
        span.finish(
            status=SpanStatus.OK,
            error=SpanError(
                error_type="RuntimeError",
                error_message="synthetic",
            ),
        )


def test_finished_span_cannot_remain_active() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="review",
    )

    with pytest.raises(
        ValueError,
        match="cannot have ACTIVE status",
    ):
        span.finish(
            status=SpanStatus.ACTIVE,
        )


def test_span_cannot_be_finished_twice() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="review",
    )

    span.finish(
        status=SpanStatus.OK,
    )

    with pytest.raises(
        RuntimeError,
        match="already finished",
    ):
        span.finish(
            status=SpanStatus.OK,
        )


# =============================================================================
# TraceSpan Serialization
# =============================================================================


def test_active_span_serializes_without_duration() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="review",
        stage=PipelineStage.REVIEW,
    )

    payload = span.as_dict()

    assert payload["trace_id"] == "trace-001"
    assert payload["span_id"] == "span-001"
    assert payload["name"] == "review"
    assert payload["stage"] == "review"
    assert payload["status"] == "ACTIVE"

    assert "duration_ms" not in payload
    assert "error_type" not in payload
    assert "error_message" not in payload


def test_successful_span_serializes_duration() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="parsing",
        stage=PipelineStage.PARSING,
    )

    span.finish(
        status=SpanStatus.OK,
    )

    payload = span.as_dict()

    assert payload["status"] == "OK"
    assert payload["duration_ms"] >= 0


def test_failed_span_serializes_error() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="extraction",
    )

    span.finish(
        status=SpanStatus.ERROR,
        error=SpanError(
            error_type="ValueError",
            error_message="synthetic failure",
        ),
    )

    payload = span.as_dict()

    assert payload["status"] == "ERROR"
    assert payload["error_type"] == "ValueError"
    assert payload["error_message"] == "synthetic failure"


def test_span_serialization_omits_none_values() -> None:
    span = TraceSpan(
        trace_id="trace-001",
        span_id="span-001",
        name="review",
    )

    payload = span.as_dict()

    assert "parent_span_id" not in payload
    assert "case_id" not in payload
    assert "run_id" not in payload
    assert "document_id" not in payload
    assert "document_type" not in payload
    assert "duration_ms" not in payload


# =============================================================================
# Current Span Context
# =============================================================================


def test_default_current_span_is_none() -> None:
    assert get_current_span() is None


def test_set_current_span_sets_span() -> None:
    span = TraceSpan(
        trace_id="trace-context",
        span_id="span-context",
        name="context-test",
    )

    token = set_current_span(
        span
    )

    try:
        assert get_current_span() is span

    finally:
        reset_current_span(
            token
        )


def test_reset_current_span_restores_previous_span() -> None:
    outer = TraceSpan(
        trace_id="trace-outer",
        span_id="span-outer",
        name="outer",
    )

    inner = TraceSpan(
        trace_id="trace-inner",
        span_id="span-inner",
        name="inner",
    )

    outer_token = set_current_span(
        outer
    )

    try:
        inner_token = set_current_span(
            inner
        )

        assert get_current_span() is inner

        reset_current_span(
            inner_token
        )

        assert get_current_span() is outer

    finally:
        reset_current_span(
            outer_token
        )


# =============================================================================
# Protocol Compliance
# =============================================================================


def test_in_memory_tracer_implements_tracer_protocol() -> None:
    tracer = InMemoryTracer()

    assert isinstance(
        tracer,
        Tracer,
    )


def test_noop_tracer_implements_tracer_protocol() -> None:
    tracer = NoOpTracer()

    assert isinstance(
        tracer,
        Tracer,
    )


# =============================================================================
# InMemoryTracer Success
# =============================================================================


def test_in_memory_span_completes_successfully() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review",
        stage=PipelineStage.REVIEW,
    ) as span:
        assert span.status == SpanStatus.ACTIVE
        assert span.finished is False

    assert span.status == SpanStatus.OK
    assert span.finished is True
    assert span.duration_ms is not None


def test_in_memory_tracer_retains_completed_span() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "assembly",
        stage=PipelineStage.ASSEMBLY,
    ) as span:
        pass

    assert tracer.completed_spans == (
        span,
    )


def test_completed_spans_returns_tuple() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review"
    ):
        pass

    assert isinstance(
        tracer.completed_spans,
        tuple,
    )


def test_clear_removes_completed_spans() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review"
    ):
        pass

    assert len(
        tracer.completed_spans
    ) == 1

    tracer.clear()

    assert tracer.completed_spans == ()


# =============================================================================
# Span Validation
# =============================================================================


@pytest.mark.parametrize(
    "name",
    [
        "",
        " ",
        "   ",
        "\n",
        "\t",
    ],
)
def test_in_memory_tracer_rejects_empty_span_name(
    name: str,
) -> None:
    tracer = InMemoryTracer()

    with pytest.raises(
        ValueError,
        match="Span name must not be empty",
    ):
        with tracer.span(
            name
        ):
            pass


@pytest.mark.parametrize(
    "name",
    [
        "",
        " ",
        "\n",
    ],
)
def test_noop_tracer_rejects_empty_span_name(
    name: str,
) -> None:
    tracer = NoOpTracer()

    with pytest.raises(
        ValueError,
        match="Span name must not be empty",
    ):
        with tracer.span(
            name
        ):
            pass


# =============================================================================
# Trace-ID Resolution
# =============================================================================


def test_explicit_trace_id_is_preserved() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review",
        trace_id="explicit-trace-id",
    ) as span:
        assert (
            span.trace_id
            == "explicit-trace-id"
        )


def test_new_root_span_generates_trace_id() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review"
    ) as span:
        assert span.trace_id
        assert span.span_id


def test_logging_trace_id_is_used_for_root_span() -> None:
    tracer = InMemoryTracer()

    with log_context(
        case_id="case-001",
        run_id="run-001",
        trace_id="trace-from-logging",
    ):
        with tracer.span(
            "review"
        ) as span:
            assert (
                span.trace_id
                == "trace-from-logging"
            )


def test_explicit_trace_id_overrides_logging_trace_id() -> None:
    tracer = InMemoryTracer()

    with log_context(
        trace_id="logging-trace",
    ):
        with tracer.span(
            "review",
            trace_id="explicit-trace",
        ) as span:
            assert span.trace_id == "explicit-trace"


# =============================================================================
# Parent / Child Relationships
# =============================================================================


def test_child_span_inherits_parent_trace_id() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review",
        trace_id="trace-parent",
    ) as parent:
        with tracer.span(
            "extraction",
            stage=PipelineStage.EXTRACTION,
        ) as child:
            assert (
                child.trace_id
                == parent.trace_id
            )


def test_child_span_records_parent_span_id() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review"
    ) as parent:
        with tracer.span(
            "assembly"
        ) as child:
            assert (
                child.parent_span_id
                == parent.span_id
            )


def test_root_span_has_no_parent_span_id() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review"
    ) as root:
        assert root.parent_span_id is None


def test_three_level_span_hierarchy_is_correct() -> None:
    tracer = InMemoryTracer()

    with tracer.span(
        "review"
    ) as root:
        with tracer.span(
            "extraction"
        ) as extraction:
            with tracer.span(
                "ct-document"
            ) as document:
                assert (
                    extraction.parent_span_id
                    == root.span_id
                )

                assert (
                    document.parent_span_id
                    == extraction.span_id
                )

                assert (
                    root.trace_id
                    == extraction.trace_id
                    == document.trace_id
                )


# =============================================================================
# Logging / Tracing Correlation
# =============================================================================


def test_span_copies_case_and_run_context_from_logging() -> None:
    tracer = InMemoryTracer()

    with log_context(
        case_id="case-correlation",
        run_id="run-correlation",
        trace_id="trace-correlation",
    ):
        with tracer.span(
            "review"
        ) as span:
            assert span.case_id == "case-correlation"
            assert span.run_id == "run-correlation"


def test_span_copies_document_context_from_logging() -> None:
    tracer = InMemoryTracer()

    with log_context(
        case_id="case-001",
        run_id="run-001",
        document_id="03_CT_Chest_Report",
        document_type="CT_CHEST",
    ):
        with tracer.span(
            "extract_ct",
            stage=PipelineStage.EXTRACTION,
        ) as span:
            assert (
                span.document_id
                == "03_CT_Chest_Report"
            )

            assert (
                span.document_type
                == "CT_CHEST"
            )


def test_active_span_sets_logging_trace_id() -> None:
    tracer = InMemoryTracer()

    assert get_log_context().trace_id is None

    with tracer.span(
        "review",
        trace_id="trace-shared",
    ):
        assert (
            get_log_context().trace_id
            == "trace-shared"
        )

    assert get_log_context().trace_id is None


def test_span_restores_previous_logging_trace_id() -> None:
    tracer = InMemoryTracer()

    with log_context(
        trace_id="outer-trace",
    ):
        assert (
            get_log_context().trace_id
            == "outer-trace"
        )

        with tracer.span(
            "review",
            trace_id="inner-trace",
        ):
            assert (
                get_log_context().trace_id
                == "inner-trace"
            )

        assert (
            get_log_context().trace_id
            == "outer-trace"
        )


# =============================================================================
# Error Handling
# =============================================================================


def test_failed_span_is_marked_error() -> None:
    tracer = InMemoryTracer()

    with pytest.raises(
        ValueError,
        match="synthetic extraction failure",
    ):
        with tracer.span(
            "extraction",
            stage=PipelineStage.EXTRACTION,
        ) as span:
            raise ValueError(
                "synthetic extraction failure"
            )

    assert span.status == SpanStatus.ERROR
    assert span.finished is True

    assert span.error is not None
    assert span.error.error_type == "ValueError"

    assert (
        span.error.error_message
        == "synthetic extraction failure"
    )


def test_failed_span_is_retained_by_in_memory_tracer() -> None:
    tracer = InMemoryTracer()

    with pytest.raises(RuntimeError):
        with tracer.span(
            "parsing"
        ) as span:
            raise RuntimeError(
                "synthetic parsing failure"
            )

    assert tracer.completed_spans == (
        span,
    )


def test_tracer_reraises_original_exception() -> None:
    tracer = InMemoryTracer()

    expected = RuntimeError(
        "must propagate"
    )

    with pytest.raises(
        RuntimeError,
        match="must propagate",
    ) as captured:
        with tracer.span(
            "decision"
        ):
            raise expected

    assert captured.value is expected


def test_current_span_is_restored_after_failure() -> None:
    tracer = InMemoryTracer()

    assert get_current_span() is None

    with pytest.raises(RuntimeError):
        with tracer.span(
            "failing-span"
        ):
            assert get_current_span() is not None

            raise RuntimeError(
                "synthetic"
            )

    assert get_current_span() is None


# =============================================================================
# traced_stage()
# =============================================================================


def test_traced_stage_uses_stage_as_default_name() -> None:
    tracer = InMemoryTracer()

    with traced_stage(
        tracer,
        PipelineStage.EVIDENCE,
    ) as span:
        assert span.name == "evidence"
        assert span.stage == PipelineStage.EVIDENCE


def test_traced_stage_accepts_custom_name() -> None:
    tracer = InMemoryTracer()

    with traced_stage(
        tracer,
        PipelineStage.EXTRACTION,
        name="extract_ct_document",
    ) as span:
        assert span.name == "extract_ct_document"
        assert span.stage == PipelineStage.EXTRACTION


def test_traced_stage_preserves_attributes() -> None:
    tracer = InMemoryTracer()

    with traced_stage(
        tracer,
        PipelineStage.EXTRACTION,
        attributes={
            "document_type": "PFT",
            "extractor": "structured-llm",
        },
    ) as span:
        assert span.attributes == {
            "document_type": "PFT",
            "extractor": "structured-llm",
        }


# =============================================================================
# NoOpTracer
# =============================================================================


def test_noop_tracer_creates_temporary_span() -> None:
    tracer = NoOpTracer()

    with tracer.span(
        "review",
        stage=PipelineStage.REVIEW,
    ) as span:
        assert span.status == SpanStatus.ACTIVE

    assert span.status == SpanStatus.OK
    assert span.finished is True


def test_noop_tracer_preserves_parent_child_relationship() -> None:
    tracer = NoOpTracer()

    with tracer.span(
        "review"
    ) as root:
        with tracer.span(
            "parsing"
        ) as child:
            assert child.trace_id == root.trace_id
            assert child.parent_span_id == root.span_id


def test_noop_tracer_reraises_failure() -> None:
    tracer = NoOpTracer()

    with pytest.raises(
        RuntimeError,
        match="noop failure",
    ):
        with tracer.span(
            "review"
        ) as span:
            raise RuntimeError(
                "noop failure"
            )

    assert span.status == SpanStatus.ERROR
    assert span.error is not None
    assert span.error.error_type == "RuntimeError"


def test_noop_tracer_has_no_completed_span_store() -> None:
    """
    NoOpTracer intentionally has no completed_spans collection.

    It satisfies the Tracer contract without retaining trace data.
    """

    tracer = NoOpTracer()

    with tracer.span(
        "review"
    ):
        pass

    assert not hasattr(
        tracer,
        "completed_spans",
    )


# =============================================================================
# Default Tracer
# =============================================================================


def test_get_tracer_returns_tracer_protocol() -> None:
    tracer = get_tracer()

    assert isinstance(
        tracer,
        Tracer,
    )


def test_set_tracer_replaces_default_tracer() -> None:
    original = get_tracer()

    replacement = NoOpTracer()

    try:
        set_tracer(
            replacement
        )

        assert get_tracer() is replacement

    finally:
        set_tracer(
            original
        )


# =============================================================================
# Context Isolation
# =============================================================================


@pytest.mark.asyncio
async def test_concurrent_traces_do_not_leak_current_span() -> None:
    """
    This is one of the most important tracing tests.

    FastAPI can execute multiple case reviews concurrently.

    ContextVar must keep:

        case A -> trace A -> span A

    isolated from:

        case B -> trace B -> span B
    """

    tracer = InMemoryTracer()

    observations: dict[
        str,
        tuple[str, str],
    ] = {}

    async def run_case(
        case_name: str,
        trace_id: str,
    ) -> None:
        with log_context(
            case_id=case_name,
            trace_id=trace_id,
        ):
            with tracer.span(
                "review",
            ) as span:
                await asyncio.sleep(0)

                current = get_current_span()

                assert current is not None

                observations[case_name] = (
                    current.trace_id,
                    span.trace_id,
                )

                assert (
                    get_log_context().case_id
                    == case_name
                )

                assert (
                    get_log_context().trace_id
                    == trace_id
                )

                await asyncio.sleep(0)

    await asyncio.gather(
        run_case(
            "case-A",
            "trace-A",
        ),
        run_case(
            "case-B",
            "trace-B",
        ),
    )

    assert observations["case-A"] == (
        "trace-A",
        "trace-A",
    )

    assert observations["case-B"] == (
        "trace-B",
        "trace-B",
    )

    assert get_current_span() is None


@pytest.mark.asyncio
async def test_concurrent_nested_spans_preserve_correct_parent() -> None:
    tracer = InMemoryTracer()

    observations: dict[
        str,
        tuple[str, str, str],
    ] = {}

    async def run_case(
        case_name: str,
        trace_id: str,
    ) -> None:
        with log_context(
            case_id=case_name,
            trace_id=trace_id,
        ):
            with tracer.span(
                "review"
            ) as root:
                await asyncio.sleep(0)

                with tracer.span(
                    "extraction"
                ) as child:
                    await asyncio.sleep(0)

                    observations[
                        case_name
                    ] = (
                        root.trace_id,
                        child.trace_id,
                        child.parent_span_id or "",
                    )

                    assert (
                        child.parent_span_id
                        == root.span_id
                    )

    await asyncio.gather(
        run_case(
            "case-A",
            "trace-A",
        ),
        run_case(
            "case-B",
            "trace-B",
        ),
    )

    assert observations["case-A"][0] == "trace-A"
    assert observations["case-A"][1] == "trace-A"

    assert observations["case-B"][0] == "trace-B"
    assert observations["case-B"][1] == "trace-B"


# =============================================================================
# PHI Boundary
# =============================================================================


def test_trace_span_standard_fields_are_operational_only() -> None:
    """
    Protect the standard TraceSpan structure from accumulating direct clinical
    payload fields.
    """

    fields = set(
        TraceSpan.__dataclass_fields__
    )

    forbidden = {
        "patient",
        "patient_name",
        "mrn",
        "date_of_birth",
        "member_id",
        "document_text",
        "pdf_text",
        "prompt",
        "llm_prompt",
        "llm_response",
        "clinical_facts",
        "evidence",
        "reason",
    }

    assert forbidden.isdisjoint(
        fields
    )


def test_normal_span_does_not_invent_clinical_attributes() -> None:
    tracer = InMemoryTracer()

    with log_context(
        case_id="case-safe",
        run_id="run-safe",
        trace_id="trace-safe",
        document_id="document-safe",
        document_type="CT_CHEST",
    ):
        with tracer.span(
            "extract_document",
            stage=PipelineStage.EXTRACTION,
            attributes={
                "extractor": "structured-llm",
                "attempt": 1,
            },
        ) as span:
            pass

    payload = span.as_dict()

    forbidden = {
        "patient_name",
        "mrn",
        "date_of_birth",
        "document_text",
        "prompt",
        "llm_response",
        "clinical_facts",
        "evidence",
    }

    assert forbidden.isdisjoint(
        payload.keys()
    )


# =============================================================================
# Golden Pipeline Trace
# =============================================================================


def test_golden_review_trace_builds_expected_hierarchy() -> None:
    """
    Simulate the structural trace expected from ReviewCase.

    No medical processing is performed here.

    Expected hierarchy:

        review
          ├── parsing
          ├── extraction
          │     └── extract_ct
          ├── consistency
          ├── assembly
          ├── evidence
          ├── criteria
          ├── decision
          └── reason
    """

    tracer = InMemoryTracer()

    with log_context(
        case_id="case-golden",
        run_id="run-golden",
        trace_id="trace-golden",
    ):
        with tracer.span(
            "review",
            stage=PipelineStage.REVIEW,
        ) as review:
            with traced_stage(
                tracer,
                PipelineStage.PARSING,
            ) as parsing:
                pass

            with traced_stage(
                tracer,
                PipelineStage.EXTRACTION,
            ) as extraction:
                with tracer.span(
                    "extract_ct",
                    stage=PipelineStage.EXTRACTION,
                    attributes={
                        "document_type": "CT_CHEST",
                    },
                ) as ct:
                    pass

            with traced_stage(
                tracer,
                PipelineStage.CONSISTENCY,
            ) as consistency:
                pass

            with traced_stage(
                tracer,
                PipelineStage.ASSEMBLY,
            ) as assembly:
                pass

            with traced_stage(
                tracer,
                PipelineStage.EVIDENCE,
            ) as evidence:
                pass

            with traced_stage(
                tracer,
                PipelineStage.CRITERIA,
            ) as criteria:
                pass

            with traced_stage(
                tracer,
                PipelineStage.DECISION,
            ) as decision:
                pass

            with traced_stage(
                tracer,
                PipelineStage.REASON,
            ) as reason:
                pass

    assert review.trace_id == "trace-golden"

    for span in (
        parsing,
        extraction,
        ct,
        consistency,
        assembly,
        evidence,
        criteria,
        decision,
        reason,
    ):
        assert (
            span.trace_id
            == review.trace_id
        )

        assert span.status == SpanStatus.OK

    assert parsing.parent_span_id == review.span_id
    assert extraction.parent_span_id == review.span_id

    assert (
        ct.parent_span_id
        == extraction.span_id
    )

    assert (
        consistency.parent_span_id
        == review.span_id
    )

    assert assembly.parent_span_id == review.span_id
    assert evidence.parent_span_id == review.span_id
    assert criteria.parent_span_id == review.span_id
    assert decision.parent_span_id == review.span_id
    assert reason.parent_span_id == review.span_id

    assert len(
        tracer.completed_spans
    ) == 10
