"""
Provider-independent tracing for the medical-review pipeline.

This module provides lightweight execution tracing for the Prior
Authorization review workflow.

Architecture:

    API Request
        │
        ▼
    root review span
        │
        ├── parsing
        │     └── document parsing spans
        │
        ├── extraction
        │     └── document extraction spans
        │
        ├── consistency
        ├── assembly
        ├── evidence
        ├── criteria
        ├── decision
        └── reason
              │
              ▼
         Review Result


Why this module exists
----------------------

Structured logging answers:

    "What events happened?"

Tracing answers:

    "How did one execution move through the pipeline?"

For example:

    trace-123
        │
        └── review
              │
              ├── parsing
              │     ├── prior-auth
              │     ├── clinical-notes
              │     ├── ct
              │     ├── labs
              │     └── pft
              │
              ├── extraction
              ├── consistency
              ├── assembly
              ├── evidence
              ├── criteria
              ├── decision
              └── reason


Provider independence
---------------------

Application code must not depend directly on:

- OpenTelemetry;
- LangSmith;
- Langfuse;
- Datadog;
- Jaeger;
- Zipkin;
- a cloud-specific tracing SDK.

Instead, application code depends on the tracing contracts in this module.

A concrete OpenTelemetry adapter can be introduced later without changing the
review pipeline.


Important safety rule
---------------------

Tracing metadata must NOT contain raw clinical information.

Do not place the following into span attributes:

- patient names;
- MRNs;
- dates of birth;
- insurance/member identifiers;
- PDF/document text;
- prompts;
- raw LLM responses;
- complete extraction objects;
- complete ClinicalFacts;
- evidence excerpts;
- clinical reasoning text.

Safe operational metadata includes:

- case_id;
- run_id;
- trace_id;
- span_id;
- document_id;
- document_type;
- pipeline stage;
- parser name;
- extractor name;
- provider name;
- model name;
- attempt number;
- duration;
- success/failure status;
- exception type.


Responsibilities
----------------

This module:

- defines trace/span identifiers;
- defines span lifecycle state;
- stores the current span using ContextVar;
- supports nested spans;
- measures span duration;
- records normalized failures;
- exposes a provider-independent tracer protocol;
- provides an in-memory/default tracer implementation;
- integrates trace correlation with structured logging context.

This module does NOT:

- export traces over the network;
- configure OpenTelemetry;
- persist traces;
- expose API endpoints;
- make clinical decisions;
- inspect document contents;
- log raw clinical payloads.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Iterator,
    Mapping,
    Protocol,
    runtime_checkable,
)

from app.infrastructure.observability.logging import (
    PipelineStage,
    get_log_context,
    log_context,
)


# =============================================================================
# Trace / Span Status
# =============================================================================


class SpanStatus(str, Enum):
    """
    Normalized lifecycle status for one tracing span.

    ACTIVE:
        The span has started but has not finished.

    OK:
        The traced operation completed successfully.

    ERROR:
        The traced operation raised an exception.
    """

    ACTIVE = "ACTIVE"
    OK = "OK"
    ERROR = "ERROR"


# =============================================================================
# Identifier Generation
# =============================================================================


def generate_trace_id() -> str:
    """
    Generate a provider-independent trace identifier.

    UUID hex representation is intentionally used rather than exposing a
    provider-specific trace-ID implementation.

    Example:

        4f71866f042c41bfb8f05c8a96a9d837
    """

    return uuid.uuid4().hex


def generate_span_id() -> str:
    """
    Generate a provider-independent span identifier.

    The application treats span IDs as opaque correlation identifiers.

    A future OpenTelemetry adapter may map these values into its native
    representation.
    """

    return uuid.uuid4().hex


# =============================================================================
# Span Error
# =============================================================================


@dataclass(frozen=True, slots=True)
class SpanError:
    """
    Normalized exception metadata recorded by a failed span.

    Only the exception class and message are retained.

    Application callers must avoid placing clinical payloads inside exception
    messages.
    """

    error_type: str
    error_message: str


# =============================================================================
# Trace Span
# =============================================================================


@dataclass(slots=True)
class TraceSpan:
    """
    Provider-independent representation of one execution span.

    A span describes one logical operation inside a trace.

    Example:

        TraceSpan(
            trace_id="trace-123",
            span_id="span-456",
            parent_span_id="span-root",
            name="extract_document",
            stage=PipelineStage.EXTRACTION,
            attributes={
                "document_type": "CT_CHEST",
            },
        )

    `attributes` must contain operational metadata only.

    Raw medical content must never be stored here.
    """

    trace_id: str
    span_id: str
    name: str

    parent_span_id: str | None = None

    stage: PipelineStage | None = None

    case_id: str | None = None
    run_id: str | None = None

    document_id: str | None = None
    document_type: str | None = None

    attributes: dict[str, Any] = field(
        default_factory=dict
    )

    status: SpanStatus = SpanStatus.ACTIVE

    started_at_ns: int = field(
        default_factory=time.perf_counter_ns
    )

    ended_at_ns: int | None = None

    error: SpanError | None = None

    @property
    def finished(self) -> bool:
        """
        Return whether the span has reached a terminal state.
        """

        return self.ended_at_ns is not None

    @property
    def duration_ms(self) -> float | None:
        """
        Return elapsed span duration in milliseconds.

        Active spans do not have a final duration.
        """

        if self.ended_at_ns is None:
            return None

        elapsed_ns = (
            self.ended_at_ns
            - self.started_at_ns
        )

        return elapsed_ns / 1_000_000

    def finish(
        self,
        *,
        status: SpanStatus = SpanStatus.OK,
        error: SpanError | None = None,
    ) -> None:
        """
        Finish the span.

        A span may only be finished once.

        Raises:
            RuntimeError:
                If the span has already finished.
        """

        if self.finished:
            raise RuntimeError(
                f"Span {self.span_id!r} has already finished."
            )

        if status == SpanStatus.ACTIVE:
            raise ValueError(
                "A finished span cannot have ACTIVE status."
            )

        if (
            status == SpanStatus.ERROR
            and error is None
        ):
            raise ValueError(
                "ERROR span status requires error metadata."
            )

        if (
            status == SpanStatus.OK
            and error is not None
        ):
            raise ValueError(
                "Successful span cannot contain error metadata."
            )

        self.status = status
        self.error = error
        self.ended_at_ns = time.perf_counter_ns()

    def as_dict(self) -> dict[str, Any]:
        """
        Convert the span into a JSON-compatible representation.

        None values are omitted.

        The returned dictionary contains operational tracing metadata only.
        """

        values: dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "stage": (
                self.stage.value
                if self.stage is not None
                else None
            ),
            "case_id": self.case_id,
            "run_id": self.run_id,
            "document_id": self.document_id,
            "document_type": self.document_type,
            "status": self.status.value,
            "duration_ms": self.duration_ms,
        }

        if self.attributes:
            values["attributes"] = dict(
                self.attributes
            )

        if self.error is not None:
            values["error_type"] = (
                self.error.error_type
            )

            values["error_message"] = (
                self.error.error_message
            )

        return {
            key: value
            for key, value in values.items()
            if value is not None
        }


# =============================================================================
# Current Span Context
# =============================================================================


_current_span: ContextVar[TraceSpan | None] = ContextVar(
    "medical_review_current_trace_span",
    default=None,
)


def get_current_span() -> TraceSpan | None:
    """
    Return the currently active tracing span.

    ContextVar keeps concurrent FastAPI requests isolated.
    """

    return _current_span.get()


def set_current_span(
    span: TraceSpan,
) -> Token[TraceSpan | None]:
    """
    Set the current span for this execution context.

    Normally callers should prefer tracer.span(), which manages this lifecycle
    automatically.
    """

    return _current_span.set(
        span
    )


def reset_current_span(
    token: Token[TraceSpan | None],
) -> None:
    """
    Restore the previous span context.
    """

    _current_span.reset(
        token
    )


# =============================================================================
# Tracer Protocol
# =============================================================================


@runtime_checkable
class Tracer(Protocol):
    """
    Provider-independent tracing contract.

    Application services may depend on this protocol rather than a concrete
    tracing SDK.

    A future implementation might be:

        OpenTelemetryTracer

    while tests may use:

        InMemoryTracer
    """

    @contextmanager
    def span(
        self,
        name: str,
        *,
        stage: PipelineStage | None = None,
        attributes: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> Iterator[TraceSpan]:
        """
        Create and activate one execution span.

        Implementations must:

        1. preserve parent/child relationships;
        2. propagate trace identity;
        3. finish successful spans;
        4. mark failed spans;
        5. re-raise application exceptions.
        """

        ...


# =============================================================================
# In-Memory Tracer
# =============================================================================


class InMemoryTracer:
    """
    Lightweight provider-independent tracer.

    This implementation is suitable for:

    - the MVP;
    - unit tests;
    - local development;
    - run diagnostics.

    Completed spans are retained in memory.

    It deliberately performs no network communication.

    Production deployments can later replace this implementation with an
    OpenTelemetry-backed adapter.
    """

    def __init__(self) -> None:
        self._completed_spans: list[TraceSpan] = []

    @property
    def completed_spans(
        self,
    ) -> tuple[TraceSpan, ...]:
        """
        Return completed spans as an immutable collection view.

        Returning a tuple prevents callers from mutating the tracer's internal
        span collection.
        """

        return tuple(
            self._completed_spans
        )

    def clear(self) -> None:
        """
        Remove completed in-memory spans.

        Primarily useful for tests.

        Active spans are not modified.
        """

        self._completed_spans.clear()

    @contextmanager
    def span(
        self,
        name: str,
        *,
        stage: PipelineStage | None = None,
        attributes: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> Iterator[TraceSpan]:
        """
        Create, activate, and finish one tracing span.

        Trace identity resolution:

        1. explicit trace_id;
        2. current parent span's trace_id;
        3. current structured logging trace_id;
        4. newly generated trace_id.

        This ordering keeps logging and tracing correlated while still
        supporting tracing outside a case review.
        """

        if not name.strip():
            raise ValueError(
                "Span name must not be empty."
            )

        parent = get_current_span()

        logging_context = get_log_context()

        resolved_trace_id = (
            trace_id
            or (
                parent.trace_id
                if parent is not None
                else None
            )
            or logging_context.trace_id
            or generate_trace_id()
        )

        span = TraceSpan(
            trace_id=resolved_trace_id,
            span_id=generate_span_id(),
            parent_span_id=(
                parent.span_id
                if parent is not None
                else None
            ),
            name=name,
            stage=stage,
            case_id=logging_context.case_id,
            run_id=logging_context.run_id,
            document_id=logging_context.document_id,
            document_type=logging_context.document_type,
            attributes=dict(
                attributes or {}
            ),
        )

        span_token = set_current_span(
            span
        )

        try:
            #
            # Keep structured logging correlated with the active trace.
            #
            # log_context() inherits any case/run/document values already
            # established by the surrounding application scope.
            #
            with log_context(
                trace_id=resolved_trace_id,
            ):
                try:
                    yield span

                except Exception as exc:
                    span.finish(
                        status=SpanStatus.ERROR,
                        error=SpanError(
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ),
                    )

                    self._completed_spans.append(
                        span
                    )

                    raise

                else:
                    span.finish(
                        status=SpanStatus.OK,
                    )

                    self._completed_spans.append(
                        span
                    )

        finally:
            reset_current_span(
                span_token
            )


# =============================================================================
# Convenience Stage Span
# =============================================================================


@contextmanager
def traced_stage(
    tracer: Tracer,
    stage: PipelineStage,
    *,
    name: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> Iterator[TraceSpan]:
    """
    Trace one standard pipeline stage.

    Example:

        with traced_stage(
            tracer,
            PipelineStage.EXTRACTION,
            attributes={
                "document_type": "CT_CHEST",
            },
        ):
            ...

    The default span name is:

        stage.value

    An explicit name may be supplied for a more specific child operation.
    """

    span_name = (
        name
        if name is not None
        else stage.value
    )

    with tracer.span(
        span_name,
        stage=stage,
        attributes=attributes,
    ) as span:
        yield span


# =============================================================================
# No-Op Tracer
# =============================================================================


class NoOpTracer:
    """
    Tracer implementation for environments where trace retention/export is
    disabled.

    The implementation still creates a temporary TraceSpan so application
    code receives the same contract.

    Completed spans are not retained or exported.

    This follows the Null Object pattern:

        ReviewCase
            ↓
        Tracer protocol
          ├── InMemoryTracer
          ├── NoOpTracer
          └── OpenTelemetryTracer [future]

    Application code therefore requires no:

        if tracing_enabled:
            ...

    branches.
    """

    @contextmanager
    def span(
        self,
        name: str,
        *,
        stage: PipelineStage | None = None,
        attributes: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> Iterator[TraceSpan]:
        if not name.strip():
            raise ValueError(
                "Span name must not be empty."
            )

        parent = get_current_span()

        logging_context = get_log_context()

        resolved_trace_id = (
            trace_id
            or (
                parent.trace_id
                if parent is not None
                else None
            )
            or logging_context.trace_id
            or generate_trace_id()
        )

        span = TraceSpan(
            trace_id=resolved_trace_id,
            span_id=generate_span_id(),
            parent_span_id=(
                parent.span_id
                if parent is not None
                else None
            ),
            name=name,
            stage=stage,
            case_id=logging_context.case_id,
            run_id=logging_context.run_id,
            document_id=logging_context.document_id,
            document_type=logging_context.document_type,
            attributes=dict(
                attributes or {}
            ),
        )

        token = set_current_span(
            span
        )

        try:
            with log_context(
                trace_id=resolved_trace_id,
            ):
                try:
                    yield span

                except Exception as exc:
                    span.finish(
                        status=SpanStatus.ERROR,
                        error=SpanError(
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ),
                    )

                    raise

                else:
                    span.finish(
                        status=SpanStatus.OK,
                    )

        finally:
            reset_current_span(
                token
            )


# =============================================================================
# Default Tracer
# =============================================================================


_default_tracer: Tracer = InMemoryTracer()


def get_tracer() -> Tracer:
    """
    Return the process-level default tracer.

    The composition root may later replace this with a concrete tracing
    adapter.
    """

    return _default_tracer


def set_tracer(
    tracer: Tracer,
) -> None:
    """
    Replace the process-level default tracer.

    This should normally be called only by:

    - the application composition root;
    - tests.

    Business/domain code should never replace global infrastructure.
    """

    global _default_tracer

    _default_tracer = tracer