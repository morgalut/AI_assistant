"""
Structured application logging for the medical-review system.

This module provides provider-independent structured logging used across the
Prior Authorization review pipeline.

Architecture:

    API Request
        │
        ▼
      case_id
      run_id
      trace_id
        │
        ▼
    ReviewCase
        │
        ├── ingestion
        ├── parsing
        ├── extraction
        ├── consistency
        ├── assembly
        ├── evidence
        ├── criteria
        ├── decision
        └── reason
              │
              ▼
       Structured Logs


Why this module exists
----------------------

A medical-review pipeline contains many independent processing stages.

A plain log such as:

    "extraction completed"

is insufficient because an operator cannot reliably answer:

    Which case?
    Which execution?
    Which document?
    Which pipeline stage?
    How long did it take?
    Did it succeed?
    Which trace contains the rest of the execution?

Structured logging gives every important event stable machine-readable
context.


Important safety rule
---------------------

Logs must NOT contain raw clinical document contents.

Do not log:

- full PDF text;
- prompts containing patient information;
- raw LLM responses containing clinical data;
- complete extraction objects;
- complete ClinicalFacts;
- evidence text;
- patient names;
- dates of birth;
- MRNs;
- insurance/member identifiers.

Identifiers intended for system correlation may be logged:

- case_id;
- run_id;
- trace_id;
- document_id;
- document_type;
- pipeline stage;
- parser/provider/model names;
- duration;
- status;
- error type.

Production log storage must still be treated as sensitive infrastructure.


Responsibilities
----------------

This module:

- configures application logging;
- emits JSON-compatible structured records;
- carries case/run/trace correlation context;
- provides stage-level logging helpers;
- measures stage duration;
- normalizes exception logging;
- keeps logging independent from FastAPI and concrete LLM providers.

This module does NOT:

- implement distributed tracing;
- call OpenTelemetry;
- persist run state;
- expose API endpoints;
- make clinical decisions;
- inspect document contents.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterator, Mapping


# =============================================================================
# Constants
# =============================================================================


DEFAULT_LOGGER_NAME = "medical_review"


# =============================================================================
# Pipeline Stage
# =============================================================================


class PipelineStage(str, Enum):
    """
    Stable names for observable review-pipeline stages.

    These values are intentionally infrastructure-neutral.

    They can later be reused by:

        logging
        tracing
        run events
        metrics
        diagnostics
    """

    INGESTION = "ingestion"
    CLASSIFICATION = "classification"
    PARSING = "parsing"
    EXTRACTION = "extraction"
    CONSISTENCY = "consistency"
    ASSEMBLY = "assembly"
    EVIDENCE = "evidence"
    CRITERIA = "criteria"
    DECISION = "decision"
    REASON = "reason"
    REVIEW = "review"


# =============================================================================
# Correlation Context
# =============================================================================


@dataclass(frozen=True, slots=True)
class LogContext:
    """
    Correlation information attached to structured log records.

    All values are optional because infrastructure startup and health checks
    may execute outside a case review.
    """

    case_id: str | None = None
    run_id: str | None = None
    trace_id: str | None = None
    document_id: str | None = None
    document_type: str | None = None


_current_context: ContextVar[LogContext] = ContextVar(
    "medical_review_log_context",
    default=LogContext(),
)


def get_log_context() -> LogContext:
    """
    Return the current execution logging context.

    ContextVar is used rather than a global variable because FastAPI may
    process many review requests concurrently in the same process.
    """

    return _current_context.get()


def set_log_context(
    *,
    case_id: str | None = None,
    run_id: str | None = None,
    trace_id: str | None = None,
    document_id: str | None = None,
    document_type: str | None = None,
) -> Token[LogContext]:
    """
    Set correlation context for the current asynchronous execution context.

    The returned token should normally be passed to reset_log_context().

    Example:

        token = set_log_context(
            case_id=case_id,
            run_id=run_id,
            trace_id=trace_id,
        )

        try:
            ...
        finally:
            reset_log_context(token)
    """

    return _current_context.set(
        LogContext(
            case_id=case_id,
            run_id=run_id,
            trace_id=trace_id,
            document_id=document_id,
            document_type=document_type,
        )
    )


def reset_log_context(
    token: Token[LogContext],
) -> None:
    """
    Restore the previous logging context.
    """

    _current_context.reset(token)


@contextmanager
def log_context(
    *,
    case_id: str | None = None,
    run_id: str | None = None,
    trace_id: str | None = None,
    document_id: str | None = None,
    document_type: str | None = None,
) -> Iterator[None]:
    """
    Temporarily apply structured correlation context.

    Example:

        with log_context(
            case_id="PA-2025-847291",
            run_id="run-123",
            trace_id="trace-456",
        ):
            logger.info(
                "review_started"
            )

    The previous context is restored automatically.
    """

    previous = get_log_context()

    token = _current_context.set(
        LogContext(
            case_id=(
                case_id
                if case_id is not None
                else previous.case_id
            ),
            run_id=(
                run_id
                if run_id is not None
                else previous.run_id
            ),
            trace_id=(
                trace_id
                if trace_id is not None
                else previous.trace_id
            ),
            document_id=(
                document_id
                if document_id is not None
                else previous.document_id
            ),
            document_type=(
                document_type
                if document_type is not None
                else previous.document_type
            ),
        )
    )

    try:
        yield

    finally:
        _current_context.reset(token)


# =============================================================================
# Structured Event
# =============================================================================


@dataclass(frozen=True, slots=True)
class StructuredLogEvent:
    """
    Internal normalized representation of one application log event.
    """

    event: str
    level: str
    timestamp: str

    case_id: str | None = None
    run_id: str | None = None
    trace_id: str | None = None
    document_id: str | None = None
    document_type: str | None = None

    stage: str | None = None
    duration_ms: float | None = None

    error_type: str | None = None
    error_message: str | None = None

    attributes: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """
        Convert the event into a JSON-compatible dictionary.

        None values are removed to keep emitted logs compact.
        """

        values: dict[str, Any] = {
            "timestamp": self.timestamp,
            "level": self.level,
            "event": self.event,
            "case_id": self.case_id,
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "document_id": self.document_id,
            "document_type": self.document_type,
            "stage": self.stage,
            "duration_ms": self.duration_ms,
            "error_type": self.error_type,
            "error_message": self.error_message,
        }

        if self.attributes:
            values["attributes"] = dict(
                self.attributes
            )

        return {
            key: value
            for key, value in values.items()
            if value is not None
        }


# =============================================================================
# JSON Formatter
# =============================================================================


class JSONLogFormatter(logging.Formatter):
    """
    Serialize application log records as one JSON object per line.

    This format works well with:

        Docker logs
        Loki
        Elasticsearch
        Datadog
        CloudWatch
        OpenSearch
        Splunk

    without coupling application code to any of those systems.
    """

    def format(
        self,
        record: logging.LogRecord,
    ) -> str:
        timestamp = datetime.fromtimestamp(
            record.created,
            tz=timezone.utc,
        ).isoformat()

        context = get_log_context()

        event = StructuredLogEvent(
            timestamp=timestamp,
            level=record.levelname,
            event=getattr(
                record,
                "event",
                record.getMessage(),
            ),
            case_id=getattr(
                record,
                "case_id",
                context.case_id,
            ),
            run_id=getattr(
                record,
                "run_id",
                context.run_id,
            ),
            trace_id=getattr(
                record,
                "trace_id",
                context.trace_id,
            ),
            document_id=getattr(
                record,
                "document_id",
                context.document_id,
            ),
            document_type=getattr(
                record,
                "document_type",
                context.document_type,
            ),
            stage=getattr(
                record,
                "stage",
                None,
            ),
            duration_ms=getattr(
                record,
                "duration_ms",
                None,
            ),
            error_type=getattr(
                record,
                "error_type",
                None,
            ),
            error_message=getattr(
                record,
                "error_message",
                None,
            ),
            attributes=getattr(
                record,
                "attributes",
                None,
            ),
        )

        return json.dumps(
            event.as_dict(),
            ensure_ascii=False,
            default=str,
        )


# =============================================================================
# Logger Configuration
# =============================================================================


def configure_logging(
    *,
    level: int | str = logging.INFO,
    logger_name: str = DEFAULT_LOGGER_NAME,
) -> logging.Logger:
    """
    Configure the medical-review application logger.

    Configuration is intentionally idempotent.

    Calling this function repeatedly does not keep adding handlers.
    """

    logger = logging.getLogger(
        logger_name
    )

    logger.setLevel(
        level
    )

    logger.propagate = False

    # Remove only handlers owned by this configuration function.
    for handler in list(
        logger.handlers
    ):
        if getattr(
            handler,
            "_medical_review_handler",
            False,
        ):
            logger.removeHandler(
                handler
            )

    handler = logging.StreamHandler(
        sys.stdout
    )

    handler._medical_review_handler = True  # type: ignore[attr-defined]

    handler.setFormatter(
        JSONLogFormatter()
    )

    logger.addHandler(
        handler
    )

    return logger


def get_logger(
    name: str | None = None,
) -> logging.Logger:
    """
    Return an application logger.

    Child logger example:

        get_logger("review_case")

    returns:

        medical_review.review_case
    """

    if not name:
        return logging.getLogger(
            DEFAULT_LOGGER_NAME
        )

    return logging.getLogger(
        f"{DEFAULT_LOGGER_NAME}.{name}"
    )


# =============================================================================
# Structured Logging Helpers
# =============================================================================


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    stage: PipelineStage | str | None = None,
    duration_ms: float | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> None:
    """
    Emit one structured application event.

    Do not place PHI or document contents in attributes.
    """

    normalized_stage = (
        stage.value
        if isinstance(
            stage,
            PipelineStage,
        )
        else stage
    )

    logger.log(
        level,
        event,
        extra={
            "event": event,
            "stage": normalized_stage,
            "duration_ms": duration_ms,
            "attributes": (
                dict(attributes)
                if attributes
                else None
            ),
        },
    )


def log_exception(
    logger: logging.Logger,
    event: str,
    error: BaseException,
    *,
    stage: PipelineStage | str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> None:
    """
    Emit a normalized structured failure event.

    Exception type and message are recorded.

    Raw request/document contents must never be attached here.
    """

    normalized_stage = (
        stage.value
        if isinstance(
            stage,
            PipelineStage,
        )
        else stage
    )

    logger.error(
        event,
        extra={
            "event": event,
            "stage": normalized_stage,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "attributes": (
                dict(attributes)
                if attributes
                else None
            ),
        },
        exc_info=True,
    )


# =============================================================================
# Stage Timer
# =============================================================================


@contextmanager
def logged_stage(
    logger: logging.Logger,
    stage: PipelineStage | str,
    *,
    attributes: Mapping[str, Any] | None = None,
) -> Iterator[None]:
    """
    Log start/completion/failure around one synchronous pipeline stage.

    Example:

        with logged_stage(
            logger,
            PipelineStage.ASSEMBLY,
        ):
            facts = assembler.assemble(
                source
            )

    Successful execution emits:

        stage_started
        stage_completed

    Failed execution emits:

        stage_started
        stage_failed

    The exception is re-raised.

    This helper must never swallow application failures.
    """

    normalized_stage = (
        stage.value
        if isinstance(
            stage,
            PipelineStage,
        )
        else stage
    )

    log_event(
        logger,
        "stage_started",
        stage=normalized_stage,
        attributes=attributes,
    )

    started = time.perf_counter()

    try:
        yield

    except Exception as error:
        duration_ms = (
            time.perf_counter()
            - started
        ) * 1000.0

        logger.error(
            "stage_failed",
            extra={
                "event": "stage_failed",
                "stage": normalized_stage,
                "duration_ms": round(
                    duration_ms,
                    3,
                ),
                "error_type": type(
                    error
                ).__name__,
                "error_message": str(
                    error
                ),
                "attributes": (
                    dict(attributes)
                    if attributes
                    else None
                ),
            },
            exc_info=True,
        )

        raise

    else:
        duration_ms = (
            time.perf_counter()
            - started
        ) * 1000.0

        log_event(
            logger,
            "stage_completed",
            stage=normalized_stage,
            duration_ms=round(
                duration_ms,
                3,
            ),
            attributes=attributes,
        )