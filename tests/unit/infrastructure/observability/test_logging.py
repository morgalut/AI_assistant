
"""
Unit tests for structured application logging.

These tests protect the observability boundary:

    application pipeline
            ↓
      logging helpers
            ↓
      structured JSON

The logging layer must provide:

- valid JSON log records;
- stable pipeline-stage names;
- case/run/trace correlation;
- document-level nested correlation;
- ContextVar isolation and restoration;
- structured attributes;
- stage start/completion/failure events;
- duration measurement;
- normalized exception metadata;
- exception propagation;
- idempotent logger configuration.

These tests deliberately do NOT test:

- OpenTelemetry;
- distributed tracing;
- FastAPI middleware;
- Docker;
- external log aggregation;
- PDF parsing;
- clinical facts;
- LLM execution;
- authorization decisions.

Important PHI boundary:

The standard logging context must not contain patient names, MRNs, dates of
birth, document contents, prompts, LLM responses, or other clinical payloads.
"""

from __future__ import annotations

import json
import logging
from io import StringIO

import pytest

from app.infrastructure.observability.logging import (
    DEFAULT_LOGGER_NAME,
    JSONLogFormatter,
    LogContext,
    PipelineStage,
    configure_logging,
    get_log_context,
    get_logger,
    log_context,
    log_event,
    log_exception,
    logged_stage,
    reset_log_context,
    set_log_context,
)


# =============================================================================
# Test Helpers
# =============================================================================


def make_memory_logger(
    name: str,
) -> tuple[logging.Logger, StringIO]:
    """
    Create an isolated logger writing JSON records to StringIO.

    Using an in-memory stream keeps unit tests independent from stdout,
    Docker, and external log systems.
    """

    stream = StringIO()

    logger = logging.getLogger(
        f"test.medical_review.{name}"
    )

    logger.handlers.clear()

    logger.setLevel(
        logging.DEBUG
    )

    logger.propagate = False

    handler = logging.StreamHandler(
        stream
    )

    handler.setFormatter(
        JSONLogFormatter()
    )

    logger.addHandler(
        handler
    )

    return logger, stream


def read_records(
    stream: StringIO,
) -> list[dict[str, object]]:
    """
    Read newline-separated structured JSON records.
    """

    return [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]


# =============================================================================
# PipelineStage
# =============================================================================


def test_pipeline_stage_values_are_stable() -> None:
    """
    Stage identifiers may later be consumed by tracing, metrics, run APIs,
    and log-search tooling.

    Their external values therefore form an observability contract.
    """

    assert PipelineStage.INGESTION.value == "ingestion"
    assert PipelineStage.CLASSIFICATION.value == "classification"
    assert PipelineStage.PARSING.value == "parsing"
    assert PipelineStage.EXTRACTION.value == "extraction"
    assert PipelineStage.CONSISTENCY.value == "consistency"
    assert PipelineStage.ASSEMBLY.value == "assembly"
    assert PipelineStage.EVIDENCE.value == "evidence"
    assert PipelineStage.CRITERIA.value == "criteria"
    assert PipelineStage.DECISION.value == "decision"
    assert PipelineStage.REASON.value == "reason"
    assert PipelineStage.REVIEW.value == "review"


# =============================================================================
# Default Context
# =============================================================================


def test_default_log_context_is_empty() -> None:
    context = get_log_context()

    assert isinstance(
        context,
        LogContext,
    )

    assert context.case_id is None
    assert context.run_id is None
    assert context.trace_id is None
    assert context.document_id is None
    assert context.document_type is None


# =============================================================================
# Explicit Context API
# =============================================================================


def test_set_log_context_sets_all_fields() -> None:
    token = set_log_context(
        case_id="case-001",
        run_id="run-001",
        trace_id="trace-001",
        document_id="document-001",
        document_type="CT_CHEST",
    )

    try:
        context = get_log_context()

        assert context.case_id == "case-001"
        assert context.run_id == "run-001"
        assert context.trace_id == "trace-001"
        assert context.document_id == "document-001"
        assert context.document_type == "CT_CHEST"

    finally:
        reset_log_context(
            token
        )


def test_reset_log_context_restores_previous_context() -> None:
    outer_token = set_log_context(
        case_id="case-outer",
        run_id="run-outer",
    )

    try:
        inner_token = set_log_context(
            case_id="case-inner",
            run_id="run-inner",
        )

        assert (
            get_log_context().case_id
            == "case-inner"
        )

        reset_log_context(
            inner_token
        )

        restored = get_log_context()

        assert restored.case_id == "case-outer"
        assert restored.run_id == "run-outer"

    finally:
        reset_log_context(
            outer_token
        )


# =============================================================================
# log_context()
# =============================================================================


def test_log_context_applies_temporary_context() -> None:
    before = get_log_context()

    with log_context(
        case_id="case-002",
        run_id="run-002",
        trace_id="trace-002",
    ):
        current = get_log_context()

        assert current.case_id == "case-002"
        assert current.run_id == "run-002"
        assert current.trace_id == "trace-002"

    assert get_log_context() == before


def test_nested_log_context_inherits_parent_values() -> None:
    """
    A document-level scope should inherit case/run/trace information.
    """

    with log_context(
        case_id="case-003",
        run_id="run-003",
        trace_id="trace-003",
    ):
        with log_context(
            document_id="ct-001",
            document_type="CT_CHEST",
        ):
            context = get_log_context()

            assert context.case_id == "case-003"
            assert context.run_id == "run-003"
            assert context.trace_id == "trace-003"

            assert context.document_id == "ct-001"
            assert context.document_type == "CT_CHEST"


def test_nested_log_context_can_override_one_value() -> None:
    with log_context(
        case_id="case-004",
        document_id="document-parent",
    ):
        with log_context(
            document_id="document-child",
        ):
            context = get_log_context()

            assert context.case_id == "case-004"

            assert (
                context.document_id
                == "document-child"
            )

        restored = get_log_context()

        assert restored.case_id == "case-004"

        assert (
            restored.document_id
            == "document-parent"
        )


def test_log_context_restores_after_exception() -> None:
    before = get_log_context()

    with pytest.raises(
        RuntimeError,
        match="synthetic failure",
    ):
        with log_context(
            case_id="failed-case",
            run_id="failed-run",
        ):
            raise RuntimeError(
                "synthetic failure"
            )

    assert get_log_context() == before


# =============================================================================
# JSON Formatter
# =============================================================================


def test_json_formatter_outputs_valid_json() -> None:
    logger, stream = make_memory_logger(
        "valid-json"
    )

    logger.info(
        "example_event",
        extra={
            "event": "example_event",
        },
    )

    records = read_records(
        stream
    )

    assert len(records) == 1

    record = records[0]

    assert record["event"] == "example_event"
    assert record["level"] == "INFO"

    assert isinstance(
        record["timestamp"],
        str,
    )


def test_json_formatter_falls_back_to_log_message_for_event() -> None:
    """
    A raw logging call should still produce a useful event value.
    """

    logger, stream = make_memory_logger(
        "fallback-event"
    )

    logger.info(
        "plain_message"
    )

    record = read_records(
        stream
    )[0]

    assert record["event"] == "plain_message"


def test_json_formatter_includes_current_context() -> None:
    logger, stream = make_memory_logger(
        "formatter-context"
    )

    with log_context(
        case_id="case-005",
        run_id="run-005",
        trace_id="trace-005",
        document_id="document-005",
        document_type="LAB_RESULTS",
    ):
        logger.info(
            "document_processed",
            extra={
                "event": "document_processed",
            },
        )

    record = read_records(
        stream
    )[0]

    assert record["case_id"] == "case-005"
    assert record["run_id"] == "run-005"
    assert record["trace_id"] == "trace-005"

    assert (
        record["document_id"]
        == "document-005"
    )

    assert (
        record["document_type"]
        == "LAB_RESULTS"
    )


def test_json_formatter_omits_none_fields() -> None:
    logger, stream = make_memory_logger(
        "omit-none"
    )

    logger.info(
        "minimal_event",
        extra={
            "event": "minimal_event",
        },
    )

    record = read_records(
        stream
    )[0]

    optional_fields = {
        "case_id",
        "run_id",
        "trace_id",
        "document_id",
        "document_type",
        "stage",
        "duration_ms",
        "error_type",
        "error_message",
    }

    for field in optional_fields:
        assert field not in record


# =============================================================================
# log_event()
# =============================================================================


def test_log_event_emits_structured_event() -> None:
    logger, stream = make_memory_logger(
        "event"
    )

    log_event(
        logger,
        "extraction_completed",
        stage=PipelineStage.EXTRACTION,
    )

    record = read_records(
        stream
    )[0]

    assert (
        record["event"]
        == "extraction_completed"
    )

    assert (
        record["stage"]
        == "extraction"
    )

    assert record["level"] == "INFO"


def test_log_event_normalizes_enum_stage() -> None:
    logger, stream = make_memory_logger(
        "enum-stage"
    )

    log_event(
        logger,
        "parsing_completed",
        stage=PipelineStage.PARSING,
    )

    record = read_records(
        stream
    )[0]

    assert record["stage"] == "parsing"


def test_log_event_accepts_string_stage() -> None:
    logger, stream = make_memory_logger(
        "string-stage"
    )

    log_event(
        logger,
        "custom_stage",
        stage="custom-stage",
    )

    record = read_records(
        stream
    )[0]

    assert record["stage"] == "custom-stage"


def test_log_event_preserves_duration() -> None:
    logger, stream = make_memory_logger(
        "duration"
    )

    log_event(
        logger,
        "stage_completed",
        stage=PipelineStage.PARSING,
        duration_ms=125.75,
    )

    record = read_records(
        stream
    )[0]

    assert record["duration_ms"] == 125.75


def test_log_event_preserves_structured_attributes() -> None:
    logger, stream = make_memory_logger(
        "attributes"
    )

    log_event(
        logger,
        "document_extracted",
        stage=PipelineStage.EXTRACTION,
        attributes={
            "document_type": "CT_CHEST",
            "extractor": "structured-llm",
            "attempt": 1,
        },
    )

    record = read_records(
        stream
    )[0]

    assert record["attributes"] == {
        "document_type": "CT_CHEST",
        "extractor": "structured-llm",
        "attempt": 1,
    }


def test_log_event_supports_custom_level() -> None:
    logger, stream = make_memory_logger(
        "custom-level"
    )

    log_event(
        logger,
        "document_degraded",
        level=logging.WARNING,
        stage=PipelineStage.PARSING,
    )

    record = read_records(
        stream
    )[0]

    assert record["level"] == "WARNING"


# =============================================================================
# log_exception()
# =============================================================================


def test_log_exception_records_error_type_and_message() -> None:
    logger, stream = make_memory_logger(
        "exception"
    )

    error = ValueError(
        "synthetic validation error"
    )

    log_exception(
        logger,
        "extraction_failed",
        error,
        stage=PipelineStage.EXTRACTION,
    )

    record = read_records(
        stream
    )[0]

    assert (
        record["event"]
        == "extraction_failed"
    )

    assert (
        record["stage"]
        == "extraction"
    )

    assert (
        record["error_type"]
        == "ValueError"
    )

    assert (
        record["error_message"]
        == "synthetic validation error"
    )

    assert record["level"] == "ERROR"


def test_log_exception_preserves_attributes() -> None:
    logger, stream = make_memory_logger(
        "exception-attributes"
    )

    log_exception(
        logger,
        "provider_failed",
        RuntimeError(
            "provider unavailable"
        ),
        stage=PipelineStage.EXTRACTION,
        attributes={
            "provider": "openai",
            "attempt": 2,
        },
    )

    record = read_records(
        stream
    )[0]

    assert record["attributes"] == {
        "provider": "openai",
        "attempt": 2,
    }


# =============================================================================
# logged_stage() Success
# =============================================================================


def test_logged_stage_emits_start_and_completion() -> None:
    logger, stream = make_memory_logger(
        "stage-success"
    )

    with logged_stage(
        logger,
        PipelineStage.ASSEMBLY,
    ):
        result = 1 + 1

    assert result == 2

    records = read_records(
        stream
    )

    assert len(records) == 2

    started = records[0]
    completed = records[1]

    assert started["event"] == "stage_started"
    assert started["stage"] == "assembly"

    assert completed["event"] == "stage_completed"
    assert completed["stage"] == "assembly"

    assert isinstance(
        completed["duration_ms"],
        (int, float),
    )

    assert completed["duration_ms"] >= 0


def test_logged_stage_preserves_correlation_context() -> None:
    logger, stream = make_memory_logger(
        "stage-correlation"
    )

    with log_context(
        case_id="case-stage",
        run_id="run-stage",
        trace_id="trace-stage",
    ):
        with logged_stage(
            logger,
            PipelineStage.EVIDENCE,
        ):
            pass

    records = read_records(
        stream
    )

    assert len(records) == 2

    for record in records:
        assert (
            record["case_id"]
            == "case-stage"
        )

        assert (
            record["run_id"]
            == "run-stage"
        )

        assert (
            record["trace_id"]
            == "trace-stage"
        )


def test_logged_stage_preserves_attributes_on_success() -> None:
    logger, stream = make_memory_logger(
        "stage-attributes"
    )

    with logged_stage(
        logger,
        PipelineStage.EXTRACTION,
        attributes={
            "document_type": "PFT",
            "attempt": 1,
        },
    ):
        pass

    records = read_records(
        stream
    )

    assert records[0]["attributes"] == {
        "document_type": "PFT",
        "attempt": 1,
    }

    assert records[1]["attributes"] == {
        "document_type": "PFT",
        "attempt": 1,
    }


# =============================================================================
# logged_stage() Failure
# =============================================================================


def test_logged_stage_emits_failure_event() -> None:
    logger, stream = make_memory_logger(
        "stage-failure"
    )

    with pytest.raises(
        ValueError,
        match="synthetic stage failure",
    ):
        with logged_stage(
            logger,
            PipelineStage.CONSISTENCY,
        ):
            raise ValueError(
                "synthetic stage failure"
            )

    records = read_records(
        stream
    )

    assert len(records) == 2

    started = records[0]
    failed = records[1]

    assert started["event"] == "stage_started"

    assert failed["event"] == "stage_failed"
    assert failed["stage"] == "consistency"
    assert failed["level"] == "ERROR"

    assert (
        failed["error_type"]
        == "ValueError"
    )

    assert (
        failed["error_message"]
        == "synthetic stage failure"
    )

    assert isinstance(
        failed["duration_ms"],
        (int, float),
    )

    assert failed["duration_ms"] >= 0


def test_logged_stage_reraises_original_exception() -> None:
    """
    Observability must not change application control flow.
    """

    logger, _ = make_memory_logger(
        "stage-reraise"
    )

    expected = RuntimeError(
        "must propagate"
    )

    with pytest.raises(
        RuntimeError,
        match="must propagate",
    ) as captured:
        with logged_stage(
            logger,
            PipelineStage.DECISION,
        ):
            raise expected

    assert captured.value is expected


def test_logged_stage_preserves_attributes_on_failure() -> None:
    logger, stream = make_memory_logger(
        "stage-failure-attributes"
    )

    with pytest.raises(RuntimeError):
        with logged_stage(
            logger,
            PipelineStage.EXTRACTION,
            attributes={
                "document_type": "CT_CHEST",
                "attempt": 1,
            },
        ):
            raise RuntimeError(
                "synthetic failure"
            )

    records = read_records(
        stream
    )

    failed = records[-1]

    assert failed["attributes"] == {
        "document_type": "CT_CHEST",
        "attempt": 1,
    }


# =============================================================================
# Logger Factory
# =============================================================================


def test_get_logger_returns_default_application_logger() -> None:
    logger = get_logger()

    assert (
        logger.name
        == DEFAULT_LOGGER_NAME
    )


def test_get_logger_returns_named_child_logger() -> None:
    logger = get_logger(
        "review_case"
    )

    assert (
        logger.name
        == f"{DEFAULT_LOGGER_NAME}.review_case"
    )


# =============================================================================
# configure_logging()
# =============================================================================


def test_configure_logging_sets_requested_level() -> None:
    logger = configure_logging(
        logger_name="test_medical_review_level",
        level=logging.WARNING,
    )

    assert (
        logger.level
        == logging.WARNING
    )


def test_configure_logging_disables_propagation() -> None:
    logger = configure_logging(
        logger_name="test_medical_review_propagation",
    )

    assert logger.propagate is False


def test_configure_logging_is_idempotent() -> None:
    """
    Reconfiguration must not accumulate duplicate application-owned handlers.
    """

    logger_name = "test_medical_review_idempotent"

    first = configure_logging(
        logger_name=logger_name,
        level=logging.DEBUG,
    )

    first_handlers = [
        handler
        for handler in first.handlers
        if getattr(
            handler,
            "_medical_review_handler",
            False,
        )
    ]

    assert len(first_handlers) == 1

    second = configure_logging(
        logger_name=logger_name,
        level=logging.DEBUG,
    )

    second_handlers = [
        handler
        for handler in second.handlers
        if getattr(
            handler,
            "_medical_review_handler",
            False,
        )
    ]

    assert len(second_handlers) == 1


# =============================================================================
# PHI / Sensitive-Data Boundary
# =============================================================================


def test_log_context_contains_only_operational_correlation_fields() -> None:
    """
    This protects the standard correlation object from gradually becoming a
    container for clinical information.
    """

    fields = set(
        LogContext.__dataclass_fields__
    )

    assert fields == {
        "case_id",
        "run_id",
        "trace_id",
        "document_id",
        "document_type",
    }


def test_standard_stage_log_does_not_invent_clinical_fields() -> None:
    logger, stream = make_memory_logger(
        "phi-boundary"
    )

    with log_context(
        case_id="case-safe",
        run_id="run-safe",
        trace_id="trace-safe",
        document_id="document-safe",
        document_type="CT_CHEST",
    ):
        log_event(
            logger,
            "document_extracted",
            stage=PipelineStage.EXTRACTION,
        )

    record = read_records(
        stream
    )[0]

    forbidden = {
        "patient",
        "patient_name",
        "mrn",
        "date_of_birth",
        "member_id",
        "document_text",
        "clinical_facts",
        "evidence",
        "prompt",
        "llm_prompt",
        "llm_response",
    }

    assert forbidden.isdisjoint(
        record.keys()
    )


# =============================================================================
# Golden Correlation Test
# =============================================================================


def test_document_stage_contains_complete_operational_correlation() -> None:
    """
    End-to-end unit test of the logging primitives.

    It represents:

        case
          ↓
        run
          ↓
        trace
          ↓
        document
          ↓
        extraction stage

    without containing medical payload data.
    """

    logger, stream = make_memory_logger(
        "golden-correlation"
    )

    with log_context(
        case_id="case-golden",
        run_id="run-golden",
        trace_id="trace-golden",
    ):
        with log_context(
            document_id="03_CT_Chest_Report",
            document_type="CT_CHEST",
        ):
            with logged_stage(
                logger,
                PipelineStage.EXTRACTION,
                attributes={
                    "extractor": "structured-llm",
                    "attempt": 1,
                },
            ):
                pass

    records = read_records(
        stream
    )

    assert len(records) == 2

    completed = records[-1]

    assert completed["event"] == "stage_completed"
    assert completed["stage"] == "extraction"

    assert (
        completed["case_id"]
        == "case-golden"
    )

    assert (
        completed["run_id"]
        == "run-golden"
    )

    assert (
        completed["trace_id"]
        == "trace-golden"
    )

    assert (
        completed["document_id"]
        == "03_CT_Chest_Report"
    )

    assert (
        completed["document_type"]
        == "CT_CHEST"
    )

    assert completed["attributes"] == {
        "extractor": "structured-llm",
        "attempt": 1,
    }

    assert completed["duration_ms"] >= 0