"""
Unit tests for app.api.runs.

These tests verify the operational run-inspection API contract.

The run API is deliberately separate from the medical decision API.

Conceptually:

    ReviewCase
        |
        +--> medical result
        |       APPROVE
        |       MANUAL_REVIEW
        |
        +--> operational run
                QUEUED
                RUNNING
                COMPLETED
                FAILED

These are different state machines.

Important invariant:

    COMPLETED + MANUAL_REVIEW

is valid.

It means:

    the system completed successfully
        ↓
    deterministic medical evaluation completed
        ↓
    the case requires manual review

By contrast:

    FAILED

means the technical/application pipeline did not complete successfully.

These tests intentionally do NOT test:

- PostgreSQL;
- Redis;
- real persistence;
- ReviewCase execution;
- PDF parsing;
- LLM extraction;
- C1-C4;
- medical decisions;
- tracing infrastructure;
- FastAPI application composition.

Those concerns belong to their respective unit/integration/E2E tests.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.api.runs import (
    RunEvent,
    RunEventStatus,
    RunEventsResponse,
    RunRecord,
    RunStatus,
    RunStore,
    _require_run,
    get_run,
    get_run_events,
)


# =============================================================================
# Test Helpers
# =============================================================================


def timestamp(
    *,
    second: int = 0,
) -> datetime:
    """
    Return a stable timezone-aware timestamp.

    Tests should not depend on datetime.now().
    """

    return datetime(
        2025,
        12,
        10,
        10,
        30,
        second,
        tzinfo=UTC,
    )


def completed_run(
    *,
    run_id: str = "run-001",
    case_id: str = "PA-2025-847291",
    trace_id: str = "trace-001",
    decision_status: str | None = "APPROVE",
) -> RunRecord:
    """
    Build a valid completed run.
    """

    return RunRecord(
        run_id=run_id,
        case_id=case_id,
        trace_id=trace_id,
        status=RunStatus.COMPLETED,
        created_at=timestamp(second=0),
        started_at=timestamp(second=1),
        completed_at=timestamp(second=2),
        document_count=5,
        decision_status=decision_status,
    )


def failed_run(
    *,
    run_id: str = "run-failed",
) -> RunRecord:
    """
    Build a technically failed run.

    This is deliberately not represented as MANUAL_REVIEW.
    """

    return RunRecord(
        run_id=run_id,
        case_id="PA-2025-847291",
        trace_id="trace-failed",
        status=RunStatus.FAILED,
        created_at=timestamp(second=0),
        started_at=timestamp(second=1),
        completed_at=timestamp(second=2),
        document_count=5,
        error_type="ExtractionError",
        decision_status=None,
    )


def run_event(
    *,
    event_id: str = "event-001",
    run_id: str = "run-001",
    trace_id: str = "trace-001",
    stage: str = "extraction",
    event_status: RunEventStatus = RunEventStatus.COMPLETED,
    document_id: str | None = "03_CT_Chest_Report",
    document_type: str | None = "CT_CHEST",
) -> RunEvent:
    """
    Build one safe operational event.
    """

    return RunEvent(
        event_id=event_id,
        run_id=run_id,
        trace_id=trace_id,
        stage=stage,
        status=event_status,
        timestamp=timestamp(second=1),
        duration_ms=125.5,
        document_id=document_id,
        document_type=document_type,
        attributes={
            "parser": "pymupdf",
        },
    )


# =============================================================================
# Fake Store
# =============================================================================


class FakeRunStore:
    """
    Minimal in-memory test double for RunStore.

    This is not the application's future InMemoryRunStore.

    It exists only to isolate the API unit tests from persistence.
    """

    def __init__(
        self,
        *,
        runs: dict[str, RunRecord] | None = None,
        events: dict[str, tuple[RunEvent, ...]] | None = None,
    ) -> None:
        self.runs = runs or {}
        self.events = events or {}

        self.get_run_calls: list[str] = []

        self.get_events_calls: list[
            tuple[str, int, int]
        ] = []

    async def get_run(
        self,
        run_id: str,
    ) -> RunRecord | None:
        self.get_run_calls.append(
            run_id
        )

        return self.runs.get(
            run_id
        )

    async def get_events(
        self,
        *,
        run_id: str,
        offset: int,
        limit: int,
    ) -> tuple[tuple[RunEvent, ...], int]:
        self.get_events_calls.append(
            (
                run_id,
                offset,
                limit,
            )
        )

        all_events = self.events.get(
            run_id,
            (),
        )

        selected = all_events[
            offset : offset + limit
        ]

        return (
            selected,
            len(all_events),
        )


# =============================================================================
# Protocol Contract
# =============================================================================


def test_fake_store_satisfies_run_store_protocol() -> None:
    """
    The API must depend on the RunStore abstraction rather than a concrete
    persistence implementation.
    """

    store = FakeRunStore()

    assert isinstance(
        store,
        RunStore,
    )


# =============================================================================
# RunStatus
# =============================================================================


def test_run_status_has_expected_operational_states() -> None:
    """
    Operational states must remain separate from medical decision states.
    """

    assert {
        item.value
        for item in RunStatus
    } == {
        "QUEUED",
        "RUNNING",
        "COMPLETED",
        "FAILED",
    }


def test_manual_review_is_not_a_run_status() -> None:
    """
    MANUAL_REVIEW belongs to DecisionStatus, not RunStatus.
    """

    assert "MANUAL_REVIEW" not in {
        item.value
        for item in RunStatus
    }


def test_approve_is_not_a_run_status() -> None:
    """
    APPROVE belongs to the medical decision state machine.
    """

    assert "APPROVE" not in {
        item.value
        for item in RunStatus
    }


# =============================================================================
# RunRecord Validation
# =============================================================================


def test_completed_run_can_contain_approve_decision() -> None:
    run = completed_run(
        decision_status="APPROVE",
    )

    assert run.status is RunStatus.COMPLETED
    assert run.decision_status == "APPROVE"


def test_completed_run_can_contain_manual_review_decision() -> None:
    """
    This is an important architectural invariant.

    The pipeline may complete successfully while the deterministic medical
    decision routes the case to manual review.
    """

    run = completed_run(
        decision_status="MANUAL_REVIEW",
    )

    assert run.status is RunStatus.COMPLETED
    assert run.decision_status == "MANUAL_REVIEW"


def test_failed_run_does_not_require_medical_decision() -> None:
    """
    A technical failure must not fabricate a medical outcome.
    """

    run = failed_run()

    assert run.status is RunStatus.FAILED
    assert run.decision_status is None
    assert run.error_type == "ExtractionError"


def test_run_record_rejects_negative_document_count() -> None:
    with pytest.raises(ValidationError):
        RunRecord(
            run_id="run-001",
            case_id="PA-001",
            trace_id="trace-001",
            status=RunStatus.RUNNING,
            created_at=timestamp(),
            document_count=-1,
        )


def test_run_record_rejects_unknown_fields() -> None:
    """
    Operational API models are strict.

    Unexpected fields must not silently become part of the public contract.
    """

    with pytest.raises(ValidationError):
        RunRecord(
            run_id="run-001",
            case_id="PA-001",
            trace_id="trace-001",
            status=RunStatus.RUNNING,
            created_at=timestamp(),
            document_count=1,
            patient_name="Margaret A. Johnson",
        )


def test_run_record_is_immutable() -> None:
    """
    API response objects represent stable snapshots.
    """

    run = completed_run()

    with pytest.raises(ValidationError):
        run.status = RunStatus.FAILED


# =============================================================================
# PHI Boundary
# =============================================================================


def test_run_record_has_no_patient_identity_fields() -> None:
    """
    Run inspection must not become another clinical-data endpoint.
    """

    fields = set(
        RunRecord.model_fields
    )

    assert "patient" not in fields
    assert "patient_name" not in fields
    assert "name" not in fields
    assert "date_of_birth" not in fields
    assert "dob" not in fields
    assert "mrn" not in fields


def test_run_event_has_no_raw_clinical_payload_fields() -> None:
    """
    Events expose operational metadata, not complete clinical payloads.
    """

    fields = set(
        RunEvent.model_fields
    )

    forbidden = {
        "patient",
        "patient_name",
        "mrn",
        "date_of_birth",
        "clinical_facts",
        "evidence",
        "prompt",
        "raw_prompt",
        "raw_response",
        "document_text",
    }

    assert fields.isdisjoint(
        forbidden
    )


# =============================================================================
# RunEvent Validation
# =============================================================================


def test_run_event_preserves_trace_correlation() -> None:
    event = run_event(
        run_id="run-123",
        trace_id="trace-456",
    )

    assert event.run_id == "run-123"
    assert event.trace_id == "trace-456"


def test_run_event_rejects_negative_duration() -> None:
    with pytest.raises(ValidationError):
        RunEvent(
            event_id="event-001",
            run_id="run-001",
            trace_id="trace-001",
            stage="parsing",
            status=RunEventStatus.COMPLETED,
            timestamp=timestamp(),
            duration_ms=-1,
        )


# =============================================================================
# _require_run
# =============================================================================


@pytest.mark.asyncio
async def test_require_run_returns_existing_run() -> None:
    run = completed_run()

    store = FakeRunStore(
        runs={
            run.run_id: run,
        },
    )

    result = await _require_run(
        run_id=run.run_id,
        store=store,
    )

    assert result is run

    assert store.get_run_calls == [
        "run-001",
    ]


@pytest.mark.asyncio
async def test_require_run_returns_404_for_unknown_run() -> None:
    store = FakeRunStore()

    with pytest.raises(HTTPException) as exc_info:
        await _require_run(
            run_id="missing-run",
            store=store,
        )

    error = exc_info.value

    assert error.status_code == 404

    assert error.detail == {
        "code": "RUN_NOT_FOUND",
        "message": (
            "Run 'missing-run' was not found."
        ),
    }


# =============================================================================
# GET /runs/{run_id}
# =============================================================================


@pytest.mark.asyncio
async def test_get_run_returns_store_record() -> None:
    run = completed_run()

    store = FakeRunStore(
        runs={
            run.run_id: run,
        },
    )

    result = await get_run(
        run_id="run-001",
        store=store,
    )

    assert result is run


@pytest.mark.asyncio
async def test_get_run_propagates_not_found_as_404() -> None:
    store = FakeRunStore()

    with pytest.raises(HTTPException) as exc_info:
        await get_run(
            run_id="does-not-exist",
            store=store,
        )

    assert exc_info.value.status_code == 404


# =============================================================================
# GET /runs/{run_id}/events
# =============================================================================


@pytest.mark.asyncio
async def test_get_run_events_returns_events() -> None:
    run = completed_run()

    first = run_event(
        event_id="event-001",
        stage="parsing",
    )

    second = run_event(
        event_id="event-002",
        stage="extraction",
    )

    store = FakeRunStore(
        runs={
            run.run_id: run,
        },
        events={
            run.run_id: (
                first,
                second,
            ),
        },
    )

    result = await get_run_events(
        run_id=run.run_id,
        store=store,
        offset=0,
        limit=100,
    )

    assert isinstance(
        result,
        RunEventsResponse,
    )

    assert result.run_id == run.run_id

    assert result.events == (
        first,
        second,
    )

    assert result.total == 2
    assert result.offset == 0
    assert result.limit == 100


@pytest.mark.asyncio
async def test_get_run_events_checks_run_exists_first() -> None:
    """
    Unknown run must produce 404 rather than an ambiguous empty event list.
    """

    store = FakeRunStore()

    with pytest.raises(HTTPException) as exc_info:
        await get_run_events(
            run_id="missing-run",
            store=store,
            offset=0,
            limit=100,
        )

    assert exc_info.value.status_code == 404

    assert store.get_run_calls == [
        "missing-run",
    ]

    assert store.get_events_calls == []


@pytest.mark.asyncio
async def test_existing_run_with_no_events_returns_empty_collection() -> None:
    """
    Existing run + no events is different from an unknown run.
    """

    run = completed_run()

    store = FakeRunStore(
        runs={
            run.run_id: run,
        },
    )

    result = await get_run_events(
        run_id=run.run_id,
        store=store,
        offset=0,
        limit=100,
    )

    assert result.events == ()
    assert result.total == 0


@pytest.mark.asyncio
async def test_get_run_events_passes_pagination_to_store() -> None:
    run = completed_run()

    events = tuple(
        run_event(
            event_id=f"event-{index}",
            stage=f"stage-{index}",
        )
        for index in range(10)
    )

    store = FakeRunStore(
        runs={
            run.run_id: run,
        },
        events={
            run.run_id: events,
        },
    )

    result = await get_run_events(
        run_id=run.run_id,
        store=store,
        offset=3,
        limit=2,
    )

    assert store.get_events_calls == [
        (
            "run-001",
            3,
            2,
        ),
    ]

    assert result.total == 10
    assert len(result.events) == 2

    assert result.events[0].event_id == "event-3"
    assert result.events[1].event_id == "event-4"


# =============================================================================
# Serialization Contract
# =============================================================================


def test_run_record_serializes_expected_public_shape() -> None:
    run = completed_run()

    payload = run.model_dump(
        mode="json"
    )

    assert payload == {
        "run_id": "run-001",
        "case_id": "PA-2025-847291",
        "trace_id": "trace-001",
        "status": "COMPLETED",
        "created_at": "2025-12-10T10:30:00Z",
        "started_at": "2025-12-10T10:30:01Z",
        "completed_at": "2025-12-10T10:30:02Z",
        "document_count": 5,
        "error_type": None,
        "decision_status": "APPROVE",
    }


def test_run_event_serializes_expected_public_shape() -> None:
    event = run_event()

    payload: dict[str, Any] = event.model_dump(
        mode="json"
    )

    assert payload == {
        "event_id": "event-001",
        "run_id": "run-001",
        "trace_id": "trace-001",
        "stage": "extraction",
        "status": "COMPLETED",
        "timestamp": "2025-12-10T10:30:01Z",
        "duration_ms": 125.5,
        "document_id": "03_CT_Chest_Report",
        "document_type": "CT_CHEST",
        "error_type": None,
        "attributes": {
            "parser": "pymupdf",
        },
    }
# =============================================================================
# Concrete In-Memory Store
# =============================================================================


@pytest.mark.asyncio
async def test_in_memory_store_records_run_lifecycle_and_events() -> None:
    """The MVP store must support ReviewCase writes and API reads."""

    from app.infrastructure.runs.memory import InMemoryRunStore

    store = InMemoryRunStore()

    await store.start_run(
        run_id="run-live",
        case_id="PA-001",
        trace_id="trace-live",
        document_count=5,
    )

    await store.record_event(
        run_id="run-live",
        trace_id="trace-live",
        stage="parsing",
        status="STARTED",
        attributes={"document_count": 5},
    )

    await store.record_event(
        run_id="run-live",
        trace_id="trace-live",
        stage="parsing",
        status="COMPLETED",
        duration_ms=12.5,
        attributes={"document_count": 5},
    )

    await store.complete_run(
        run_id="run-live",
        decision_status="MANUAL_REVIEW",
    )

    run = await store.get_run("run-live")
    assert run is not None
    assert run.status is RunStatus.COMPLETED
    assert run.decision_status == "MANUAL_REVIEW"
    assert run.error_type is None

    events, total = await store.get_events(
        run_id="run-live",
        offset=0,
        limit=100,
    )

    assert total == 2
    assert [event.status for event in events] == [
        RunEventStatus.STARTED,
        RunEventStatus.COMPLETED,
    ]
    assert events[1].duration_ms == 12.5


@pytest.mark.asyncio
async def test_in_memory_store_failed_run_has_no_medical_decision() -> None:
    """Technical failure must never fabricate APPROVE/MANUAL_REVIEW."""

    from app.infrastructure.runs.memory import InMemoryRunStore

    store = InMemoryRunStore()

    await store.start_run(
        run_id="run-failed-live",
        case_id="PA-001",
        trace_id="trace-failed-live",
        document_count=5,
    )

    await store.fail_run(
        run_id="run-failed-live",
        error_type="ExtractionProviderError",
    )

    run = await store.get_run("run-failed-live")
    assert run is not None
    assert run.status is RunStatus.FAILED
    assert run.error_type == "ExtractionProviderError"
    assert run.decision_status is None


@pytest.mark.asyncio
async def test_in_memory_store_rejects_duplicate_run_id() -> None:
    from app.infrastructure.runs.memory import InMemoryRunStore

    store = InMemoryRunStore()

    await store.start_run(
        run_id="duplicate-run",
        case_id="PA-001",
        trace_id="trace-1",
        document_count=1,
    )

    with pytest.raises(ValueError, match="already exists"):
        await store.start_run(
            run_id="duplicate-run",
            case_id="PA-002",
            trace_id="trace-2",
            document_count=1,
        )
