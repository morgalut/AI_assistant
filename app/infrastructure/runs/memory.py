"""Thread-safe in-memory operational run store.

This adapter is intended for local development, tests, and the current MVP.
It stores only operational metadata and deliberately excludes PHI and complete
clinical payloads.

The object satisfies the read-side ``RunStore`` protocol used by
``app.api.runs`` and also exposes write-side methods consumed by
``ReviewCase`` through its provider-independent ``RunRecorder`` protocol.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any, Mapping

from app.domain.runs import (
    RunEvent,
    RunEventStatus,
    RunRecord,
    RunStatus,
)


class InMemoryRunStore:
    """In-process storage for safe run records and stage events.

    The store is protected by an ``asyncio.Lock`` because a single FastAPI
    process can execute multiple review requests concurrently.

    This implementation is not durable. A process restart clears all runs.
    Production deployments that require durable audit history should replace
    it with a database-backed implementation behind the same contracts.
    """

    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._events: dict[str, list[RunEvent]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(tz=UTC)

    async def start_run(
        self,
        *,
        run_id: str,
        case_id: str,
        trace_id: str,
        document_count: int,
    ) -> None:
        """Create the authoritative RUNNING record for one execution."""

        now = self._now()

        record = RunRecord(
            run_id=run_id,
            case_id=case_id,
            trace_id=trace_id,
            status=RunStatus.RUNNING,
            created_at=now,
            started_at=now,
            document_count=document_count,
        )

        async with self._lock:
            if run_id in self._runs:
                raise ValueError(
                    f"Run {run_id!r} already exists."
                )

            self._runs[run_id] = record
            self._events[run_id] = []

    async def complete_run(
        self,
        *,
        run_id: str,
        decision_status: str,
    ) -> None:
        """Mark one technically successful pipeline execution COMPLETED."""

        async with self._lock:
            current = self._require_existing(run_id)

            self._runs[run_id] = current.model_copy(
                update={
                    "status": RunStatus.COMPLETED,
                    "completed_at": self._now(),
                    "error_type": None,
                    "decision_status": decision_status,
                }
            )

    async def fail_run(
        self,
        *,
        run_id: str,
        error_type: str,
    ) -> None:
        """Mark a technical/application failure without fabricating a decision."""

        async with self._lock:
            current = self._require_existing(run_id)

            self._runs[run_id] = current.model_copy(
                update={
                    "status": RunStatus.FAILED,
                    "completed_at": self._now(),
                    "error_type": error_type,
                    "decision_status": None,
                }
            )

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
    ) -> None:
        """Append one safe operational event.

        ``attributes`` must contain operational metadata only. ReviewCase owns
        the list of values it sends here and deliberately excludes PHI.
        """

        event = RunEvent(
            event_id=f"event-{uuid.uuid4().hex}",
            run_id=run_id,
            trace_id=trace_id,
            stage=stage,
            status=RunEventStatus(status),
            timestamp=self._now(),
            duration_ms=duration_ms,
            document_id=document_id,
            document_type=document_type,
            error_type=error_type,
            attributes=dict(attributes or {}),
        )

        async with self._lock:
            self._require_existing(run_id)
            self._events.setdefault(run_id, []).append(event)

    async def get_run(
        self,
        run_id: str,
    ) -> RunRecord | None:
        """Return one immutable run snapshot."""

        async with self._lock:
            return self._runs.get(run_id)

    async def get_events(
        self,
        *,
        run_id: str,
        offset: int,
        limit: int,
    ) -> tuple[tuple[RunEvent, ...], int]:
        """Return a stable paginated event snapshot and total count."""

        async with self._lock:
            events = tuple(self._events.get(run_id, ()))

        return (
            events[offset : offset + limit],
            len(events),
        )

    async def clear(self) -> None:
        """Clear all in-memory state. Primarily useful for tests."""

        async with self._lock:
            self._runs.clear()
            self._events.clear()

    def _require_existing(self, run_id: str) -> RunRecord:
        try:
            return self._runs[run_id]
        except KeyError as exc:
            raise KeyError(
                f"Run {run_id!r} does not exist."
            ) from exc
