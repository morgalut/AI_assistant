"""
Run inspection API.

This module exposes operational information about medical-review executions.

Endpoints:

    GET /api/v1/runs/{run_id}
    GET /api/v1/runs/{run_id}/events

Architecture:

    ReviewCase execution
           │
           ├── run_id
           ├── trace_id
           ├── lifecycle status
           └── stage events
                   │
                   ▼
                RunStore
                   │
                   ▼
             app/api/runs.py
                   │
                   ▼
                HTTP JSON

This module is deliberately separate from:

    app/api/cases.py

because the case-review response is the assignment/business response, while
run inspection is operational/audit information.

Responsibilities
----------------

This module may:

- retrieve one run by run_id;
- return run lifecycle/status;
- return safe stage-level execution events;
- expose run_id / trace_id correlation;
- return 404 for unknown runs.

This module must NOT:

- execute medical review;
- parse PDFs;
- call an LLM;
- evaluate C1-C4;
- change a decision;
- expose raw prompts;
- expose raw document text;
- expose raw LLM responses;
- expose PHI from extraction payloads.

Important safety rule
---------------------

Run events are operational metadata.

They should contain information such as:

    stage
    status
    timestamp
    duration
    document_id
    document_type
    error type

They must not contain:

    patient name
    MRN
    DOB
    clinical text
    complete ClinicalFacts
    complete EvidenceCollection
    raw prompts
"""

from __future__ import annotations

from typing import Annotated, Protocol, runtime_checkable

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from pydantic import BaseModel, ConfigDict, Field

from app.domain.runs import (
    RunEvent,
    RunEventStatus,
    RunRecord,
    RunStatus,
)

# =============================================================================
# Router
# =============================================================================


router = APIRouter(
    prefix="/api/v1/runs",
    tags=["runs"],
)


# =============================================================================
# Run Events Response
# =============================================================================


class RunEventsResponse(BaseModel):
    """Paginated safe event response for one operational run."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    run_id: str = Field(min_length=1)
    events: tuple[RunEvent, ...]
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)


# =============================================================================
# Run Store Port
# =============================================================================


@runtime_checkable
class RunStore(Protocol):
    """
    Persistence boundary for operational run state.

    Implementations may include:

        InMemoryRunStore
        PostgresRunStore
        RedisRunStore

    API code depends only on this interface.

    The store must never require the API layer to know how run data is
    physically persisted.
    """

    async def get_run(
        self,
        run_id: str,
    ) -> RunRecord | None:
        """
        Return one run or None when it does not exist.
        """

        ...

    async def get_events(
        self,
        *,
        run_id: str,
        offset: int,
        limit: int,
    ) -> tuple[tuple[RunEvent, ...], int]:
        """
        Return:

            events
            total_count

        for one run.
        """

        ...


# =============================================================================
# Dependency Boundary
# =============================================================================


def get_run_store() -> RunStore:
    """
    Resolve the configured RunStore.

    app/main.py must wire the concrete implementation.

    Keeping construction outside this module prevents the HTTP adapter from
    depending directly on a database or in-memory implementation.
    """

    raise RuntimeError(
        "RunStore dependency has not been configured. "
        "Configure get_run_store in app/main.py."
    )


RunStoreDependency = Annotated[
    RunStore,
    Depends(get_run_store),
]


# =============================================================================
# Helpers
# =============================================================================


async def _require_run(
    *,
    run_id: str,
    store: RunStore,
) -> RunRecord:
    """
    Resolve one run or return a stable HTTP 404.

    This helper also prevents the events endpoint from returning an ambiguous
    empty list for a run that does not exist.
    """

    run = await store.get_run(
        run_id
    )

    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "RUN_NOT_FOUND",
                "message": (
                    f"Run {run_id!r} was not found."
                ),
            },
        )

    return run


# =============================================================================
# GET /runs/{run_id}
# =============================================================================


@router.get(
    "/{run_id}",
    response_model=RunRecord,
    status_code=status.HTTP_200_OK,
    summary="Get review run",
)
async def get_run(
    run_id: str,
    store: RunStoreDependency,
) -> RunRecord:
    """
    Return operational state for one review run.

    Example:

        GET /api/v1/runs/run-123

    Response:

        {
            "run_id": "run-123",
            "case_id": "PA-2025-847291",
            "trace_id": "trace-456",
            "status": "COMPLETED",
            ...
        }

    This endpoint must not be used as a second medical-decision API.
    """

    return await _require_run(
        run_id=run_id,
        store=store,
    )


# =============================================================================
# GET /runs/{run_id}/events
# =============================================================================


@router.get(
    "/{run_id}/events",
    response_model=RunEventsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get review run events",
)
async def get_run_events(
    run_id: str,
    store: RunStoreDependency,
    offset: Annotated[
        int,
        Query(
            ge=0,
            description="Number of events to skip.",
        ),
    ] = 0,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=200,
            description=(
                "Maximum number of events to return."
            ),
        ),
    ] = 100,
) -> RunEventsResponse:
    """
    Return safe stage-level events for one run.

    The endpoint first verifies that the run itself exists.

    This distinction is important:

        existing run with no events
            -> 200 + []

        unknown run
            -> 404
    """

    await _require_run(
        run_id=run_id,
        store=store,
    )

    events, total = await store.get_events(
        run_id=run_id,
        offset=offset,
        limit=limit,
    )

    return RunEventsResponse(
        run_id=run_id,
        events=events,
        total=total,
        offset=offset,
        limit=limit,
    )