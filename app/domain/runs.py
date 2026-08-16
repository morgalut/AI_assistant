"""Operational run-state domain models.

These models contain execution metadata only. They deliberately exclude PHI,
clinical facts, evidence payloads, prompts, and raw provider responses.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RunModel(BaseModel):
    """Strict immutable base model for operational run state."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


class RunStatus(str, Enum):
    """Technical lifecycle state of one review execution."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RunEventStatus(str, Enum):
    """Lifecycle state of one operational stage event."""

    STARTED = "STARTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    WARNING = "WARNING"


class RunEvent(RunModel):
    """Safe stage-level operational event."""

    event_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    status: RunEventStatus
    timestamp: datetime
    duration_ms: float | None = Field(default=None, ge=0)
    document_id: str | None = Field(default=None, min_length=1)
    document_type: str | None = Field(default=None, min_length=1)
    error_type: str | None = Field(default=None, min_length=1)
    attributes: dict[str, Any] = Field(default_factory=dict)


class RunRecord(RunModel):
    """Operational snapshot for one ReviewCase execution."""

    run_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    status: RunStatus
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    document_count: int = Field(default=0, ge=0)
    error_type: str | None = Field(default=None, min_length=1)
    decision_status: str | None = Field(default=None, min_length=1)
