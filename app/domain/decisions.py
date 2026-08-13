"""
Decision domain models for the Prior Authorization review system.

This module defines the final decision-related domain contracts.

It answers:

    "What does a decision look like?"

It does NOT answer:

    "How is the decision calculated?"

The calculation belongs in:

    app/rules/approval.py

Architectural flow:

    ClinicalFacts
         +
    Evidence
         ↓
    Criteria Evaluation
         ↓
    CriteriaResult
         ↓
    Deterministic Decision Engine
         ↓
    DecisionResult
         ↓
    Reason Builder
         ↓
    Recommendation

Important architectural rule:

    The LLM must never construct or modify DecisionStatus.

Only deterministic application/rule code may produce:

    APPROVE
    MANUAL_REVIEW
"""

from enum import Enum

from pydantic import BaseModel, Field

from app.domain.criteria import CriteriaResult


# ---------------------------------------------------------------------------
# Decision Status
# ---------------------------------------------------------------------------


class DecisionStatus(str, Enum):
    """
    Final Prior Authorization decision supported by the MVP.

    APPROVE
        Every required criterion explicitly passed and no blocking
        consistency problem exists.

    MANUAL_REVIEW
        Automatic approval cannot safely be produced.

    There is intentionally no DENY state in the current architecture.

    Missing evidence, conflicting evidence, failed criteria, or uncertain
    criteria therefore result in MANUAL_REVIEW rather than DENY.
    """

    APPROVE = "APPROVE"
    MANUAL_REVIEW = "MANUAL_REVIEW"


# ---------------------------------------------------------------------------
# Decision Cause
# ---------------------------------------------------------------------------


class DecisionCause(str, Enum):
    """
    Machine-readable explanation of why a decision received its status.

    These values are useful for:

    - API clients;
    - diagnostics;
    - audit traces;
    - tests;
    - observability;
    - future human-review routing.

    They are intentionally separate from the natural-language reason.
    """

    ALL_CRITERIA_PASSED = "ALL_CRITERIA_PASSED"

    CRITERION_FAILED = "CRITERION_FAILED"

    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

    MATERIAL_CONFLICT = "MATERIAL_CONFLICT"


# ---------------------------------------------------------------------------
# Decision Result
# ---------------------------------------------------------------------------


class DecisionResult(BaseModel):
    """
    Deterministic result produced by the decision engine.

    This object exists BEFORE natural-language reason generation.

    Example:

        {
            "status": "APPROVE",
            "cause": "ALL_CRITERIA_PASSED",
            "criteria": {...},
            "rule_version": "pa-v1"
        }

    The decision engine owns this object.

    The LLM reason generator receives this object as immutable input and
    must never change its values.
    """

    status: DecisionStatus = Field(
        ...,
        description="Final deterministic authorization status.",
    )

    cause: DecisionCause = Field(
        ...,
        description="Machine-readable reason for the decision status.",
    )

    criteria: CriteriaResult = Field(
        ...,
        description="Complete C1-C4 evaluation used by the decision.",
    )

    rule_version: str = Field(
        ...,
        min_length=1,
        description="Version of the deterministic rule set used.",
    )


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------


class Recommendation(BaseModel):
    """
    Final recommendation returned by the review pipeline.

    DecisionResult is deterministic.

    reason is presentation text generated AFTER the decision is fixed.

    The reason may eventually be produced by:

        1. deterministic Python templates; or
        2. a constrained LLM formatter.

    Neither implementation is allowed to modify the DecisionResult.
    """

    decision: DecisionResult = Field(
        ...,
        description="Immutable deterministic decision result.",
    )

    reason: str = Field(
        ...,
        min_length=1,
        description=(
            "Human-readable explanation derived only from validated "
            "decision facts and evidence."
        ),
    )

    evidence_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Evidence identifiers supporting the final recommendation."
        ),
    )