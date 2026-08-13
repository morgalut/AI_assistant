"""
Contracts for recommendation reason generation.

This module defines the boundary between:

    deterministic medical decision
                ↓
        reason generation
                ↓
      human-readable explanation

The decision has already been made before this layer is called.

Reason generators may explain a decision.

Reason generators must never:

- calculate C1-C4;
- change the decision status;
- override the rule engine;
- invent clinical facts;
- access raw PDFs through this interface;
- modify evidence;
- modify criterion states.

Implementations may include:

    TemplateReasonGenerator
    LLMReasonGenerator

Both implementations must satisfy the same contract.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from app.domain.criteria import CriterionCode, CriterionState
from app.domain.decisions import DecisionCause, DecisionStatus
from app.domain.facts import ClinicalFacts


# =============================================================================
# Criterion Context
# =============================================================================


class ReasonCriterion(BaseModel):
    """
    Minimal criterion information exposed to a reason generator.

    The reason layer receives the result of criterion evaluation.

    It does not receive the rule implementation or thresholds.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    criterion: CriterionCode

    state: CriterionState

    reason: str = Field(
        ...,
        min_length=1,
        description=(
            "Deterministic explanation produced by the criterion evaluator."
        ),
    )


# =============================================================================
# Reason Context
# =============================================================================


class ReasonContext(BaseModel):
    """
    Safe structured input for reason generation.

    Everything contained here has already passed through the deterministic
    application pipeline.

    The generator receives:

        case identity
        fixed decision
        fixed decision cause
        validated clinical facts
        C1-C4 results

    It deliberately does not receive:

        raw PDFs
        raw prompts
        raw LLM responses
        rule configuration
        rule thresholds
        internal execution reasoning
        provider credentials
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    case_id: str = Field(
        ...,
        min_length=1,
    )

    status: DecisionStatus

    cause: DecisionCause

    facts: ClinicalFacts

    criteria: tuple[ReasonCriterion, ...]


# =============================================================================
# Reason Result
# =============================================================================


class ReasonResult(BaseModel):
    """
    Human-readable explanation produced by a ReasonGenerator.

    The status is included intentionally.

    build_reason.py compares it against the authoritative deterministic
    evaluation and rejects any mismatch.

    Example:

        {
            "case_id": "PA-2025-847291",
            "status": "APPROVE",
            "reason": "...",
            "generator": "template"
        }
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    case_id: str = Field(
        ...,
        min_length=1,
    )

    status: DecisionStatus

    reason: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )

    generator: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description=(
            "Reason generation strategy identifier, "
            "for example 'template' or 'llm'."
        ),
    )


# =============================================================================
# Generator Port
# =============================================================================


@runtime_checkable
class ReasonGenerator(Protocol):
    """
    Port implemented by every reason-generation strategy.

    Examples:

        TemplateReasonGenerator
        LLMReasonGenerator

    Application code depends only on this interface.
    """

    async def generate(
        self,
        context: ReasonContext,
    ) -> ReasonResult:
        """
        Generate explanatory language for an already-fixed decision.

        The implementation must preserve:

            context.case_id
            context.status

        and must use only information contained in ReasonContext.
        """

        ...