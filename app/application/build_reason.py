"""
Application service for generating a human-readable explanation for an
already completed Prior Authorization evaluation.

Pipeline:

    ClinicalFacts
          +
    CaseEvaluationResult
          ↓
    build_reason_context()
          ↓
    ReasonGenerator
          ↓
    ReasonResult
          ↓
    invariant validation

Critical invariant:

    decision before reason generation
        ==
    decision after reason generation

The reason generator has no decision authority.
"""

from __future__ import annotations

from app.application.evaluate_case import CaseEvaluationResult
from app.domain.facts import ClinicalFacts
from app.reasoning.base import (
    ReasonContext,
    ReasonCriterion,
    ReasonGenerator,
    ReasonResult,
)


# =============================================================================
# Context Builder
# =============================================================================


def build_reason_context(
    *,
    facts: ClinicalFacts,
    evaluation: CaseEvaluationResult,
) -> ReasonContext:
    """
    Build the safe structured context supplied to the reason generator.

    No clinical rule evaluation occurs here.

    C1-C4 have already been evaluated by the deterministic rule engine.
    """

    criteria = (
        ReasonCriterion(
            criterion=evaluation.criteria.c1.criterion,
            state=evaluation.criteria.c1.state,
            reason=evaluation.criteria.c1.reason,
        ),
        ReasonCriterion(
            criterion=evaluation.criteria.c2.criterion,
            state=evaluation.criteria.c2.state,
            reason=evaluation.criteria.c2.reason,
        ),
        ReasonCriterion(
            criterion=evaluation.criteria.c3.criterion,
            state=evaluation.criteria.c3.state,
            reason=evaluation.criteria.c3.reason,
        ),
        ReasonCriterion(
            criterion=evaluation.criteria.c4.criterion,
            state=evaluation.criteria.c4.state,
            reason=evaluation.criteria.c4.reason,
        ),
    )

    return ReasonContext(
        case_id=evaluation.case_id,
        status=evaluation.status,
        cause=evaluation.cause,
        facts=facts,
        criteria=criteria,
    )


# =============================================================================
# Result Guard
# =============================================================================


def _validate_reason_result(
    *,
    evaluation: CaseEvaluationResult,
    result: ReasonResult,
) -> None:
    """
    Validate the output of a reason generator.

    A reason generator is treated as untrusted with respect to decision
    authority.

    It cannot change:

        case_id
        status
    """

    if result.case_id != evaluation.case_id:
        raise ValueError(
            "Reason generator returned a different case_id: "
            f"{result.case_id!r} != {evaluation.case_id!r}"
        )

    if result.status != evaluation.status:
        raise ValueError(
            "Reason generator attempted to change decision status: "
            f"{result.status!r} != {evaluation.status!r}"
        )


# =============================================================================
# Application Function
# =============================================================================


async def build_reason(
    *,
    facts: ClinicalFacts,
    evaluation: CaseEvaluationResult,
    generator: ReasonGenerator,
) -> ReasonResult:
    """
    Generate an explanation for an existing deterministic evaluation.

    The decision is never recalculated.
    """

    context = build_reason_context(
        facts=facts,
        evaluation=evaluation,
    )

    result = await generator.generate(
        context,
    )

    _validate_reason_result(
        evaluation=evaluation,
        result=result,
    )

    return result


# =============================================================================
# Application Service
# =============================================================================


class ReasonBuilder:
    """
    Application service around the ReasonGenerator port.

    The concrete generator is injected.

    Example:

        builder = ReasonBuilder(
            generator=TemplateReasonGenerator(),
        )

    Later:

        builder = ReasonBuilder(
            generator=LLMReasonGenerator(...),
        )

    Application orchestration does not change.
    """

    def __init__(
        self,
        generator: ReasonGenerator,
    ) -> None:
        self._generator = generator

    @property
    def generator(self) -> ReasonGenerator:
        """Return the configured reason-generation strategy."""

        return self._generator

    async def build(
        self,
        *,
        facts: ClinicalFacts,
        evaluation: CaseEvaluationResult,
    ) -> ReasonResult:
        """Generate the explanation."""

        return await build_reason(
            facts=facts,
            evaluation=evaluation,
            generator=self._generator,
        )