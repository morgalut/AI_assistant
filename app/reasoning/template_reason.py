"""
Deterministic reason-generation implementation.

This module converts an already-completed deterministic decision into a
short human-readable explanation.

Pipeline position:

    Rule Engine
        ↓
    CaseEvaluationResult
        ↓
    ReasonContext
        ↓
    TemplateReasonGenerator
        ↓
    ReasonResult

Important:

    This component DOES NOT make the authorization decision.

It may only explain:

    APPROVE
    MANUAL_REVIEW

using information that already exists in ReasonContext.

Unlike LLMReasonGenerator, this implementation:

- has no network dependency;
- has no model dependency;
- has no prompt;
- has no token cost;
- is deterministic;
- can always be used as a fallback.
"""

from __future__ import annotations

from app.domain.criteria import CriterionCode, CriterionState
from app.domain.decisions import DecisionCause, DecisionStatus
from app.reasoning.base import (
    ReasonContext,
    ReasonCriterion,
    ReasonResult,
)


# =============================================================================
# Constants
# =============================================================================


GENERATOR_NAME = "template"


# =============================================================================
# Criterion Helpers
# =============================================================================


def _criterion_label(
    criterion: CriterionCode,
) -> str:
    """
    Return a human-readable label for a deterministic criterion.

    These labels describe the assignment criteria only.

    They do not expose rule thresholds or internal implementation details.
    """

    labels = {
        CriterionCode.C1: "suspicious pulmonary finding",
        CriterionCode.C2: "recommendation for tissue sampling",
        CriterionCode.C3: "alignment of the requested procedure",
        CriterionCode.C4: "pre-procedure suitability",
    }

    return labels.get(
        criterion,
        str(criterion),
    )


def _failed_criteria(
    context: ReasonContext,
) -> tuple[ReasonCriterion, ...]:
    """Return criteria that explicitly failed."""

    return tuple(
        criterion
        for criterion in context.criteria
        if criterion.state == CriterionState.FAIL
    )


def _unknown_criteria(
    context: ReasonContext,
) -> tuple[ReasonCriterion, ...]:
    """Return criteria that could not be established."""

    return tuple(
        criterion
        for criterion in context.criteria
        if criterion.state == CriterionState.UNKNOWN
    )


# =============================================================================
# APPROVE
# =============================================================================


def _build_approve_reason(
    context: ReasonContext,
) -> str:
    """
    Build the deterministic explanation for APPROVE.

    We deliberately avoid reproducing numerical thresholds or internal rule
    implementation.

    The explanation communicates only that the required evidence was
    established and no material conflict blocked automatic approval.
    """

    return (
        "The submitted clinical evidence supports the requested procedure, "
        "including the documented pulmonary finding, recommendation for "
        "tissue sampling, procedure alignment, and available pre-procedure "
        "evaluation. No material case conflict prevents automatic approval."
    )


# =============================================================================
# MATERIAL CONFLICT
# =============================================================================


def _build_material_conflict_reason(
    context: ReasonContext,
) -> str:
    """
    Explain why automatic approval was prevented by case inconsistency.

    Detailed conflict information remains available through the evidence and
    consistency/audit output rather than being reconstructed here.
    """

    return (
        "The case requires manual review because a material inconsistency "
        "was identified across the submitted documentation. The conflicting "
        "case information must be reviewed before automatic approval can be "
        "completed."
    )


# =============================================================================
# FAILED CRITERIA
# =============================================================================


def _build_failed_criteria_reason(
    context: ReasonContext,
) -> str:
    """
    Explain MANUAL_REVIEW when one or more deterministic criteria failed.

    We use criterion labels instead of performing new medical interpretation.
    """

    failed = _failed_criteria(context)

    if not failed:
        return (
            "The case requires manual review because the available "
            "information does not satisfy all requirements for automatic "
            "approval."
        )

    labels = [
        _criterion_label(item.criterion)
        for item in failed
    ]

    if len(labels) == 1:
        return (
            "The case requires manual review because the criterion for "
            f"{labels[0]} was not satisfied by the validated evidence."
        )

    joined = ", ".join(labels[:-1])
    final = labels[-1]

    return (
        "The case requires manual review because the validated evidence "
        "did not satisfy the criteria for "
        f"{joined} and {final}."
    )


# =============================================================================
# UNKNOWN CRITERIA
# =============================================================================


def _build_unknown_criteria_reason(
    context: ReasonContext,
) -> str:
    """
    Explain MANUAL_REVIEW caused by insufficient or missing evidence.

    UNKNOWN must not be represented as FAIL.

    This distinction is important:

        FAIL
            = evidence exists and does not satisfy the criterion

        UNKNOWN
            = there is not enough validated evidence to determine it
    """

    unknown = _unknown_criteria(context)

    if not unknown:
        return (
            "The case requires manual review because sufficient validated "
            "evidence was not available to support automatic approval."
        )

    labels = [
        _criterion_label(item.criterion)
        for item in unknown
    ]

    if len(labels) == 1:
        return (
            "The case requires manual review because sufficient validated "
            f"evidence was not available to establish {labels[0]}."
        )

    joined = ", ".join(labels[:-1])
    final = labels[-1]

    return (
        "The case requires manual review because sufficient validated "
        "evidence was not available to establish "
        f"{joined} and {final}."
    )


# =============================================================================
# Generic Manual Review
# =============================================================================


def _build_generic_manual_review_reason(
    context: ReasonContext,
) -> str:
    """
    Safe fallback for a valid MANUAL_REVIEW state whose cause does not yet
    have a specialized template.

    This avoids inventing a reason.
    """

    return (
        "The case requires manual review because the validated case "
        "information does not support automatic approval."
    )


# =============================================================================
# Dispatcher
# =============================================================================


def _build_reason_text(
    context: ReasonContext,
) -> str:
    """
    Select a deterministic explanation based on the authoritative decision.

    DecisionCause is used only to select wording.

    It is NOT recalculated here.
    """

    if context.status == DecisionStatus.APPROVE:
        return _build_approve_reason(context)

    if context.cause == DecisionCause.MATERIAL_CONFLICT:
        return _build_material_conflict_reason(context)

    if context.cause == DecisionCause.CRITERION_FAILED:
        return _build_failed_criteria_reason(context)

    if context.cause == DecisionCause.INSUFFICIENT_EVIDENCE:
        return _build_unknown_criteria_reason(context)

    return _build_generic_manual_review_reason(context)


# =============================================================================
# Generator
# =============================================================================


class TemplateReasonGenerator:
    """
    Deterministic implementation of ReasonGenerator.

    Example:

        generator = TemplateReasonGenerator()

        result = await generator.generate(context)

    For identical ReasonContext input, this generator always returns the
    same ReasonResult.
    """

    async def generate(
        self,
        context: ReasonContext,
    ) -> ReasonResult:
        """
        Generate a deterministic explanation.

        case_id and status are copied directly from ReasonContext.

        They are never derived or modified by this implementation.
        """

        reason = _build_reason_text(context)

        return ReasonResult(
            case_id=context.case_id,
            status=context.status,
            reason=reason,
            generator=GENERATOR_NAME,
        )