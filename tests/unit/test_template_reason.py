"""
Unit tests for app.reasoning.template_reason.

The TemplateReasonGenerator is a deterministic formatter.

It receives an already-completed decision and produces explanatory text.

These tests deliberately do NOT involve:

- PDF parsing;
- document extraction;
- LLM providers;
- rule evaluation;
- FastAPI;
- external services.

Critical invariant:

    reason generation must never change the deterministic decision.
"""

from __future__ import annotations

import pytest

from app.domain.criteria import (
    CriterionCode,
    CriterionState,
)
from app.domain.decisions import (
    DecisionCause,
    DecisionStatus,
)
from app.reasoning.base import (
    ReasonContext,
    ReasonGenerator,
)
from app.reasoning.template_reason import (
    GENERATOR_NAME,
    TemplateReasonGenerator,
)
from tests.fixtures.golden_case.models import (
    GOLDEN_CASE_ID,
    make_failed_reason_criteria,
    make_golden_facts,
    make_passing_reason_criteria,
    make_unknown_reason_criteria,
)


# =============================================================================
# Context Factory
# =============================================================================


def make_context(
    *,
    status: DecisionStatus,
    cause: DecisionCause,
    criteria=None,
) -> ReasonContext:
    """
    Construct a ReasonContext from canonical golden-case data.

    The helper keeps individual tests focused only on the variable being
    tested:

        status
        cause
        criterion state
    """

    if criteria is None:
        criteria = make_passing_reason_criteria()

    return ReasonContext(
        case_id=GOLDEN_CASE_ID,
        status=status,
        cause=cause,
        facts=make_golden_facts(),
        criteria=criteria,
    )


# =============================================================================
# Contract
# =============================================================================


def test_template_generator_implements_reason_generator_protocol() -> None:
    """
    TemplateReasonGenerator must satisfy the application port.

    This proves the application layer can depend on ReasonGenerator rather
    than the concrete template implementation.
    """

    generator = TemplateReasonGenerator()

    assert isinstance(
        generator,
        ReasonGenerator,
    )


# =============================================================================
# APPROVE
# =============================================================================


@pytest.mark.asyncio
async def test_approve_generates_approval_reason() -> None:
    """
    Golden case:

        C1 = PASS
        C2 = PASS
        C3 = PASS
        C4 = PASS

        decision = APPROVE

    The generator should explain the existing decision.
    """

    context = make_context(
        status=DecisionStatus.APPROVE,
        cause=DecisionCause.ALL_CRITERIA_PASSED,
    )

    generator = TemplateReasonGenerator()

    result = await generator.generate(context)

    assert result.case_id == GOLDEN_CASE_ID

    assert result.status == DecisionStatus.APPROVE

    assert result.generator == GENERATOR_NAME

    assert result.reason

    assert "supports the requested procedure" in result.reason.lower()

    assert "manual review" not in result.reason.lower()


# =============================================================================
# Decision Preservation
# =============================================================================


@pytest.mark.asyncio
async def test_approve_status_is_preserved() -> None:
    """
    The reason generator receives APPROVE.

    It must return APPROVE.

    It does not calculate a new status.
    """

    context = make_context(
        status=DecisionStatus.APPROVE,
        cause=DecisionCause.ALL_CRITERIA_PASSED,
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    assert result.status == context.status


@pytest.mark.asyncio
async def test_manual_review_status_is_preserved() -> None:
    """
    The same invariant applies to MANUAL_REVIEW.
    """

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.CRITERION_FAILED,
        criteria=make_failed_reason_criteria(
            CriterionCode.C1
        ),
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    assert result.status == context.status

    assert (
        result.status
        == DecisionStatus.MANUAL_REVIEW
    )


# =============================================================================
# Material Conflict
# =============================================================================


@pytest.mark.asyncio
async def test_material_conflict_generates_manual_review_reason() -> None:
    """
    A material consistency conflict should be explained as a consistency
    problem.

    The reason generator does not need to reinterpret the conflict itself.
    """

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.MATERIAL_CONFLICT,
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    assert (
        result.status
        == DecisionStatus.MANUAL_REVIEW
    )

    assert "manual review" in result.reason.lower()

    assert "material inconsistency" in result.reason.lower()


# =============================================================================
# Failed Criterion
# =============================================================================


@pytest.mark.asyncio
async def test_failed_c1_is_described_without_recalculating_it() -> None:
    """
    C1 is already FAIL before the reason generator executes.

    The template may describe that result but must not evaluate the nodule
    itself.
    """

    criteria = make_failed_reason_criteria(
        CriterionCode.C1
    )

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.CRITERION_FAILED,
        criteria=criteria,
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    assert "manual review" in result.reason.lower()

    assert (
        "suspicious pulmonary finding"
        in result.reason.lower()
    )


@pytest.mark.asyncio
async def test_failed_c4_is_described() -> None:
    """
    Verify that another failed criterion produces the corresponding
    deterministic label.
    """

    criteria = make_failed_reason_criteria(
        CriterionCode.C4
    )

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.CRITERION_FAILED,
        criteria=criteria,
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    assert "manual review" in result.reason.lower()

    assert (
        "pre-procedure suitability"
        in result.reason.lower()
    )


# =============================================================================
# Multiple Failed Criteria
# =============================================================================


@pytest.mark.asyncio
async def test_multiple_failed_criteria_are_described() -> None:
    """
    Verify that multiple failures can be summarized without introducing
    new medical reasoning.
    """

    criteria = list(
        make_passing_reason_criteria()
    )

    criteria[0] = criteria[0].model_copy(
        update={
            "state": CriterionState.FAIL,
            "reason": "C1 failed.",
        }
    )

    criteria[2] = criteria[2].model_copy(
        update={
            "state": CriterionState.FAIL,
            "reason": "C3 failed.",
        }
    )

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.CRITERION_FAILED,
        criteria=tuple(criteria),
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    reason = result.reason.lower()

    assert "manual review" in reason

    assert "suspicious pulmonary finding" in reason

    assert "alignment of the requested procedure" in reason


# =============================================================================
# UNKNOWN
# =============================================================================


@pytest.mark.asyncio
async def test_unknown_criterion_is_not_described_as_failure() -> None:
    """
    UNKNOWN is semantically different from FAIL.

    UNKNOWN:
        insufficient evidence

    FAIL:
        evidence exists and does not satisfy the rule

    The explanation must preserve that distinction.
    """

    criteria = make_unknown_reason_criteria(
        CriterionCode.C4
    )

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.INSUFFICIENT_EVIDENCE,
        criteria=criteria,
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    reason = result.reason.lower()

    assert "manual review" in reason

    assert "sufficient validated evidence" in reason

    assert "pre-procedure suitability" in reason

    assert "was not satisfied" not in reason


# =============================================================================
# Multiple UNKNOWN Criteria
# =============================================================================


@pytest.mark.asyncio
async def test_multiple_unknown_criteria_are_described() -> None:
    criteria = list(
        make_passing_reason_criteria()
    )

    criteria[1] = criteria[1].model_copy(
        update={
            "state": CriterionState.UNKNOWN,
            "reason": "C2 could not be established.",
        }
    )

    criteria[3] = criteria[3].model_copy(
        update={
            "state": CriterionState.UNKNOWN,
            "reason": "C4 could not be established.",
        }
    )

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.INSUFFICIENT_EVIDENCE,
        criteria=tuple(criteria),
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    reason = result.reason.lower()

    assert "recommendation for tissue sampling" in reason

    assert "pre-procedure suitability" in reason


# =============================================================================
# Case Identity
# =============================================================================


@pytest.mark.asyncio
async def test_case_id_is_copied_from_context() -> None:
    """
    The reason generator must not manufacture or replace case identity.
    """

    context = make_context(
        status=DecisionStatus.APPROVE,
        cause=DecisionCause.ALL_CRITERIA_PASSED,
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    assert result.case_id == context.case_id


# =============================================================================
# Generator Identity
# =============================================================================


@pytest.mark.asyncio
async def test_generator_name_is_template() -> None:
    context = make_context(
        status=DecisionStatus.APPROVE,
        cause=DecisionCause.ALL_CRITERIA_PASSED,
    )

    result = await TemplateReasonGenerator().generate(
        context
    )

    assert result.generator == "template"

    assert result.generator == GENERATOR_NAME


# =============================================================================
# Determinism
# =============================================================================


@pytest.mark.asyncio
async def test_same_context_produces_same_result() -> None:
    """
    TemplateReasonGenerator must be completely deterministic.

    Same input:
        ReasonContext

    must produce:

        same ReasonResult
    """

    context = make_context(
        status=DecisionStatus.APPROVE,
        cause=DecisionCause.ALL_CRITERIA_PASSED,
    )

    generator = TemplateReasonGenerator()

    first = await generator.generate(context)

    second = await generator.generate(context)

    assert first == second

    assert (
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
    )


# =============================================================================
# No Mutation
# =============================================================================


@pytest.mark.asyncio
async def test_generator_does_not_mutate_context() -> None:
    """
    ReasonContext is immutable, but we also explicitly verify that running
    the generator leaves it unchanged.
    """

    context = make_context(
        status=DecisionStatus.APPROVE,
        cause=DecisionCause.ALL_CRITERIA_PASSED,
    )

    before = context.model_dump(
        mode="json"
    )

    await TemplateReasonGenerator().generate(
        context
    )

    after = context.model_dump(
        mode="json"
    )

    assert before == after