"""
Application service for deterministic Prior Authorization case evaluation.

This module orchestrates the already validated deterministic components:

    ClinicalFacts
        +
    EvidenceCollection
        +
    ConsistencyResult
        +
    RuleConfig
        ↓
    evaluate_approval()
        ↓
    DecisionResult
        ↓
    CaseEvaluationResult

This layer does NOT:

- parse PDFs;
- call an LLM;
- perform document extraction;
- generate the final natural-language reason;
- load configuration from disk;
- expose HTTP endpoints.

The application layer coordinates domain/rule services.
The rule engine remains the only authority that determines:

    APPROVE
    MANUAL_REVIEW
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.domain.case import ConsistencyResult
from app.domain.criteria import CriteriaResult
from app.domain.decisions import (
    DecisionCause,
    DecisionStatus,
)
from app.domain.evidence import EvidenceCollection
from app.domain.facts import ClinicalFacts
from app.rules.approval import evaluate_approval
from app.rules.coagulation import (
    CoagulationAssessment,
    evaluate_coagulation,
)
from app.rules.config import RuleConfig


# =============================================================================
# Application Result
# =============================================================================


class CaseEvaluationResult(BaseModel):
    """
    Deterministic result returned by the application evaluation stage.

    This is not yet the final public API response.

    Later layers may add:

        reason
        trace_id
        warnings
        timings
        audit metadata

    without modifying the decision.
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

    criteria: CriteriaResult

    consistency: ConsistencyResult

    evidence: EvidenceCollection

    coagulation: CoagulationAssessment | None = Field(
        default=None,
        description=(
            "Deterministic coagulation assessment produced from the same "
            "configured ranges used by criterion C4."
        ),
    )

    rule_version: str = Field(
        ...,
        min_length=1,
        description=(
            "Deterministic rule-set identifier/version used "
            "for this evaluation."
        ),
    )


# =============================================================================
# Application Invariants
# =============================================================================


def _validate_case_ids(
    *,
    case_id: str,
    evidence: EvidenceCollection,
) -> None:
    """
    Prevent evidence belonging to another case from entering evaluation.

    Example:

        requested case:
            PA-001

        evidence:
            PA-999

    This must fail explicitly rather than risk cross-case contamination.
    """

    if evidence.case_id != case_id:
        raise ValueError(
            "Evidence case_id does not match evaluation case_id: "
            f"{evidence.case_id!r} != {case_id!r}"
        )


# =============================================================================
# Evaluation
# =============================================================================


def evaluate_case(
    *,
    case_id: str,
    facts: ClinicalFacts,
    evidence: EvidenceCollection,
    consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> CaseEvaluationResult:
    """
    Evaluate one normalized Prior Authorization case.

    Execution:

        validate application invariants
                ↓
        evaluate_approval()
                ↓
        DecisionResult
                ↓
        CaseEvaluationResult

    Important:

        status and cause are copied from DecisionResult.

    This function does not independently interpret C1-C4.
    """

    _validate_case_ids(
        case_id=case_id,
        evidence=evidence,
    )

    coagulation = evaluate_coagulation(
        facts=facts.coagulation,
        config=(
            rule_config
            .criteria
            .c4_preprocedure_suitability
            .coagulation
        ),
    )

    decision = evaluate_approval(
        facts=facts,
        evidence=evidence,
        consistency=consistency,
        config=rule_config,
    )

    return CaseEvaluationResult(
        case_id=case_id,
        status=decision.status,
        cause=decision.cause,
        criteria=decision.criteria,
        consistency=consistency,
        evidence=evidence,
        coagulation=coagulation,
        rule_version=decision.rule_version,
    )


# =============================================================================
# Service Object
# =============================================================================


class CaseEvaluator:
    """
    Stateful wrapper containing immutable rule configuration.

    Configuration is injected from the composition root.

    Example:

        config = load_rule_config()

        evaluator = CaseEvaluator(
            rule_config=config,
        )

        result = evaluator.evaluate(...)
    """

    def __init__(
        self,
        rule_config: RuleConfig,
    ) -> None:
        self._rule_config = rule_config

    @property
    def rule_config(self) -> RuleConfig:
        """Expose current immutable rule configuration."""

        return self._rule_config

    def evaluate(
        self,
        *,
        case_id: str,
        facts: ClinicalFacts,
        evidence: EvidenceCollection,
        consistency: ConsistencyResult,
    ) -> CaseEvaluationResult:
        """
        Evaluate one case using the injected deterministic rules.
        """

        return evaluate_case(
            case_id=case_id,
            facts=facts,
            evidence=evidence,
            consistency=consistency,
            rule_config=self._rule_config,
        )