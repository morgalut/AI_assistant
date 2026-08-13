"""
Domain models for Prior Authorization approval criteria.

The current assignment defines four approval criteria:

    C1 — Suspicious pulmonary nodule requiring investigation.
    C2 — Medical recommendation for tissue sampling.
    C3 — Requested procedure matches the findings and patient condition.
    C4 — Pre-procedure evaluation identifies no clear contraindication.

This module defines the RESULT of evaluating those criteria.

It does NOT implement the clinical rules themselves.

Rule implementation belongs in:

    app/rules/approval.py

Threshold configuration belongs in:

    app/rules/config.py
    config/rules.yaml

Architectural flow:

    ClinicalFacts
         +
    EvidenceCollection
         ↓
    Rule Engine
         ↓
    CriterionResult
         ↓
    CriteriaResult
         ↓
    Decision Engine

Important:

    UNKNOWN is a first-class state.

Missing or insufficient evidence must never silently become PASS or FAIL.
"""

from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Criterion Identifier
# ---------------------------------------------------------------------------


class CriterionCode(str, Enum):
    """
    Stable identifiers for the four approval criteria.

    These codes should remain stable because they can appear in:

    - API responses;
    - audit traces;
    - tests;
    - logs;
    - rule versions;
    - human-review interfaces.
    """

    C1 = "C1"
    C2 = "C2"
    C3 = "C3"
    C4 = "C4"


# ---------------------------------------------------------------------------
# Criterion State
# ---------------------------------------------------------------------------


class CriterionState(str, Enum):
    """
    Result of evaluating one approval criterion.

    PASS
        Available validated evidence satisfies the criterion.

    FAIL
        Available validated evidence establishes that the criterion
        is not satisfied.

    UNKNOWN
        There is not enough reliable evidence to determine whether
        the criterion passes or fails.

    UNKNOWN is deliberately different from FAIL.

    Example:

        FEV1 = 45
            → potentially FAIL depending on configured policy.

        FEV1 = None
            → UNKNOWN.

    Both ultimately prevent automatic approval, but for different reasons.
    """

    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# Criterion Result
# ---------------------------------------------------------------------------


class CriterionResult(BaseModel):
    """
    Result of evaluating one approval criterion.

    Example:

        {
            "criterion": "C1",
            "state": "PASS",
            "evidence_ids": [
                "ct.lung_rads",
                "ct.nodule_size",
                "clinical.pet_suv"
            ],
            "reason": "Suspicious pulmonary nodule is documented."
        }

    evidence_ids reference EvidenceFact objects from EvidenceCollection.

    This allows:

        Criterion
            ↓
        Evidence ID
            ↓
        EvidenceFact
            ↓
        SourceReference
            ↓
        Document / Page
    """

    criterion: CriterionCode = Field(
        ...,
        description="Stable criterion identifier.",
    )

    state: CriterionState = Field(
        ...,
        description="PASS, FAIL, or UNKNOWN.",
    )

    evidence_ids: list[str] = Field(
        default_factory=list,
        description=(
            "EvidenceFact identifiers used while evaluating this criterion."
        ),
    )

    reason: str = Field(
        ...,
        min_length=1,
        description=(
            "Short deterministic explanation of why the criterion received "
            "its current state."
        ),
    )


# ---------------------------------------------------------------------------
# Complete Criteria Result
# ---------------------------------------------------------------------------


class CriteriaResult(BaseModel):
    """
    Complete evaluation result for C1-C4.

    Each criterion is explicit rather than represented as an arbitrary list.

    This makes it impossible to accidentally produce a result where C3,
    for example, is simply missing.
    """

    c1: CriterionResult
    c2: CriterionResult
    c3: CriterionResult
    c4: CriterionResult

    def all(self) -> tuple[
        CriterionResult,
        CriterionResult,
        CriterionResult,
        CriterionResult,
    ]:
        """
        Return all criteria in deterministic C1-C4 order.
        """

        return (
            self.c1,
            self.c2,
            self.c3,
            self.c4,
        )

    @property
    def all_passed(self) -> bool:
        """
        Return True only when every criterion explicitly PASSes.

        UNKNOWN never counts as PASS.
        """

        return all(
            result.state == CriterionState.PASS
            for result in self.all()
        )

    @property
    def has_failure(self) -> bool:
        """
        Return True when at least one criterion explicitly FAILs.
        """

        return any(
            result.state == CriterionState.FAIL
            for result in self.all()
        )

    @property
    def has_unknown(self) -> bool:
        """
        Return True when at least one criterion cannot be determined.
        """

        return any(
            result.state == CriterionState.UNKNOWN
            for result in self.all()
        )

    @property
    def failed_criteria(self) -> list[CriterionCode]:
        """
        Return identifiers of explicitly failed criteria.
        """

        return [
            result.criterion
            for result in self.all()
            if result.state == CriterionState.FAIL
        ]

    @property
    def unknown_criteria(self) -> list[CriterionCode]:
        """
        Return identifiers of criteria lacking sufficient evidence.
        """

        return [
            result.criterion
            for result in self.all()
            if result.state == CriterionState.UNKNOWN
        ]