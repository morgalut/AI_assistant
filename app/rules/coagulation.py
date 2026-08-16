"""
Deterministic coagulation assessment.

This module evaluates normalized coagulation measurements against the active
rule configuration.

Responsibilities:

    CoagulationFacts
        +
    CoagulationRuleConfig
        ↓
    evaluate_coagulation()
        ↓
    CoagulationAssessment

The assessment is reusable by:

    - C4 pre-procedure suitability;
    - application-level evaluation output;
    - API response mapping;
    - audit/debugging.

This module MUST remain deterministic.

It must NOT:

    - call an LLM;
    - parse laboratory reports;
    - infer missing measurements;
    - depend on FastAPI;
    - generate authorization decisions;
    - mutate ClinicalFacts;
    - mutate rule configuration.

Important distinction:

    CoagulationAssessment != authorization decision

NORMAL means only that all required coagulation measurements are available
and satisfy the configured coagulation ranges.

It does NOT mean that C4 passes, because C4 also evaluates pulmonary-function
requirements.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.domain.facts import (
    CoagulationFacts,
    CoagulationStatus,
)
from app.rules.config import CoagulationRuleConfig


# =============================================================================
# Assessment Model
# =============================================================================


class CoagulationAssessment(BaseModel):
    """
    Deterministic interpretation of coagulation measurements.

    status:

        NORMAL
            All required measurements are present and every available
            measurement satisfies its configured range.

        ABNORMAL
            At least one available measurement violates its configured range.

        UNKNOWN
            No explicit abnormal measurement exists, but one or more required
            measurements are missing.

    blockers contains human-readable descriptions of measurements outside
    their configured ranges.

    missing contains names of required measurements that were unavailable.

    The model is immutable so the assessment remains an auditable snapshot.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    status: CoagulationStatus

    missing: tuple[str, ...] = Field(
        default_factory=tuple,
    )

    blockers: tuple[str, ...] = Field(
        default_factory=tuple,
    )


# =============================================================================
# Internal Helpers
# =============================================================================


def _range_description(
    minimum: float,
    maximum: float,
    *,
    unit: str = "",
) -> str:
    """Build a stable human-readable configured range."""

    suffix = unit if unit else ""

    return (
        f"{minimum}-{maximum}{suffix}"
    )


# =============================================================================
# Evaluation
# =============================================================================


def evaluate_coagulation(
    *,
    facts: CoagulationFacts,
    config: CoagulationRuleConfig,
) -> CoagulationAssessment:
    """
    Evaluate coagulation measurements deterministically.

    Evaluation precedence:

        1. Explicit out-of-range measurement
               -> ABNORMAL

        2. Otherwise, missing required measurement
               -> UNKNOWN

        3. Otherwise
               -> NORMAL

    Blockers intentionally take precedence over missing information.

    Example:

        PT  = None
        INR = 2.8
        PTT = 28.0

    If PT is required and INR is outside the configured range:

        status = ABNORMAL

    rather than UNKNOWN, because an explicit blocker is already established.

    `config` is expected to expose the existing C4 coagulation contract:

        require_pt
        require_inr
        require_ptt

        pt_seconds
        inr
        ptt_seconds

    where each configured range exposes:

        min
        max
        contains(value)

    We intentionally reuse that existing configuration contract rather than
    defining a second set of coagulation thresholds.
    """

    missing: list[str] = []
    blockers: list[str] = []

    # =========================================================================
    # PT
    # =========================================================================

    pt = facts.pt_seconds

    if pt is None:
        if config.require_pt:
            missing.append("PT")

    elif not config.pt_seconds.contains(pt):
        blockers.append(
            (
                f"PT {pt}s is outside the configured range "
                f"{_range_description(
                    config.pt_seconds.min,
                    config.pt_seconds.max,
                    unit='s',
                )}"
            )
        )

    # =========================================================================
    # INR
    # =========================================================================

    inr = facts.inr

    if inr is None:
        if config.require_inr:
            missing.append("INR")

    elif not config.inr.contains(inr):
        blockers.append(
            (
                f"INR {inr} is outside the configured range "
                f"{_range_description(
                    config.inr.min,
                    config.inr.max,
                )}"
            )
        )

    # =========================================================================
    # PTT
    # =========================================================================

    ptt = facts.ptt_seconds

    if ptt is None:
        if config.require_ptt:
            missing.append("PTT")

    elif not config.ptt_seconds.contains(ptt):
        blockers.append(
            (
                f"PTT {ptt}s is outside the configured range "
                f"{_range_description(
                    config.ptt_seconds.min,
                    config.ptt_seconds.max,
                    unit='s',
                )}"
            )
        )

    # =========================================================================
    # Explicit blockers have priority
    # =========================================================================

    if blockers:
        return CoagulationAssessment(
            status=CoagulationStatus.ABNORMAL,
            missing=tuple(missing),
            blockers=tuple(blockers),
        )

    # =========================================================================
    # Missing required evidence
    # =========================================================================

    if missing:
        return CoagulationAssessment(
            status=CoagulationStatus.UNKNOWN,
            missing=tuple(missing),
            blockers=(),
        )

    # =========================================================================
    # No configured blocker
    # =========================================================================

    return CoagulationAssessment(
        status=CoagulationStatus.NORMAL,
        missing=(),
        blockers=(),
    )