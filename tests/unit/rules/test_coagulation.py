"""
Unit tests for deterministic coagulation assessment.

These tests verify the isolated rule:

    CoagulationFacts
        +
    CoagulationRuleConfig
        ↓
    evaluate_coagulation()
        ↓
    CoagulationAssessment

These tests intentionally do NOT test:

- C4 pulmonary-function logic;
- final authorization decisions;
- evidence/provenance;
- extraction;
- LLM behavior;
- API serialization.

The purpose is to establish one authoritative deterministic interpretation
of PT, INR, and PTT that can later be reused by both C4 and the API.
"""

from __future__ import annotations

import pytest

from app.domain.facts import (
    CoagulationFacts,
    CoagulationStatus,
)
from app.rules.coagulation import evaluate_coagulation
from app.rules.config import (
    CoagulationRuleConfig,
    NumericRangeConfig,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def config() -> CoagulationRuleConfig:
    """
    Build an isolated coagulation configuration.

    The exact values are test-local. The important behavior under test is
    comparison against configuration rather than hard-coded medical
    thresholds inside evaluate_coagulation().
    """

    return CoagulationRuleConfig(
        require_pt=True,
        require_inr=True,
        require_ptt=True,
        pt_seconds=NumericRangeConfig(
            min=11.0,
            max=13.5,
        ),
        inr=NumericRangeConfig(
            min=0.8,
            max=1.2,
        ),
        ptt_seconds=NumericRangeConfig(
            min=25.0,
            max=35.0,
        ),
    )


# =============================================================================
# Normal
# =============================================================================


def test_all_required_values_inside_ranges_are_normal(
    config: CoagulationRuleConfig,
) -> None:
    facts = CoagulationFacts(
        pt_seconds=12.1,
        inr=1.0,
        ptt_seconds=28.4,
    )

    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert result.status == CoagulationStatus.NORMAL
    assert result.missing == ()
    assert result.blockers == ()


# =============================================================================
# Inclusive Boundaries
# =============================================================================


@pytest.mark.parametrize(
    ("pt", "inr", "ptt"),
    [
        (11.0, 0.8, 25.0),
        (13.5, 1.2, 35.0),
    ],
)
def test_configured_range_boundaries_are_inclusive(
    config: CoagulationRuleConfig,
    pt: float,
    inr: float,
    ptt: float,
) -> None:
    """
    NumericRangeConfig.contains() defines inclusive ranges.

    The coagulation evaluator must preserve that configuration contract.
    """

    facts = CoagulationFacts(
        pt_seconds=pt,
        inr=inr,
        ptt_seconds=ptt,
    )

    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert result.status == CoagulationStatus.NORMAL
    assert result.blockers == ()


# =============================================================================
# Abnormal
# =============================================================================


@pytest.mark.parametrize(
    ("facts", "expected_signal"),
    [
        (
            CoagulationFacts(
                pt_seconds=14.0,
                inr=1.0,
                ptt_seconds=28.0,
            ),
            "PT 14.0s",
        ),
        (
            CoagulationFacts(
                pt_seconds=12.0,
                inr=2.8,
                ptt_seconds=28.0,
            ),
            "INR 2.8",
        ),
        (
            CoagulationFacts(
                pt_seconds=12.0,
                inr=1.0,
                ptt_seconds=40.0,
            ),
            "PTT 40.0s",
        ),
    ],
)
def test_any_out_of_range_value_is_abnormal(
    config: CoagulationRuleConfig,
    facts: CoagulationFacts,
    expected_signal: str,
) -> None:
    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert result.status == CoagulationStatus.ABNORMAL
    assert result.missing == ()
    assert len(result.blockers) == 1

    assert expected_signal in result.blockers[0]


def test_multiple_blockers_are_preserved(
    config: CoagulationRuleConfig,
) -> None:
    facts = CoagulationFacts(
        pt_seconds=15.0,
        inr=2.8,
        ptt_seconds=50.0,
    )

    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert result.status == CoagulationStatus.ABNORMAL
    assert len(result.blockers) == 3

    assert result.blockers[0].startswith("PT ")
    assert result.blockers[1].startswith("INR ")
    assert result.blockers[2].startswith("PTT ")


# =============================================================================
# Unknown
# =============================================================================


@pytest.mark.parametrize(
    ("facts", "expected_missing"),
    [
        (
            CoagulationFacts(
                pt_seconds=None,
                inr=1.0,
                ptt_seconds=28.0,
            ),
            ("PT",),
        ),
        (
            CoagulationFacts(
                pt_seconds=12.0,
                inr=None,
                ptt_seconds=28.0,
            ),
            ("INR",),
        ),
        (
            CoagulationFacts(
                pt_seconds=12.0,
                inr=1.0,
                ptt_seconds=None,
            ),
            ("PTT",),
        ),
    ],
)
def test_missing_required_value_is_unknown(
    config: CoagulationRuleConfig,
    facts: CoagulationFacts,
    expected_missing: tuple[str, ...],
) -> None:
    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert result.status == CoagulationStatus.UNKNOWN
    assert result.missing == expected_missing
    assert result.blockers == ()


def test_all_required_values_missing_is_unknown(
    config: CoagulationRuleConfig,
) -> None:
    result = evaluate_coagulation(
        facts=CoagulationFacts(),
        config=config,
    )

    assert result.status == CoagulationStatus.UNKNOWN

    assert result.missing == (
        "PT",
        "INR",
        "PTT",
    )

    assert result.blockers == ()


# =============================================================================
# Precedence
# =============================================================================


def test_explicit_blocker_has_priority_over_missing_required_value(
    config: CoagulationRuleConfig,
) -> None:
    """
    Critical safety invariant.

    Missing PT alone would produce UNKNOWN.

    But an explicitly abnormal INR already establishes a coagulation blocker,
    so the result must be ABNORMAL rather than UNKNOWN.
    """

    facts = CoagulationFacts(
        pt_seconds=None,
        inr=2.8,
        ptt_seconds=28.0,
    )

    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert result.status == CoagulationStatus.ABNORMAL

    # Preserve both pieces of diagnostic information.
    assert result.missing == ("PT",)

    assert len(result.blockers) == 1
    assert "INR 2.8" in result.blockers[0]


# =============================================================================
# Optional Measurements
# =============================================================================


def test_missing_optional_measurements_do_not_make_result_unknown() -> None:
    """
    Requirement flags belong to configuration.

    The evaluator must not silently treat PT/INR/PTT as universally required.
    """

    config = CoagulationRuleConfig(
        require_pt=False,
        require_inr=True,
        require_ptt=False,
        pt_seconds=NumericRangeConfig(
            min=11.0,
            max=13.5,
        ),
        inr=NumericRangeConfig(
            min=0.8,
            max=1.2,
        ),
        ptt_seconds=NumericRangeConfig(
            min=25.0,
            max=35.0,
        ),
    )

    facts = CoagulationFacts(
        pt_seconds=None,
        inr=1.0,
        ptt_seconds=None,
    )

    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert result.status == CoagulationStatus.NORMAL
    assert result.missing == ()
    assert result.blockers == ()


def test_available_optional_measurement_can_still_be_abnormal() -> None:
    """
    Optional means "absence is allowed".

    It must NOT mean "ignore the measurement when it is actually present".

    If optional PT is supplied and violates its configured range, the explicit
    abnormal measurement remains a blocker.
    """

    config = CoagulationRuleConfig(
        require_pt=False,
        require_inr=True,
        require_ptt=False,
        pt_seconds=NumericRangeConfig(
            min=11.0,
            max=13.5,
        ),
        inr=NumericRangeConfig(
            min=0.8,
            max=1.2,
        ),
        ptt_seconds=NumericRangeConfig(
            min=25.0,
            max=35.0,
        ),
    )

    facts = CoagulationFacts(
        pt_seconds=20.0,
        inr=1.0,
        ptt_seconds=None,
    )

    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert result.status == CoagulationStatus.ABNORMAL
    assert result.missing == ()

    assert len(result.blockers) == 1
    assert result.blockers[0].startswith("PT ")


# =============================================================================
# Determinism / Immutability
# =============================================================================


def test_same_input_produces_same_assessment(
    config: CoagulationRuleConfig,
) -> None:
    facts = CoagulationFacts(
        pt_seconds=12.1,
        inr=1.0,
        ptt_seconds=28.4,
    )

    first = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    second = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    assert first == second


def test_assessment_is_immutable(
    config: CoagulationRuleConfig,
) -> None:
    facts = CoagulationFacts(
        pt_seconds=12.1,
        inr=1.0,
        ptt_seconds=28.4,
    )

    result = evaluate_coagulation(
        facts=facts,
        config=config,
    )

    with pytest.raises(
        (TypeError, ValueError),
    ):
        result.status = CoagulationStatus.ABNORMAL