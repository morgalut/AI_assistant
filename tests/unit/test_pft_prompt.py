"""
Unit tests for the Pulmonary Function Test extraction prompt.

These tests protect the architectural boundary:

    PFT document
        ↓
    LLM extraction
        ↓
    FEV1 / DLCO / explicit procedure tolerance
        ↓
    ClinicalFacts
        ↓
    Evidence
        ↓
    deterministic C4
        ↓
    Decision

The extraction prompt may extract facts explicitly documented by the
Pulmonary Function Test report.

It must NOT:

- infer procedure tolerance from numeric measurements;
- apply FEV1 or DLCO thresholds;
- calculate postoperative pulmonary-function measurements;
- evaluate C1-C4;
- determine procedure suitability;
- determine medical necessity;
- make an authorization decision;
- import facts from another document.

These tests do not call an LLM provider.

They test the prompt contract itself.
"""

from __future__ import annotations

import pytest

from app.extraction.prompts.base import ExtractionPrompt
from app.extraction.prompts.pft import (
    PFT_EXTRACTION_PROMPT,
    PFT_PROMPT_VERSION,
    PFT_SYSTEM_PROMPT,
    PFT_USER_TEMPLATE,
)


# =============================================================================
# Sample Documents
# =============================================================================


SAMPLE_PFT_TEXT = """
PULMONARY FUNCTION TESTS

Patient: Margaret A. Johnson
MRN: 847291

FEV1: 62% predicted
DLCO: 58% predicted

Interpretation:
Pulmonary function is adequate for the planned bronchoscopic procedure.
""".strip()


NUMERIC_ONLY_PFT_TEXT = """
PULMONARY FUNCTION TESTS

FEV1: 62% predicted
DLCO: 58% predicted
""".strip()


PARTIAL_PFT_TEXT = """
PULMONARY FUNCTION TESTS

FEV1: 62% predicted
""".strip()


EXPLICIT_TOLERANCE_TEXT = """
PULMONARY FUNCTION TESTS

FEV1: 62% predicted
DLCO: 58% predicted

Interpretation:
Patient is expected to tolerate the planned bronchoscopic procedure.
""".strip()


EXPLICIT_NON_TOLERANCE_TEXT = """
PULMONARY FUNCTION TESTS

FEV1: 31% predicted
DLCO: 29% predicted

Interpretation:
Patient is not expected to tolerate the planned bronchoscopic procedure.
""".strip()


ABSOLUTE_AND_PERCENT_TEXT = """
PULMONARY FUNCTION TESTS

FEV1 measured: 1.84 L
FEV1 predicted: 2.97 L
FEV1: 62% predicted

DLCO measured: 12.6
DLCO predicted: 21.7
DLCO: 58% predicted
""".strip()


CROSS_DOCUMENT_STYLE_TEXT = """
PULMONARY FUNCTION TESTS

FEV1: 62% predicted
DLCO: 58% predicted

Clinical history elsewhere in the case mentions:
right upper lobe pulmonary nodule.
""".strip()


# =============================================================================
# Prompt Object
# =============================================================================


def test_pft_prompt_is_extraction_prompt() -> None:
    """
    The PFT prompt must satisfy the common extraction-prompt contract.
    """

    assert isinstance(
        PFT_EXTRACTION_PROMPT,
        ExtractionPrompt,
    )


def test_pft_prompt_uses_expected_version() -> None:
    assert PFT_PROMPT_VERSION == "1"

    assert (
        PFT_EXTRACTION_PROMPT.version
        == PFT_PROMPT_VERSION
    )


def test_pft_prompt_uses_declared_system_prompt() -> None:
    assert (
        PFT_EXTRACTION_PROMPT.system
        == PFT_SYSTEM_PROMPT
    )


def test_pft_prompt_uses_declared_user_template() -> None:
    assert (
        PFT_EXTRACTION_PROMPT.user_template
        == PFT_USER_TEMPLATE
    )


def test_pft_prompt_is_frozen() -> None:
    """
    Prompt definitions are immutable configuration.
    """

    with pytest.raises(Exception):
        PFT_EXTRACTION_PROMPT.version = "999"  # type: ignore[misc]


# =============================================================================
# Template Contract
# =============================================================================


def test_user_template_contains_exactly_one_document_placeholder() -> None:
    assert (
        PFT_USER_TEMPLATE.count(
            "{document_text}"
        )
        == 1
    )


def test_render_includes_document_text() -> None:
    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_PFT_TEXT,
    )

    assert SAMPLE_PFT_TEXT in rendered


def test_render_rejects_empty_document() -> None:
    with pytest.raises(
        ValueError,
        match="document_text must not be empty",
    ):
        PFT_EXTRACTION_PROMPT.render(
            document_text="",
        )


@pytest.mark.parametrize(
    "document_text",
    [
        " ",
        "   ",
        "\n",
        "\n\n",
        "\t",
        " \n \t ",
    ],
)
def test_render_rejects_whitespace_only_document(
    document_text: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="document_text must not be empty",
    ):
        PFT_EXTRACTION_PROMPT.render(
            document_text=document_text,
        )


def test_same_document_renders_deterministically() -> None:
    first = PFT_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_PFT_TEXT,
    )

    second = PFT_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_PFT_TEXT,
    )

    assert first == second


# =============================================================================
# FEV1 Extraction
# =============================================================================


def test_prompt_identifies_fev1_as_supported_fact() -> None:
    assert "FEV1" in PFT_SYSTEM_PROMPT


def test_prompt_identifies_fev1_percent_predicted() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "fev1 percent predicted" in lowered


def test_render_preserves_fev1_value() -> None:
    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_PFT_TEXT,
    )

    assert "FEV1: 62% predicted" in rendered


def test_prompt_forbids_inferring_fev1_percent_predicted() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not infer fev1 percent predicted"
        in lowered
    )


def test_prompt_forbids_estimating_fev1_percent_predicted() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not estimate fev1 percent predicted"
        in lowered
    )


def test_prompt_forbids_calculating_missing_fev1() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not calculate missing fev1" in lowered


def test_prompt_forbids_converting_absolute_fev1_to_percent() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not convert an absolute fev1 value "
        "into fev1 percent predicted"
        in lowered
    )


# =============================================================================
# DLCO Extraction
# =============================================================================


def test_prompt_identifies_dlco_as_supported_fact() -> None:
    assert "DLCO" in PFT_SYSTEM_PROMPT


def test_prompt_identifies_dlco_percent_predicted() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "dlco percent predicted" in lowered


def test_render_preserves_dlco_value() -> None:
    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_PFT_TEXT,
    )

    assert "DLCO: 58% predicted" in rendered


def test_prompt_forbids_inferring_dlco_percent_predicted() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not infer dlco percent predicted"
        in lowered
    )


def test_prompt_forbids_estimating_dlco_percent_predicted() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not estimate dlco percent predicted"
        in lowered
    )


def test_prompt_forbids_calculating_missing_dlco() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not calculate missing dlco" in lowered


# =============================================================================
# Numeric Preservation
# =============================================================================


def test_render_preserves_both_percent_predicted_values() -> None:
    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=NUMERIC_ONLY_PFT_TEXT,
    )

    assert "62% predicted" in rendered
    assert "58% predicted" in rendered


def test_render_does_not_round_values() -> None:
    source = """
PULMONARY FUNCTION TESTS

FEV1: 62.37% predicted
DLCO: 58.46% predicted
""".strip()

    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert "62.37" in rendered
    assert "58.46" in rendered


def test_render_preserves_absolute_and_percentage_values() -> None:
    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=ABSOLUTE_AND_PERCENT_TEXT,
    )

    assert "1.84 L" in rendered
    assert "2.97 L" in rendered
    assert "62% predicted" in rendered

    assert "12.6" in rendered
    assert "21.7" in rendered
    assert "58% predicted" in rendered


def test_prompt_forbids_reconstructing_missing_percentages() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not reconstruct missing percentages" in lowered


# =============================================================================
# Missing Information
# =============================================================================


def test_prompt_requires_missing_information_to_remain_missing() -> None:
    lowered = (
        PFT_SYSTEM_PROMPT
        + "\n"
        + PFT_USER_TEMPLATE
    ).lower()

    assert "missing information must remain missing" in lowered


def test_prompt_does_not_convert_missing_to_zero() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "zero" in lowered
    assert "missing" in lowered


def test_partial_source_is_preserved_without_fabricated_dlco() -> None:
    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=PARTIAL_PFT_TEXT,
    )

    assert "FEV1: 62% predicted" in rendered

    # DLCO may appear in instructions because it is a supported field,
    # but a fabricated source value must never appear.
    assert "DLCO: 0" not in rendered
    assert "DLCO: 0.0" not in rendered


# =============================================================================
# Procedure-Tolerance Boundary
# =============================================================================


def test_prompt_supports_explicit_procedure_tolerance() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "procedure tolerance" in lowered


def test_explicit_tolerance_statement_is_preserved() -> None:
    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=EXPLICIT_TOLERANCE_TEXT,
    )

    assert (
        "Patient is expected to tolerate "
        "the planned bronchoscopic procedure."
        in rendered
    )


def test_explicit_non_tolerance_statement_is_preserved() -> None:
    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=EXPLICIT_NON_TOLERANCE_TEXT,
    )

    assert (
        "Patient is not expected to tolerate "
        "the planned bronchoscopic procedure."
        in rendered
    )


def test_prompt_forbids_inferring_tolerance_from_fev1() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not infer procedure tolerance" in lowered
    assert "fev1" in lowered


def test_prompt_forbids_inferring_tolerance_from_dlco() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not infer procedure tolerance" in lowered
    assert "dlco" in lowered


def test_prompt_requires_explicit_documentation_for_tolerance() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "procedure tolerance may be extracted only when"
        in lowered
    )

    assert "explicitly" in lowered


def test_numeric_values_alone_do_not_establish_tolerance() -> None:
    """
    This is one of the most important PFT extraction invariants.

    Numeric measurements are source facts.

    Procedure tolerance is a separate source fact and must not be inferred.
    """

    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=NUMERIC_ONLY_PFT_TEXT,
    )

    assert "FEV1: 62% predicted" in rendered
    assert "DLCO: 58% predicted" in rendered

    lowered = rendered.lower()

    assert "do not infer procedure tolerance" in lowered


def test_prompt_says_numeric_measurements_do_not_establish_tolerance() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "numeric pulmonary-function measurements "
        "do not by themselves establish"
        in lowered
    )


# =============================================================================
# Threshold Boundary
# =============================================================================


def test_prompt_forbids_clinical_thresholds() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not apply clinical thresholds" in lowered


def test_prompt_forbids_authorization_thresholds() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not apply authorization thresholds" in lowered


def test_prompt_forbids_fev1_threshold_comparison() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not compare fev1 against a configured minimum"
        in lowered
    )


def test_prompt_forbids_dlco_threshold_comparison() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not compare dlco against a configured minimum"
        in lowered
    )


def test_threshold_evaluation_is_deterministic_downstream_logic() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "threshold evaluation" in lowered
    assert "deterministic downstream rules" in lowered


def test_prompt_does_not_expose_c4_thresholds() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "must not know or reproduce configured c4 thresholds"
        in lowered
    )


# =============================================================================
# Surgical-Risk Boundary
# =============================================================================


@pytest.mark.parametrize(
    "forbidden_calculation",
    [
        "postoperative predicted FEV1",
        "postoperative predicted DLCO",
        "ppoFEV1",
        "ppoDLCO",
        "VO2 max",
        "CPET",
        "surgical risk",
    ],
)
def test_prompt_forbids_out_of_scope_risk_calculations(
    forbidden_calculation: str,
) -> None:
    assert forbidden_calculation in PFT_SYSTEM_PROMPT


def test_prompt_forbids_surgical_candidate_decision() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not determine whether the patient is a surgical candidate"
        in lowered
    )


# =============================================================================
# Procedure Suitability Boundary
# =============================================================================


def test_prompt_forbids_procedure_suitability_decision() -> None:
    lowered = (
        PFT_SYSTEM_PROMPT
        + "\n"
        + PFT_USER_TEMPLATE
    ).lower()

    assert "procedure suitability" in lowered
    assert "do not determine" in lowered


@pytest.mark.parametrize(
    "procedure",
    [
        "biopsy",
        "bronchoscopy",
        "robotic bronchoscopy",
        "tissue sampling",
    ],
)
def test_prompt_does_not_clear_patient_for_procedure(
    procedure: str,
) -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert procedure in lowered
    assert "do not determine" in lowered


def test_prompt_forbids_safe_procedure_inference() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not determine whether the patient can safely undergo"
        in lowered
    )


# =============================================================================
# C4 Boundary
# =============================================================================


def test_prompt_explicitly_mentions_c4_boundary() -> None:
    assert "C4 BOUNDARY" in PFT_SYSTEM_PROMPT


def test_prompt_forbids_c4_satisfied_decision() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not determine whether c4 is satisfied" in lowered


def test_prompt_forbids_c4_pass_decision() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not determine whether c4 passes" in lowered


def test_prompt_forbids_c4_fail_decision() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not determine whether c4 fails" in lowered


def test_prompt_forbids_c4_unknown_decision() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not determine whether c4 is unknown" in lowered


def test_prompt_forbids_direct_measurement_to_c4_state() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not convert fev1, dlco, or procedure-tolerance "
        "documentation directly into"
        in lowered
    )

    assert "c4 criterion state" in lowered


def test_prompt_documents_deterministic_c4_pipeline() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "pulmonary function test" in lowered
    assert "llm extraction" in lowered
    assert "clinicalfacts" in lowered
    assert "evidence" in lowered
    assert "deterministic c4 rule" in lowered


# =============================================================================
# C1-C4 Boundary
# =============================================================================


@pytest.mark.parametrize(
    "criterion",
    [
        "C1",
        "C2",
        "C3",
        "C4",
    ],
)
def test_prompt_mentions_all_forbidden_criteria(
    criterion: str,
) -> None:
    combined = (
        PFT_SYSTEM_PROMPT
        + "\n"
        + PFT_USER_TEMPLATE
    )

    assert criterion in combined


def test_prompt_explicitly_forbids_all_criterion_evaluation() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not evaluate:" in lowered

    for criterion in (
        "c1",
        "c2",
        "c3",
        "c4",
    ):
        assert criterion in lowered


@pytest.mark.parametrize(
    "criterion_state",
    [
        "PASS",
        "FAIL",
        "UNKNOWN",
    ],
)
def test_prompt_does_not_delegate_criterion_state_to_llm(
    criterion_state: str,
) -> None:
    assert criterion_state in PFT_SYSTEM_PROMPT

    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "do not produce" in lowered


# =============================================================================
# Authorization Boundary
# =============================================================================


def test_prompt_forbids_medical_necessity_decision() -> None:
    lowered = (
        PFT_SYSTEM_PROMPT
        + "\n"
        + PFT_USER_TEMPLATE
    ).lower()

    assert "medical necessity" in lowered
    assert "do not determine" in lowered


def test_prompt_forbids_authorization_decision() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not determine whether the patient should receive authorization"
        in lowered
    )


def test_prompt_forbids_requested_procedure_authorization() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not determine whether the requested procedure "
        "should be authorized"
        in lowered
    )


def test_prompt_forbids_approval_and_rejection() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "do not approve or reject the authorization request"
        in lowered
    )


@pytest.mark.parametrize(
    "decision",
    [
        "APPROVE",
        "MANUAL_REVIEW",
        "DENY",
    ],
)
def test_prompt_does_not_delegate_final_decision_to_llm(
    decision: str,
) -> None:
    assert decision in PFT_SYSTEM_PROMPT


def test_authorization_decision_is_downstream() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "authorization decision" in lowered
    assert "deterministic downstream" in lowered


# =============================================================================
# Cross-Document Isolation
# =============================================================================


def test_pft_report_is_only_source_of_truth() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "only source of truth" in lowered


@pytest.mark.parametrize(
    "other_source",
    [
        "Clinical Notes",
        "CT reports",
        "PET reports",
        "laboratory reports",
        "prior authorization forms",
        "procedure requests",
    ],
)
def test_prompt_forbids_cross_document_import(
    other_source: str,
) -> None:
    assert other_source in PFT_SYSTEM_PROMPT


def test_cross_document_source_text_is_preserved() -> None:
    """
    Prompt rendering must preserve parsed source text.

    Isolation is an extraction instruction, not destructive preprocessing.
    """

    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=CROSS_DOCUMENT_STYLE_TEXT,
    )

    assert (
        "right upper lobe pulmonary nodule"
        in rendered
    )

    lowered = rendered.lower()

    assert "use only" in lowered
    assert "pulmonary function test" in lowered


# =============================================================================
# Laboratory Isolation
# =============================================================================


@pytest.mark.parametrize(
    "laboratory_fact",
    [
        "PT",
        "INR",
        "PTT",
        "coagulation status",
    ],
)
def test_prompt_forbids_laboratory_inference(
    laboratory_fact: str,
) -> None:
    assert laboratory_fact in PFT_SYSTEM_PROMPT


# =============================================================================
# Imaging Isolation
# =============================================================================


@pytest.mark.parametrize(
    "imaging_fact",
    [
        "pulmonary nodule location",
        "pulmonary nodule dimensions",
        "morphology",
        "Lung-RADS",
        "interval growth",
        "PET avidity",
        "SUVmax",
    ],
)
def test_prompt_forbids_imaging_inference(
    imaging_fact: str,
) -> None:
    assert imaging_fact in PFT_SYSTEM_PROMPT


# =============================================================================
# History Isolation
# =============================================================================


@pytest.mark.parametrize(
    "history_fact",
    [
        "COPD",
        "smoking history",
        "prior malignancy",
    ],
)
def test_prompt_does_not_infer_history_from_pft_values(
    history_fact: str,
) -> None:
    assert history_fact in PFT_SYSTEM_PROMPT


# =============================================================================
# Recommendation Isolation
# =============================================================================


@pytest.mark.parametrize(
    "recommendation",
    [
        "tissue sampling recommendation",
        "biopsy recommendation",
        "robotic bronchoscopy recommendation",
        "robotic bronchoscopy rationale",
        "lower pneumothorax risk",
    ],
)
def test_prompt_forbids_recommendation_inference(
    recommendation: str,
) -> None:
    assert recommendation in PFT_SYSTEM_PROMPT


# =============================================================================
# Source Preservation
# =============================================================================


def test_render_does_not_lowercase_source() -> None:
    source = """
PULMONARY FUNCTION TESTS

FEV1: 62% PREDICTED
DLCO: 58% PREDICTED
""".strip()

    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered
    assert "PULMONARY FUNCTION TESTS" in rendered


def test_render_does_not_rewrite_measurements() -> None:
    source = """
FEV1: 64.73% predicted
DLCO: 55.28% predicted
""".strip()

    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered


def test_render_preserves_explicit_interpretation() -> None:
    source = """
Interpretation:
Patient is expected to tolerate bronchoscopic procedures.
""".strip()

    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered


# =============================================================================
# Architecture
# =============================================================================


def test_prompt_states_extraction_supplies_facts_only() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert (
        "extraction model supplies pulmonary-function facts only"
        in lowered
    )


def test_prompt_states_rule_engine_owns_criterion_evaluation() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    assert "criterion evaluation" in lowered
    assert "deterministic rule engine" in lowered


def test_prompt_keeps_llm_before_deterministic_rule() -> None:
    lowered = PFT_SYSTEM_PROMPT.lower()

    llm_position = lowered.find(
        "llm extraction"
    )

    rule_position = lowered.find(
        "deterministic c4 rule"
    )

    assert llm_position != -1
    assert rule_position != -1
    assert llm_position < rule_position


# =============================================================================
# Golden PFT Rendering
# =============================================================================


def test_golden_pft_document_rendering() -> None:
    """
    Protect the important PFT facts and architectural boundaries together.
    """

    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_PFT_TEXT,
    )

    # ---------------------------------------------------------------------
    # Source measurements
    # ---------------------------------------------------------------------

    assert "FEV1: 62% predicted" in rendered
    assert "DLCO: 58% predicted" in rendered

    # ---------------------------------------------------------------------
    # Explicit interpretation survives rendering.
    # ---------------------------------------------------------------------

    assert (
        "Pulmonary function is adequate for "
        "the planned bronchoscopic procedure."
        in rendered
    )

    # ---------------------------------------------------------------------
    # Extraction boundary
    # ---------------------------------------------------------------------

    lowered = rendered.lower()

    assert "do not infer procedure tolerance" in lowered
    assert "do not apply" in lowered

    # ---------------------------------------------------------------------
    # Deterministic boundary
    # ---------------------------------------------------------------------


    assert "C4" in rendered
    assert "do not evaluate c1-c4" in lowered
    assert "do not determine whether c4 passes" in lowered

    # ---------------------------------------------------------------------
    # Authorization boundary
    # ---------------------------------------------------------------------

    assert "authorization" in lowered


def test_numeric_only_golden_document_does_not_change_contract() -> None:
    """
    A report containing only numeric PFT measurements must still carry the
    instruction that procedure tolerance cannot be inferred.
    """

    rendered = PFT_EXTRACTION_PROMPT.render(
        document_text=NUMERIC_ONLY_PFT_TEXT,
    )

    assert "FEV1: 62% predicted" in rendered
    assert "DLCO: 58% predicted" in rendered

    lowered = rendered.lower()

    assert "do not infer procedure tolerance" in lowered
    assert "do not determine whether c4 passes" in lowered


def test_golden_render_is_deterministic() -> None:
    first = PFT_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_PFT_TEXT,
    )

    second = PFT_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_PFT_TEXT,
    )

    assert first == second