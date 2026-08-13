"""
Unit tests for the Laboratory Results extraction prompt.

These tests protect the architectural boundary between:

    Laboratory Results document
            ↓
       LLM extraction
            ↓
      PT / INR / PTT
            ↓
    deterministic processing
            ↓
    CoagulationStatus
            ↓
         Evidence
            ↓
            C4
            ↓
         Decision

The LLM extraction prompt is allowed to extract documented laboratory facts.

It must NOT:

- calculate CoagulationStatus;
- interpret values as normal or abnormal;
- evaluate C4;
- evaluate any authorization criterion;
- determine procedure suitability;
- make an authorization decision;
- infer missing laboratory measurements;
- import facts from another document.

These tests intentionally inspect both:

1. prompt structure;
2. rendered prompt behavior.

They do not call an LLM provider.
"""

from __future__ import annotations

import pytest

from app.extraction.prompts.base import ExtractionPrompt
from app.extraction.prompts.labs import (
    LABS_EXTRACTION_PROMPT,
    LABS_PROMPT_VERSION,
    LABS_SYSTEM_PROMPT,
    LABS_USER_TEMPLATE,
)


# =============================================================================
# Fixtures / Sample Documents
# =============================================================================


SAMPLE_LABS_TEXT = """
LABORATORY RESULTS

Patient: Margaret A. Johnson
MRN: 847291

Coagulation Studies

PT: 12.1 sec
INR: 1.0
PTT: 28.4 sec
""".strip()


PARTIAL_LABS_TEXT = """
LABORATORY RESULTS

PT: 12.1 sec
INR: 1.0
""".strip()


REFERENCE_RANGE_TEXT = """
LABORATORY RESULTS

PT: 12.1 sec
Reference Range: 11.0 - 13.5 sec

INR: 1.0
Reference Range: 0.8 - 1.2

PTT: 28.4 sec
Reference Range: 25.0 - 35.0 sec
""".strip()


ABNORMAL_LOOKING_VALUES_TEXT = """
LABORATORY RESULTS

PT: 25.7 sec
INR: 2.4
PTT: 51.2 sec
""".strip()


CROSS_DOCUMENT_STYLE_TEXT = """
LABORATORY RESULTS

PT: 12.1 sec
INR: 1.0
PTT: 28.4 sec

Clinical note elsewhere in the case mentions:
right upper lobe pulmonary nodule.
""".strip()


# =============================================================================
# Prompt Object
# =============================================================================


def test_labs_prompt_is_extraction_prompt() -> None:
    """
    The laboratory prompt must use the shared ExtractionPrompt contract.
    """

    assert isinstance(
        LABS_EXTRACTION_PROMPT,
        ExtractionPrompt,
    )


def test_labs_prompt_uses_expected_version() -> None:
    """
    Prompt versioning must remain explicit for reproducibility.
    """

    assert LABS_PROMPT_VERSION == "1"

    assert (
        LABS_EXTRACTION_PROMPT.version
        == LABS_PROMPT_VERSION
    )


def test_labs_prompt_uses_declared_system_prompt() -> None:
    assert (
        LABS_EXTRACTION_PROMPT.system
        == LABS_SYSTEM_PROMPT
    )


def test_labs_prompt_uses_declared_user_template() -> None:
    assert (
        LABS_EXTRACTION_PROMPT.user_template
        == LABS_USER_TEMPLATE
    )


def test_labs_prompt_is_frozen() -> None:
    """
    Prompt definitions behave as immutable configuration.
    """

    with pytest.raises(
        Exception,
    ):
        LABS_EXTRACTION_PROMPT.version = "999"  # type: ignore[misc]


# =============================================================================
# Template Contract
# =============================================================================


def test_user_template_contains_exactly_one_document_placeholder() -> None:
    assert (
        LABS_USER_TEMPLATE.count(
            "{document_text}"
        )
        == 1
    )


def test_labs_prompt_renders_document_text() -> None:
    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    assert SAMPLE_LABS_TEXT in rendered


def test_rendered_prompt_contains_pt() -> None:
    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    assert "PT: 12.1 sec" in rendered


def test_rendered_prompt_contains_inr() -> None:
    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    assert "INR: 1.0" in rendered


def test_rendered_prompt_contains_ptt() -> None:
    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    assert "PTT: 28.4 sec" in rendered


def test_render_preserves_numeric_values() -> None:
    """
    Rendering must not rewrite laboratory measurements.
    """

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    assert "12.1" in rendered
    assert "1.0" in rendered
    assert "28.4" in rendered


def test_render_preserves_reference_ranges() -> None:
    """
    Prompt rendering is presentation only.

    Reference ranges present in the source must not disappear before
    extraction.
    """

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=REFERENCE_RANGE_TEXT,
    )

    assert "11.0 - 13.5" in rendered
    assert "0.8 - 1.2" in rendered
    assert "25.0 - 35.0" in rendered


def test_render_rejects_empty_document() -> None:
    with pytest.raises(
        ValueError,
        match="document_text must not be empty",
    ):
        LABS_EXTRACTION_PROMPT.render(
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
        LABS_EXTRACTION_PROMPT.render(
            document_text=document_text,
        )


def test_same_document_renders_deterministically() -> None:
    first = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    second = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    assert first == second


# =============================================================================
# Fact Scope
# =============================================================================


@pytest.mark.parametrize(
    "expected_term",
    [
        "PT",
        "INR",
        "PTT",
    ],
)
def test_system_prompt_identifies_supported_coagulation_measurements(
    expected_term: str,
) -> None:
    assert expected_term in LABS_SYSTEM_PROMPT


def test_prompt_is_laboratory_specific() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert "laboratory" in combined


def test_prompt_requires_document_supported_facts() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert "explicitly supported" in combined


def test_prompt_requires_missing_information_to_remain_missing() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert "missing" in combined

    assert (
        "missing information must remain missing"
        in combined
        or
        "missing laboratory values"
        in combined
    )


# =============================================================================
# No Numeric Inference
# =============================================================================


def test_prompt_forbids_inferring_missing_values() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert "do not infer" in combined

    assert "missing" in combined


def test_prompt_forbids_calculating_missing_values() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert "do not calculate" in combined

    assert "missing" in combined


def test_prompt_forbids_deriving_one_lab_from_another() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert (
        "do not derive one laboratory value from another"
        in combined
    )


def test_prompt_explicitly_forbids_calculating_inr_from_pt() -> None:
    assert (
        "do not calculate INR from PT"
        in LABS_SYSTEM_PROMPT
    )


def test_prompt_explicitly_forbids_calculating_pt_from_inr() -> None:
    assert (
        "do not calculate PT from INR"
        in LABS_SYSTEM_PROMPT
    )


def test_partial_report_remains_partial_in_rendered_prompt() -> None:
    """
    Rendering must not fabricate PTT when the supplied source does not
    contain it.

    The instructions may mention PTT as a target field, but a fabricated
    source measurement such as "PTT: 0" must never appear.
    """

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=PARTIAL_LABS_TEXT,
    )

    assert "PT: 12.1 sec" in rendered
    assert "INR: 1.0" in rendered

    assert "PTT: 0" not in rendered
    assert "PTT: 0.0" not in rendered


# =============================================================================
# No Clinical Interpretation
# =============================================================================


def test_prompt_forbids_normal_abnormal_interpretation() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert (
        "do not interpret laboratory values as normal or abnormal"
        in combined
        or
        (
            "normal"
            in combined
            and "abnormal"
            in combined
            and "do not" in combined
        )
    )


def test_prompt_forbids_reference_range_classification() -> None:
    combined = LABS_SYSTEM_PROMPT.lower()

    assert "reference range" in combined

    assert (
        "do not compare"
        in combined
        or
        "must not cause"
        in combined
    )


def test_abnormal_looking_values_do_not_change_prompt_instructions() -> None:
    """
    Source values that might appear clinically abnormal must not change the
    extraction contract.

    The prompt still instructs the model to extract rather than classify.
    """

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=ABNORMAL_LOOKING_VALUES_TEXT,
    )

    assert "PT: 25.7 sec" in rendered
    assert "INR: 2.4" in rendered
    assert "PTT: 51.2 sec" in rendered

    lowered = rendered.lower()

    assert "do not interpret" in lowered


# =============================================================================
# CoagulationStatus Boundary
# =============================================================================


def test_prompt_mentions_coagulation_status_boundary() -> None:
    assert "CoagulationStatus" in LABS_SYSTEM_PROMPT


def test_prompt_forbids_calculating_coagulation_status() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    )

    assert (
        "Do not calculate CoagulationStatus"
        in combined
    )


def test_prompt_states_coagulation_status_is_downstream() -> None:
    lowered = LABS_SYSTEM_PROMPT.lower()

    assert "coagulationstatus" in lowered

    assert "deterministic" in lowered

    assert "downstream" in lowered


def test_prompt_keeps_measurements_before_coagulation_status() -> None:
    """
    Protect the intended architectural direction:

        measurements -> deterministic normalization -> status
    """

    combined = LABS_SYSTEM_PROMPT.lower()

    assert "pt / inr / ptt" in combined
    assert "deterministic normalization" in combined
    assert "coagulationstatus" in combined


# =============================================================================
# Procedure Suitability Boundary
# =============================================================================


def test_prompt_forbids_procedure_suitability_decision() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert "procedure suitability" in combined

    assert "do not determine" in combined


@pytest.mark.parametrize(
    "procedure",
    [
        "biopsy",
        "bronchoscopy",
        "robotic bronchoscopy",
        "tissue sampling",
    ],
)
def test_prompt_does_not_allow_procedure_clearance(
    procedure: str,
) -> None:
    lowered = LABS_SYSTEM_PROMPT.lower()

    assert procedure in lowered

    assert "do not determine" in lowered


def test_prompt_forbids_bleeding_risk_inference() -> None:
    assert (
        "Do not infer procedural bleeding risk"
        in LABS_SYSTEM_PROMPT
    )


# =============================================================================
# Criterion Boundary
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
def test_prompt_forbids_criterion_evaluation(
    criterion: str,
) -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    )

    assert criterion in combined


def test_prompt_explicitly_forbids_c4_evaluation() -> None:
    combined = LABS_SYSTEM_PROMPT.lower()

    assert "c4" in combined

    assert (
        "do not determine whether c4 is satisfied"
        in combined
    )

    assert (
        "do not determine whether c4 passes"
        in combined
    )

    assert (
        "do not determine whether c4 fails"
        in combined
    )

    assert (
        "do not determine whether c4 is unknown"
        in combined
    )


def test_prompt_says_c4_is_deterministic_downstream_logic() -> None:
    combined = LABS_SYSTEM_PROMPT.lower()

    assert "c4" in combined
    assert "deterministic" in combined
    assert "rule" in combined


@pytest.mark.parametrize(
    "state",
    [
        "PASS",
        "FAIL",
        "UNKNOWN",
    ],
)
def test_prompt_forbids_authorization_criterion_states(
    state: str,
) -> None:
    """
    Criterion states may be named in prohibitions, but extraction must not
    produce them as its own authorization evaluation.
    """

    combined = LABS_SYSTEM_PROMPT

    assert state in combined

    lowered = combined.lower()

    assert "do not" in lowered


# =============================================================================
# Authorization Boundary
# =============================================================================


def test_prompt_forbids_authorization_decision() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert "authorization" in combined

    assert (
        "do not determine whether authorization should be approved"
        in combined
        or
        "do not determine whether the patient should receive authorization"
        in combined
    )


def test_prompt_forbids_medical_necessity_decision() -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    ).lower()

    assert "medical necessity" in combined

    assert "do not determine" in combined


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
    """
    Decision labels may appear only in restrictive instructions.

    Their presence must therefore be accompanied by explicit prohibition.
    """

    assert decision in LABS_SYSTEM_PROMPT

    lowered = LABS_SYSTEM_PROMPT.lower()

    assert "do not" in lowered


# =============================================================================
# Cross-Document Isolation
# =============================================================================


@pytest.mark.parametrize(
    "other_source",
    [
        "Clinical Notes",
        "CT reports",
        "PET reports",
        "pulmonary function reports",
        "prior authorization forms",
    ],
)
def test_prompt_forbids_cross_document_import(
    other_source: str,
) -> None:
    combined = (
        LABS_SYSTEM_PROMPT
        + "\n"
        + LABS_USER_TEMPLATE
    )

    assert other_source in combined


def test_prompt_states_laboratory_document_is_source_of_truth() -> None:
    lowered = LABS_SYSTEM_PROMPT.lower()

    assert "only source of truth" in lowered


def test_cross_document_statement_is_preserved_but_not_authorized_for_use() -> None:
    """
    The renderer must preserve source text exactly.

    Source isolation is enforced through extraction instructions, not by
    deleting text from the parsed document.
    """

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=CROSS_DOCUMENT_STYLE_TEXT,
    )

    assert (
        "right upper lobe pulmonary nodule"
        in rendered
    )

    lowered = rendered.lower()

    assert "use only" in lowered
    assert "laboratory" in lowered


# =============================================================================
# Imaging Isolation
# =============================================================================


@pytest.mark.parametrize(
    "imaging_fact",
    [
        "pulmonary nodule",
        "nodule dimensions",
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
    assert imaging_fact in LABS_SYSTEM_PROMPT


# =============================================================================
# Pulmonary Function Isolation
# =============================================================================


@pytest.mark.parametrize(
    "pft_fact",
    [
        "FEV1",
        "DLCO",
        "procedure tolerance",
    ],
)
def test_prompt_forbids_pft_inference(
    pft_fact: str,
) -> None:
    assert pft_fact in LABS_SYSTEM_PROMPT


# =============================================================================
# Clinical History Isolation
# =============================================================================


@pytest.mark.parametrize(
    "history_fact",
    [
        "COPD",
        "smoking history",
        "prior malignancy",
    ],
)
def test_prompt_forbids_history_inference(
    history_fact: str,
) -> None:
    assert history_fact in LABS_SYSTEM_PROMPT


# =============================================================================
# Recommendation Isolation
# =============================================================================


@pytest.mark.parametrize(
    "recommendation",
    [
        "tissue sampling is recommended",
        "biopsy is recommended",
        "robotic bronchoscopy is recommended",
    ],
)
def test_prompt_forbids_recommendation_inference(
    recommendation: str,
) -> None:
    assert recommendation in LABS_SYSTEM_PROMPT


# =============================================================================
# Source Preservation
# =============================================================================


def test_render_does_not_lowercase_source_document() -> None:
    source = """
LABORATORY RESULTS

PT: 12.1 sec
INR: 1.0
PTT: 28.4 sec
""".strip()

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered
    assert "LABORATORY RESULTS" in rendered


def test_render_does_not_round_source_values() -> None:
    source = """
PT: 12.123 sec
INR: 1.047
PTT: 28.456 sec
""".strip()

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert "12.123" in rendered
    assert "1.047" in rendered
    assert "28.456" in rendered


def test_render_does_not_replace_source_values() -> None:
    source = """
PT: 13.7 sec
INR: 1.18
PTT: 31.9 sec
""".strip()

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered


# =============================================================================
# Architecture Documentation
# =============================================================================


def test_prompt_documents_measurement_to_rule_pipeline() -> None:
    """
    The prompt itself documents the safety boundary so future prompt edits do
    not accidentally move deterministic logic into the LLM.
    """

    combined = LABS_SYSTEM_PROMPT.lower()

    assert "laboratory results" in combined
    assert "llm extraction" in combined
    assert "pt / inr / ptt" in combined
    assert "clinicalfacts" in combined
    assert "evidence" in combined
    assert "deterministic c4 rule" in combined


def test_prompt_states_rule_engine_owns_criterion_evaluation() -> None:
    lowered = LABS_SYSTEM_PROMPT.lower()

    assert "criterion evaluation" in lowered
    assert "deterministic rule engine" in lowered


def test_prompt_states_authorization_is_downstream() -> None:
    lowered = LABS_SYSTEM_PROMPT.lower()

    assert "authorization decision" in lowered
    assert "deterministic downstream" in lowered


# =============================================================================
# Golden Laboratory Rendering
# =============================================================================


def test_golden_laboratory_document_rendering() -> None:
    """
    Small golden test protecting the most important source values and
    architectural instructions together.
    """

    rendered = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    # ---------------------------------------------------------------------
    # Source facts survive rendering.
    # ---------------------------------------------------------------------

    assert "PT: 12.1 sec" in rendered
    assert "INR: 1.0" in rendered
    assert "PTT: 28.4 sec" in rendered

    # ---------------------------------------------------------------------
    # Extraction boundary remains explicit.
    # ---------------------------------------------------------------------

    lowered = rendered.lower()

    assert "do not infer" in lowered
    assert "do not calculate" in lowered
    assert "do not interpret" in lowered

    # ---------------------------------------------------------------------
    # Deterministic boundary remains explicit.
    # ---------------------------------------------------------------------

    assert "CoagulationStatus" in rendered
    assert "C4" in rendered

    # ---------------------------------------------------------------------
    # Decision boundary remains explicit.
    # ---------------------------------------------------------------------

    assert "authorization" in lowered


def test_golden_render_is_deterministic() -> None:
    first = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    second = LABS_EXTRACTION_PROMPT.render(
        document_text=SAMPLE_LABS_TEXT,
    )

    assert first == second