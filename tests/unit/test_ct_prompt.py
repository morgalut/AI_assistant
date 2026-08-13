"""
Unit tests for app.extraction.prompts.ct.

These tests define the behavioral contract for the CT Chest extraction prompt.

The CT prompt is an extraction boundary only.

It may instruct the LLM to extract explicitly documented imaging facts such
as:

    pulmonary nodule location
    dimensions
    morphology
    Lung-RADS
    interval growth

It must not instruct the model to:

    infer undocumented findings
    calculate Lung-RADS
    determine malignancy
    infer PET findings
    evaluate C1-C4
    determine medical necessity
    approve or reject authorization

These tests intentionally verify important prompt language.

Why test prompt text?

Prompts are executable configuration in an LLM-based system. A seemingly
small prompt change can alter extraction behavior even when no Python logic
changes.

Safety-critical restrictions therefore deserve regression tests.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.extraction.prompts.base import ExtractionPrompt
from app.extraction.prompts.ct import (
    CT_EXTRACTION_PROMPT,
    CT_PROMPT_VERSION,
    CT_SYSTEM_PROMPT,
    CT_USER_TEMPLATE,
)


# =============================================================================
# Helpers
# =============================================================================


def normalized(text: str) -> str:
    """
    Normalize whitespace and case for semantic prompt assertions.

    We deliberately avoid requiring exact formatting because formatting
    changes should not break tests unless they change the actual instruction.
    """

    return " ".join(
        text.lower().split()
    )


# =============================================================================
# Prompt Object
# =============================================================================


def test_ct_prompt_is_extraction_prompt() -> None:
    """
    The CT prompt must use the shared provider-independent prompt contract.
    """

    assert isinstance(
        CT_EXTRACTION_PROMPT,
        ExtractionPrompt,
    )


def test_ct_prompt_uses_declared_system_prompt() -> None:
    assert (
        CT_EXTRACTION_PROMPT.system
        == CT_SYSTEM_PROMPT
    )


def test_ct_prompt_uses_declared_user_template() -> None:
    assert (
        CT_EXTRACTION_PROMPT.user_template
        == CT_USER_TEMPLATE
    )


def test_ct_prompt_uses_declared_version() -> None:
    assert (
        CT_EXTRACTION_PROMPT.version
        == CT_PROMPT_VERSION
    )


def test_ct_prompt_version_is_not_empty() -> None:
    assert CT_PROMPT_VERSION.strip()


# =============================================================================
# Rendering
# =============================================================================


def test_ct_prompt_renders_document_text() -> None:
    document_text = """
    CT CHEST

    Right upper lobe pulmonary nodule measuring 18 x 15 mm.
    """

    rendered = CT_EXTRACTION_PROMPT.render(
        document_text=document_text,
    )

    assert document_text in rendered


def test_rendered_prompt_does_not_leave_document_placeholder() -> None:
    rendered = CT_EXTRACTION_PROMPT.render(
        document_text="CT CHEST REPORT CONTENT",
    )

    assert "{document_text}" not in rendered


def test_ct_user_template_contains_exactly_one_document_placeholder() -> None:
    assert (
        CT_USER_TEMPLATE.count(
            "{document_text}"
        )
        == 1
    )


@pytest.mark.parametrize(
    "document_text",
    [
        "",
        " ",
        "   ",
        "\n",
        "\n\n\t",
    ],
)
def test_ct_prompt_rejects_empty_document_text(
    document_text: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="document_text must not be empty",
    ):
        CT_EXTRACTION_PROMPT.render(
            document_text=document_text,
        )


def test_ct_prompt_is_frozen() -> None:
    """
    Prompt definitions are immutable execution configuration.
    """

    with pytest.raises(
        ValidationError,
    ):
        CT_EXTRACTION_PROMPT.version = "changed"  # type: ignore[misc]


# =============================================================================
# Document Identity
# =============================================================================


def test_system_prompt_identifies_ct_chest_document() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "ct chest" in prompt


def test_user_prompt_identifies_ct_chest_report() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert "ct chest report" in prompt


# =============================================================================
# Explicit Evidence Boundary
# =============================================================================


def test_prompt_requires_explicit_document_support() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "explicitly supported by this document"
        in prompt
    )


def test_user_prompt_requires_explicit_document_support() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "explicitly supported by this document"
        in prompt
    )


def test_prompt_requires_missing_information_to_remain_missing() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "missing information must remain missing"
        in prompt
    )


def test_prompt_does_not_convert_absence_to_false() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not convert absent information into false"
        in prompt
    )


def test_prompt_says_absence_is_not_negative_evidence() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "absence of documentation is not evidence"
        in prompt
    )


# =============================================================================
# Source Isolation
# =============================================================================


@pytest.mark.parametrize(
    "foreign_source",
    [
        "clinical notes",
        "pet reports",
        "laboratory reports",
        "pulmonary function reports",
        "prior authorization forms",
    ],
)
def test_prompt_identifies_documents_that_must_not_be_imported(
    foreign_source: str,
) -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert foreign_source in prompt


def test_prompt_prohibits_importing_other_document_facts() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not import facts from"
        in prompt
    )


def test_user_prompt_prohibits_cross_document_import() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "do not import facts from"
        in prompt
    )


def test_prompt_assigns_cross_document_reconciliation_downstream() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "cross-document reconciliation belongs to a later "
        "deterministic application stage"
        in prompt
    )


# =============================================================================
# Pulmonary Nodule
# =============================================================================


def test_prompt_requests_pulmonary_nodule_location() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "pulmonary nodule location"
        in prompt
    )


def test_prompt_requests_nodule_dimensions() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "nodule dimensions" in prompt


def test_prompt_requests_long_axis_measurement() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "long-axis measurement"
        in prompt
    )


def test_prompt_requests_short_axis_measurement() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "short-axis measurement"
        in prompt
    )


def test_prompt_requests_morphology() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "morphology" in prompt


def test_prompt_requests_lung_rads() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "lung-rads" in prompt


def test_prompt_requests_interval_growth() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "interval growth" in prompt


# =============================================================================
# Location Safety
# =============================================================================


def test_prompt_requires_location_to_be_documented() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "extract pulmonary nodule location only when explicitly documented"
        in prompt
    )


def test_prompt_prohibits_location_inference() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer a lung side or lobe"
        in prompt
    )


@pytest.mark.parametrize(
    "location",
    [
        "rul",
        "rml",
        "rll",
        "lul",
        "lll",
    ],
)
def test_prompt_preserves_common_lobe_abbreviations(
    location: str,
) -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert location in prompt


# =============================================================================
# Measurement Safety
# =============================================================================


def test_prompt_prohibits_measurement_inference() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer a measurement"
        in prompt
    )


def test_prompt_prohibits_measurement_estimation() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not estimate a measurement"
        in prompt
    )


def test_prompt_prohibits_calculating_missing_dimensions() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not calculate missing dimensions"
        in prompt
    )


def test_prompt_prohibits_manufacturing_second_dimension() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not manufacture a second dimension"
        in prompt
    )


def test_prompt_prohibits_unit_changes() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not change measurement units"
        in prompt
    )


def test_prompt_contains_dimension_example() -> None:
    """
    The supplied golden case uses an 18 x 15 mm lesion.

    Keeping the representation in the prompt also makes the intended
    dimension extraction behavior explicit.
    """

    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "18 x 15 mm" in prompt


def test_prompt_does_not_allow_threshold_evaluation() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "must not determine whether a measurement crosses an "
        "authorization threshold"
        in prompt
    )


# =============================================================================
# Morphology Safety
# =============================================================================


@pytest.mark.parametrize(
    "morphology",
    [
        "solid",
        "part-solid",
        "ground-glass",
        "spiculated",
    ],
)
def test_prompt_contains_supported_morphology_examples(
    morphology: str,
) -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert morphology in prompt


def test_prompt_requires_morphology_to_be_explicit() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "extract morphology only when explicitly documented"
        in prompt
    )


def test_prompt_prohibits_spiculation_inference() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer spiculation"
        in prompt
    )


# =============================================================================
# Lung-RADS Safety
# =============================================================================


def test_prompt_prohibits_lung_rads_calculation() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not calculate lung-rads"
        in prompt
    )


def test_user_prompt_prohibits_lung_rads_calculation() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "do not calculate lung-rads"
        in prompt
    )


def test_prompt_requires_lung_rads_to_be_explicit() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "extract lung-rads only when explicitly documented"
        in prompt
    )


def test_prompt_prohibits_lung_rads_upgrade_or_downgrade() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not upgrade or downgrade"
        in prompt
    )


def test_prompt_says_model_is_not_lung_rads_classifier() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "not a lung-rads classifier"
        in prompt
    )


# =============================================================================
# Interval Change
# =============================================================================


def test_prompt_requires_explicit_interval_growth() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "extract interval growth only when explicitly documented"
        in prompt
    )


def test_prompt_prohibits_computing_growth_from_measurements() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer interval growth by comparing measurements yourself"
        in prompt
    )


def test_prompt_prohibits_assuming_stability() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer interval stability"
        in prompt
    )


def test_prompt_prohibits_cross_report_comparison() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not compare separate reports"
        in prompt
    )


# =============================================================================
# PET Boundary
# =============================================================================


def test_prompt_prohibits_inventing_suvmax() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "do not invent suvmax" in prompt


def test_prompt_prohibits_inferred_fdg_avidity() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer fdg avidity"
        in prompt
    )


def test_user_prompt_prohibits_pet_inference() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "do not infer pet findings"
        in prompt
    )


# =============================================================================
# Malignancy Boundary
# =============================================================================


def test_prompt_prohibits_malignancy_determination() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not determine whether a pulmonary nodule is malignant"
        in prompt
    )


def test_prompt_does_not_convert_suspicion_to_diagnosis() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "must not be converted into a new diagnosis"
        in prompt
    )


# =============================================================================
# Other Clinical Domains
# =============================================================================


@pytest.mark.parametrize(
    "history_fact",
    [
        "copd",
        "smoking history",
        "prior malignancy",
    ],
)
def test_prompt_prohibits_history_inference_from_imaging(
    history_fact: str,
) -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert history_fact in prompt


def test_prompt_prohibits_inventing_fev1() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "do not invent fev1" in prompt


def test_prompt_prohibits_inventing_dlco() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert "do not invent dlco" in prompt


@pytest.mark.parametrize(
    "laboratory_value",
    [
        "pt",
        "inr",
        "ptt",
    ],
)
def test_prompt_prohibits_inventing_laboratory_values(
    laboratory_value: str,
) -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    laboratory_rule = (
        "do not invent pt, inr, ptt, or other laboratory values"
    )

    assert laboratory_rule in prompt
    assert laboratory_value in laboratory_rule


# =============================================================================
# Recommendation Boundary
# =============================================================================


def test_prompt_does_not_infer_tissue_sampling_from_suspicious_nodule() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer that tissue sampling is recommended"
        in prompt
    )


def test_prompt_does_not_infer_biopsy_from_nodule_presence() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer that biopsy is recommended"
        in prompt
    )


def test_prompt_does_not_infer_recommendation_from_discussion() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not infer a recommendation merely because a procedure "
        "is discussed"
        in prompt
    )


def test_prompt_does_not_choose_biopsy_technique() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not determine which biopsy technique should be used"
        in prompt
    )


# =============================================================================
# Authorization Boundary
# =============================================================================


def test_prompt_prohibits_procedure_suitability_decision() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not determine whether the patient is suitable for a procedure"
        in prompt
    )


def test_prompt_prohibits_medical_necessity_decision() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not determine whether the requested procedure is medically necessary"
        in prompt
    )


def test_prompt_prohibits_authorization_criteria_evaluation() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not evaluate authorization criteria"
        in prompt
    )


def test_prompt_prohibits_approval_or_rejection() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not approve or reject the authorization request"
        in prompt
    )


@pytest.mark.parametrize(
    "criterion",
    [
        "c1",
        "c2",
        "c3",
        "c4",
    ],
)
def test_prompt_mentions_all_criteria_as_out_of_scope(
    criterion: str,
) -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert criterion in prompt


def test_prompt_explicitly_prohibits_determining_c1() -> None:
    """
    This is particularly important for CT.

    CT evidence may contribute strongly to C1, but extraction must not become
    criterion evaluation.
    """

    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "do not determine whether c1 is satisfied"
        in prompt
    )


@pytest.mark.parametrize(
    "decision_value",
    [
        "approve",
        "manual_review",
        "deny",
        "pass",
        "fail",
    ],
)
def test_prompt_marks_decision_outputs_as_forbidden(
    decision_value: str,
) -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert decision_value in prompt


def test_prompt_assigns_criterion_evaluation_to_rule_engine() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "criterion evaluation belongs exclusively to the deterministic "
        "rule engine"
        in prompt
    )


def test_prompt_assigns_authorization_downstream() -> None:
    prompt = normalized(
        CT_SYSTEM_PROMPT
    )

    assert (
        "authorization decision belongs exclusively to deterministic "
        "downstream components"
        in prompt
    )


# =============================================================================
# User Prompt Safety
# =============================================================================


def test_user_prompt_prohibits_missing_information_inference() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "do not infer missing information"
        in prompt
    )


def test_user_prompt_prohibits_measurement_estimation() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "do not calculate or estimate missing measurements"
        in prompt
    )


def test_user_prompt_prohibits_suitability_decision() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "do not determine whether the patient is suitable for a procedure"
        in prompt
    )


def test_user_prompt_prohibits_medical_necessity() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "do not determine medical necessity"
        in prompt
    )


def test_user_prompt_prohibits_criteria_evaluation() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert "do not evaluate c1-c4" in prompt


def test_user_prompt_prohibits_authorization_decision() -> None:
    prompt = normalized(
        CT_USER_TEMPLATE
    )

    assert (
        "do not determine whether authorization should be approved"
        in prompt
    )


# =============================================================================
# Golden CT Example
# =============================================================================


def test_golden_ct_content_is_preserved_when_rendered() -> None:
    """
    Rendering must preserve source clinical content verbatim.

    The prompt renderer must not normalize or reinterpret the medical values.
    """

    document_text = (
        "CT CHEST\n"
        "18 x 15 mm part-solid spiculated pulmonary nodule in the RUL.\n"
        "Lung-RADS 4B."
    )

    rendered = CT_EXTRACTION_PROMPT.render(
        document_text=document_text,
    )

    assert "18 x 15 mm" in rendered
    assert "part-solid" in rendered
    assert "spiculated" in rendered
    assert "RUL" in rendered
    assert "Lung-RADS 4B" in rendered


def test_rendering_does_not_modify_source_text() -> None:
    document_text = (
        "RUL pulmonary nodule measuring 18 x 15 mm; "
        "part-solid and spiculated."
    )

    rendered = CT_EXTRACTION_PROMPT.render(
        document_text=document_text,
    )

    assert document_text in rendered


# =============================================================================
# Determinism
# =============================================================================


def test_same_document_produces_same_rendered_prompt() -> None:
    document_text = (
        "Right upper lobe pulmonary nodule measuring 18 x 15 mm."
    )

    first = CT_EXTRACTION_PROMPT.render(
        document_text=document_text,
    )

    second = CT_EXTRACTION_PROMPT.render(
        document_text=document_text,
    )

    assert first == second