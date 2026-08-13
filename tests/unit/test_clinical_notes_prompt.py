"""
Unit tests for app.extraction.prompts.clinical_notes.

These tests verify the document-specific prompt contract for Clinical Notes /
History and Physical extraction.

Boundary:

    Clinical Notes / H&P
            ↓
    CLINICAL_NOTES_EXTRACTION_PROMPT
            ↓
      structured extraction

The prompt may extract explicitly documented clinical facts.

It must not:

- infer undocumented facts;
- combine information from other documents;
- evaluate C1-C4;
- determine procedural suitability;
- make the authorization decision.

No LLM provider is called by these tests.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.extraction.prompts.base import ExtractionPrompt
from app.extraction.prompts.clinical_notes import (
    CLINICAL_NOTES_EXTRACTION_PROMPT,
    CLINICAL_NOTES_PROMPT_VERSION,
    CLINICAL_NOTES_SYSTEM_PROMPT,
    CLINICAL_NOTES_USER_TEMPLATE,
)


# =============================================================================
# Basic Contract
# =============================================================================


def test_clinical_notes_prompt_is_extraction_prompt() -> None:
    assert isinstance(
        CLINICAL_NOTES_EXTRACTION_PROMPT,
        ExtractionPrompt,
    )


def test_clinical_notes_prompt_version_is_preserved() -> None:
    assert (
        CLINICAL_NOTES_EXTRACTION_PROMPT.version
        == CLINICAL_NOTES_PROMPT_VERSION
    )


def test_clinical_notes_prompt_version_is_one() -> None:
    assert CLINICAL_NOTES_PROMPT_VERSION == "1"


def test_clinical_notes_prompt_uses_expected_system_prompt() -> None:
    assert (
        CLINICAL_NOTES_EXTRACTION_PROMPT.system
        == CLINICAL_NOTES_SYSTEM_PROMPT
    )


def test_clinical_notes_prompt_uses_expected_user_template() -> None:
    assert (
        CLINICAL_NOTES_EXTRACTION_PROMPT.user_template
        == CLINICAL_NOTES_USER_TEMPLATE
    )


# =============================================================================
# Template Structure
# =============================================================================


def test_user_template_contains_exactly_one_document_placeholder() -> None:
    assert (
        CLINICAL_NOTES_USER_TEMPLATE.count(
            "{document_text}"
        )
        == 1
    )


def test_clinical_notes_prompt_can_render_document() -> None:
    source = (
        "HISTORY AND PHYSICAL\n"
        "Patient: Margaret A. Johnson\n"
        "Right upper lobe pulmonary nodule.\n"
        "Robotic bronchoscopy recommended for tissue sampling."
    )

    rendered = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered


def test_document_is_inserted_exactly_once() -> None:
    source = (
        "Patient: Margaret A. Johnson\n"
        "History of COPD."
    )

    rendered = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert rendered.count(source) == 1


# =============================================================================
# Clinical Text Preservation
# =============================================================================


def test_render_preserves_patient_identity() -> None:
    source = (
        "Patient: Margaret A. Johnson\n"
        "MRN: 847291"
    )

    rendered = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered
    assert "Margaret A. Johnson" in rendered
    assert "847291" in rendered


def test_render_preserves_nodule_information() -> None:
    source = (
        "Right upper lobe pulmonary nodule "
        "measuring 18 x 15 mm."
    )

    rendered = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered
    assert "18 x 15 mm" in rendered


def test_render_preserves_pet_information() -> None:
    source = (
        "The lesion is FDG-avid with SUVmax 4.2."
    )

    rendered = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered
    assert "FDG-avid" in rendered
    assert "SUVmax 4.2" in rendered


def test_render_preserves_recommendation() -> None:
    source = (
        "Robotic bronchoscopy is recommended "
        "for tissue sampling."
    )

    rendered = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered


def test_render_preserves_relevant_history() -> None:
    source = (
        "History of COPD and cigarette smoking."
    )

    rendered = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered


def test_render_does_not_lowercase_clinical_content() -> None:
    source = (
        "RUL Nodule\n"
        "Lung-RADS 4B\n"
        "FDG-Avid\n"
        "SUVmax 4.2\n"
        "COPD"
    )

    rendered = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered


# =============================================================================
# Expected Extraction Scope
# =============================================================================


@pytest.mark.parametrize(
    "expected_term",
    [
        "patient name",
        "date of birth",
        "medical record number",
        "pulmonary nodule location",
        "nodule dimensions",
        "morphology",
        "lung-rads",
        "interval growth",
        "suvmax",
        "fdg-avid",
        "tissue sampling",
        "biopsy",
        "robotic bronchoscopy",
        "pneumothorax",
        "copd",
        "smoking history",
        "prior malignancy",
    ],
)
def test_system_prompt_describes_expected_clinical_fields(
    expected_term: str,
) -> None:
    assert (
        expected_term
        in CLINICAL_NOTES_SYSTEM_PROMPT.lower()
    )


# =============================================================================
# Source Grounding
# =============================================================================


def test_prompt_requires_explicit_document_support() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "explicitly supported by this document"
        in lower
    )


def test_prompt_restricts_extraction_to_current_document() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "extract only facts supported by the clinical notes"
        in lower
    )


def test_prompt_forbids_cross_document_fact_import() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert "ct reports" in lower
    assert "laboratory reports" in lower
    assert "pulmonary function reports" in lower
    assert "prior authorization forms" in lower


# =============================================================================
# Missing Evidence Semantics
# =============================================================================


def test_prompt_requires_missing_information_to_remain_missing() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "missing information must remain missing"
        in lower
    )


def test_prompt_does_not_allow_missing_to_become_false() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not convert absent information into false"
        in lower
    )


def test_prompt_does_not_allow_missing_to_become_zero() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "false, zero, normal, negative"
        in lower
    )


# =============================================================================
# Nodule Inference Protection
# =============================================================================


def test_nodule_presence_does_not_establish_other_imaging_facts() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "does not by itself establish"
        in lower
    )

    assert "morphology" in lower
    assert "lung-rads" in lower
    assert "interval growth" in lower
    assert "pet avidity" in lower
    assert "suvmax" in lower


def test_prompt_forbids_measurement_inference() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not infer a measurement"
        in lower
    )


# =============================================================================
# Recommendation Inference Protection
# =============================================================================


def test_procedure_discussion_does_not_equal_recommendation() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not infer a recommendation merely because "
        "a procedure is discussed"
        in lower
    )


def test_tissue_sampling_requires_explicit_support() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "tissue sampling or biopsy should be marked as recommended "
        "only when"
        in lower
    )


def test_robotic_rationale_cannot_be_inferred_from_medical_knowledge() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not infer robotic-bronchoscopy rationale "
        "from general medical knowledge"
        in lower
    )


def test_pneumothorax_risk_requires_explicit_documentation() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not infer lower pneumothorax risk"
        in lower
    )


# =============================================================================
# Medical History Inference Protection
# =============================================================================


def test_prompt_forbids_indirect_history_inference() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not infer copd, smoking history, or prior malignancy"
        in lower
    )

    assert "medications" in lower
    assert "age" in lower
    assert "imaging findings" in lower


# =============================================================================
# Laboratory / PFT Isolation
# =============================================================================


def test_prompt_forbids_inventing_pft_values() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not invent pulmonary-function measurements"
        in lower
    )


def test_prompt_forbids_inventing_coagulation_values() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert "do not invent pt, inr, ptt" in lower


# =============================================================================
# Decision Isolation
# =============================================================================


def test_prompt_forbids_procedure_suitability_decision() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not determine whether the patient is suitable "
        "for a procedure"
        in lower
    )


def test_prompt_forbids_medical_necessity_decision() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not determine whether the requested procedure "
        "is medically necessary"
        in lower
    )


def test_prompt_forbids_authorization_criteria_evaluation() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert "do not evaluate authorization criteria" in lower


def test_prompt_forbids_approval_or_rejection() -> None:
    lower = CLINICAL_NOTES_SYSTEM_PROMPT.lower()

    assert (
        "do not approve or reject the authorization request"
        in lower
    )


def test_user_prompt_explicitly_forbids_c1_c4_evaluation() -> None:
    lower = CLINICAL_NOTES_USER_TEMPLATE.lower()

    assert "do not evaluate c1-c4" in lower


def test_user_prompt_forbids_approval_decision() -> None:
    lower = CLINICAL_NOTES_USER_TEMPLATE.lower()

    assert (
        "do not determine whether authorization should be approved"
        in lower
    )


# =============================================================================
# No Positive Decision Instructions
# =============================================================================


def test_prompt_contains_no_positive_approval_instruction() -> None:
    """
    References to approval are allowed only as prohibitions.

    Protect against accidentally turning extraction into decision logic.
    """

    combined = (
        CLINICAL_NOTES_SYSTEM_PROMPT
        + "\n"
        + CLINICAL_NOTES_USER_TEMPLATE
    ).lower()

    forbidden = (
        "approve if",
        "approve when",
        "return approve",
        "decision: approve",
        "mark as approved",
        "authorization is approved if",
    )

    for instruction in forbidden:
        assert instruction not in combined


def test_prompt_contains_no_rule_thresholds() -> None:
    """
    Thresholds belong to config/rules.yaml and app/rules.

    Extraction prompts must not duplicate policy.
    """

    combined = (
        CLINICAL_NOTES_SYSTEM_PROMPT
        + "\n"
        + CLINICAL_NOTES_USER_TEMPLATE
    ).lower()

    forbidden = (
        "fev1 >=",
        "fev1 >",
        "dlco >=",
        "dlco >",
        "suvmax >=",
        "suvmax >",
        "pt between",
        "inr between",
        "ptt between",
    )

    for threshold in forbidden:
        assert threshold not in combined


# =============================================================================
# Immutability
# =============================================================================


def test_clinical_notes_prompt_is_frozen() -> None:
    with pytest.raises(
        ValidationError,
    ):
        CLINICAL_NOTES_EXTRACTION_PROMPT.version = "2"


def test_render_does_not_mutate_prompt() -> None:
    before = (
        CLINICAL_NOTES_EXTRACTION_PROMPT.model_dump()
    )

    CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=(
            "Patient has COPD.\n"
            "Robotic bronchoscopy recommended."
        ),
    )

    after = (
        CLINICAL_NOTES_EXTRACTION_PROMPT.model_dump()
    )

    assert after == before


# =============================================================================
# Determinism
# =============================================================================


def test_same_document_produces_same_prompt() -> None:
    source = (
        "HISTORY AND PHYSICAL\n"
        "Right upper lobe nodule.\n"
        "Robotic bronchoscopy recommended for tissue sampling."
    )

    first = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    second = CLINICAL_NOTES_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert first == second


# =============================================================================
# Empty Input
# =============================================================================


@pytest.mark.parametrize(
    "document_text",
    [
        "",
        " ",
        "    ",
        "\n",
        "\t",
        "\n\t ",
    ],
)
def test_empty_clinical_notes_document_is_rejected(
    document_text: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="document_text must not be empty",
    ):
        CLINICAL_NOTES_EXTRACTION_PROMPT.render(
            document_text=document_text,
        )