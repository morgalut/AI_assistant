"""
Unit tests for app.extraction.prompts.prior_auth.

These tests verify the document-specific extraction prompt used for
Prior Authorization request forms.

Boundary under test:

    Prior Authorization document
              ↓
    PRIOR_AUTH_EXTRACTION_PROMPT
              ↓
       structured extraction

The prompt may request facts from the document.

It must never:

- make an authorization decision;
- evaluate C1-C4;
- infer missing CPT codes;
- infer diagnosis codes;
- use information from other documents;
- convert missing information into clinically meaningful defaults.

No LLM provider is called by these tests.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.extraction.prompts.base import ExtractionPrompt
from app.extraction.prompts.prior_auth import (
    PRIOR_AUTH_EXTRACTION_PROMPT,
    PRIOR_AUTH_PROMPT_VERSION,
    PRIOR_AUTH_SYSTEM_PROMPT,
    PRIOR_AUTH_USER_TEMPLATE,
)


# =============================================================================
# Basic Contract
# =============================================================================


def test_prior_auth_prompt_is_extraction_prompt() -> None:
    assert isinstance(
        PRIOR_AUTH_EXTRACTION_PROMPT,
        ExtractionPrompt,
    )


def test_prior_auth_prompt_version_is_preserved() -> None:
    assert PRIOR_AUTH_EXTRACTION_PROMPT.version == (
        PRIOR_AUTH_PROMPT_VERSION
    )


def test_prior_auth_prompt_version_is_two() -> None:
    assert PRIOR_AUTH_PROMPT_VERSION == "2"


def test_prior_auth_prompt_uses_expected_system_prompt() -> None:
    assert PRIOR_AUTH_EXTRACTION_PROMPT.system == (
        PRIOR_AUTH_SYSTEM_PROMPT
    )


def test_prior_auth_prompt_uses_expected_user_template() -> None:
    assert PRIOR_AUTH_EXTRACTION_PROMPT.user_template == (
        PRIOR_AUTH_USER_TEMPLATE
    )


# =============================================================================
# Template Structure
# =============================================================================


def test_user_template_contains_exactly_one_document_placeholder() -> None:
    assert (
        PRIOR_AUTH_USER_TEMPLATE.count(
            "{document_text}"
        )
        == 1
    )


def test_prior_auth_prompt_can_render_document() -> None:
    source = (
        "Patient: Margaret A. Johnson\n"
        "MRN: 847291\n"
        "Procedure: Robotic-Assisted Transbronchial Lung Biopsy\n"
        "CPT: 31629"
    )

    rendered = PRIOR_AUTH_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered


def test_document_is_inserted_exactly_once() -> None:
    source = (
        "Patient: Margaret A. Johnson\n"
        "MRN: 847291"
    )

    rendered = PRIOR_AUTH_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert rendered.count(source) == 1


# =============================================================================
# Source Preservation
# =============================================================================


def test_render_preserves_patient_identifier() -> None:
    rendered = PRIOR_AUTH_EXTRACTION_PROMPT.render(
        document_text="MRN: 847291",
    )

    assert "MRN: 847291" in rendered


def test_render_preserves_procedure_name() -> None:
    procedure = (
        "Robotic-Assisted Transbronchial Lung Biopsy"
    )

    rendered = PRIOR_AUTH_EXTRACTION_PROMPT.render(
        document_text=f"Procedure: {procedure}",
    )

    assert procedure in rendered


def test_render_preserves_cpt_codes() -> None:
    source = "CPT Codes: 31629, 31632, 77012"

    rendered = PRIOR_AUTH_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert source in rendered
    assert "31629" in rendered
    assert "31632" in rendered
    assert "77012" in rendered


def test_render_preserves_diagnosis_code() -> None:
    source = "Diagnosis: R91.1"

    rendered = PRIOR_AUTH_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    assert "R91.1" in rendered


def test_render_does_not_normalize_source_text() -> None:
    source = (
        "PATIENT: Margaret A. Johnson\n"
        "CPT: 31629\n"
        "Facility: Memorial Medical Center"
    )

    rendered = PRIOR_AUTH_EXTRACTION_PROMPT.render(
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
        "requested procedure name",
        "cpt codes",
        "diagnosis codes",
        "requested procedure date",
        "requesting physician",
        "requested facility",
    ],
)
def test_system_prompt_describes_expected_request_fields(
    expected_term: str,
) -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert expected_term in lower


# =============================================================================
# Grounding
# =============================================================================


def test_prompt_requires_document_grounding() -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert (
        "explicitly documented"
        in lower
    )


def test_prompt_forbids_other_document_information() -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert (
        "do not use facts from other medical documents"
        in lower
    )


def test_prompt_requires_missing_values_to_remain_missing() -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert "missing" in lower

    assert (
        "do not convert missing information"
        in lower
    )


# =============================================================================
# No Code Inference
# =============================================================================


def test_prompt_forbids_cpt_inference() -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert (
        "do not infer a cpt code"
        in lower
    )


def test_prompt_forbids_diagnosis_code_inference() -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert (
        "do not infer a diagnosis code"
        in lower
    )


def test_prompt_forbids_procedure_inference_from_cpt() -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert (
        "do not infer a procedure name from a cpt code"
        in lower
    )


# =============================================================================
# Decision Isolation
# =============================================================================


def test_prompt_forbids_authorization_decision() -> None:
    system_lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()
    user_lower = PRIOR_AUTH_USER_TEMPLATE.lower()

    assert (
        "do not determine whether authorization criteria are satisfied"
        in system_lower
    )

    assert (
        "do not determine whether the authorization should be approved"
        in user_lower
    )


def test_prompt_does_not_ask_llm_to_evaluate_c1_c4() -> None:
    """
    C1-C4 belong to the deterministic rule engine.

    The prompt may mention them only as prohibited behavior.
    """

    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert (
        "do not determine whether authorization criteria are satisfied"
        in lower
    )


def test_prompt_does_not_contain_approval_instruction() -> None:
    """
    Guard against accidentally changing the extraction prompt into a
    decision-making prompt.

    Some occurrences of "approve" are legitimate when explicitly negated.
    Therefore we check dangerous imperative phrases rather than banning the
    word itself.
    """

    lower = (
        PRIOR_AUTH_SYSTEM_PROMPT
        + "\n"
        + PRIOR_AUTH_USER_TEMPLATE
    ).lower()

    forbidden_instructions = (
        "approve the case",
        "approve if",
        "approve when",
        "return approve",
        "decision: approve",
        "determine approval status",
    )

    for instruction in forbidden_instructions:
        assert instruction not in lower


# =============================================================================
# Prompt Object Immutability
# =============================================================================


def test_prior_auth_prompt_is_frozen() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PRIOR_AUTH_EXTRACTION_PROMPT.version = "999"


def test_render_does_not_mutate_prompt() -> None:
    before = (
        PRIOR_AUTH_EXTRACTION_PROMPT.model_dump()
    )

    PRIOR_AUTH_EXTRACTION_PROMPT.render(
        document_text=(
            "Patient: Margaret A. Johnson\n"
            "CPT: 31629"
        ),
    )

    after = (
        PRIOR_AUTH_EXTRACTION_PROMPT.model_dump()
    )

    assert after == before


# =============================================================================
# Determinism
# =============================================================================


def test_same_document_produces_same_prompt() -> None:
    source = (
        "Patient: Margaret A. Johnson\n"
        "MRN: 847291\n"
        "Procedure: Robotic-Assisted Transbronchial Lung Biopsy\n"
        "CPT: 31629"
    )

    first = PRIOR_AUTH_EXTRACTION_PROMPT.render(
        document_text=source,
    )

    second = PRIOR_AUTH_EXTRACTION_PROMPT.render(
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
        "\n",
        "\t",
        "\n\t ",
    ],
)
def test_empty_prior_auth_document_is_rejected(
    document_text: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="document_text must not be empty",
    ):
        PRIOR_AUTH_EXTRACTION_PROMPT.render(
            document_text=document_text,
        )

def test_prompt_keeps_mbi_member_id_separate_from_mrn() -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert "medicare beneficiary identifier" in lower
    assert "member_id" in lower
    assert "mrn = null" in lower
    assert "never copy medicare id/mbi" in lower


def test_prompt_forbids_dob_inference_from_age() -> None:
    lower = PRIOR_AUTH_SYSTEM_PROMPT.lower()

    assert "populate `date_of_birth` only from an explicitly documented dob" in lower
    assert "never" in lower
    assert "infer dob from the patient's age" in lower
