"""
Unit tests for app.extraction.prompts.base.

These tests verify the provider-independent extraction prompt contract.

Boundary under test:

    ExtractionPrompt
          │
          ▼
       render()
          │
          ▼
    deterministic user message

These tests do NOT:

- call an LLM;
- depend on OpenAI;
- select document schemas;
- parse PDFs;
- evaluate C1-C4;
- make authorization decisions.

The design requires document-specific structured extraction while keeping
authorization decisions deterministic and outside the LLM extraction stage.
"""

import pytest
from pydantic import ValidationError

from app.extraction.prompts.base import (
    BASE_EXTRACTION_SYSTEM_PROMPT,
    BASE_EXTRACTION_USER_TEMPLATE,
    ExtractionPrompt,
)


# =============================================================================
# Construction
# =============================================================================


def test_valid_prompt_can_be_created() -> None:
    prompt = ExtractionPrompt(
        system="Extract structured facts.",
        user_template=(
            "DOCUMENT\n"
            "{document_text}"
        ),
        version="1",
    )

    assert prompt.system == "Extract structured facts."

    assert prompt.user_template == (
        "DOCUMENT\n"
        "{document_text}"
    )

    assert prompt.version == "1"


def test_default_version_is_one() -> None:
    prompt = ExtractionPrompt(
        system="Extract structured facts.",
        user_template="{document_text}",
    )

    assert prompt.version == "1"


# =============================================================================
# Strictness
# =============================================================================


def test_prompt_rejects_extra_fields() -> None:
    with pytest.raises(
        ValidationError,
    ):
        ExtractionPrompt(
            system="Extract facts.",
            user_template="{document_text}",
            unsupported_field="value",
        )


def test_prompt_is_frozen() -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template="{document_text}",
    )

    with pytest.raises(
        ValidationError,
    ):
        prompt.version = "2"


def test_empty_system_prompt_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
    ):
        ExtractionPrompt(
            system="",
            user_template="{document_text}",
        )


def test_empty_user_template_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
    ):
        ExtractionPrompt(
            system="Extract facts.",
            user_template="",
        )


def test_empty_version_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
    ):
        ExtractionPrompt(
            system="Extract facts.",
            user_template="{document_text}",
            version="",
        )


# =============================================================================
# Rendering
# =============================================================================


def test_render_inserts_document_text() -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template=(
            "INPUT:\n"
            "{document_text}"
        ),
    )

    result = prompt.render(
        document_text="CT CHEST REPORT",
    )

    assert result == (
        "INPUT:\n"
        "CT CHEST REPORT"
    )


def test_render_preserves_clinical_text() -> None:
    """
    Prompt rendering must not alter medical content.

    Semantic normalization belongs elsewhere.
    """

    source = (
        "Lung-RADS 4B\n"
        "Nodule: 18 x 15 mm\n"
        "SUVmax: 4.2\n"
        "FEV1: 62%"
    )

    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template=(
            "DOCUMENT:\n"
            "{document_text}"
        ),
    )

    result = prompt.render(
        document_text=source,
    )

    assert "Lung-RADS 4B" in result
    assert "18 x 15 mm" in result
    assert "SUVmax: 4.2" in result
    assert "FEV1: 62%" in result


def test_render_does_not_lowercase_document() -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template="{document_text}",
    )

    result = prompt.render(
        document_text="FEV1 DLCO Lung-RADS RUL",
    )

    assert result == "FEV1 DLCO Lung-RADS RUL"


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
def test_empty_document_text_is_rejected(
    document_text: str,
) -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template="{document_text}",
    )

    with pytest.raises(
        ValueError,
        match="document_text must not be empty",
    ):
        prompt.render(
            document_text=document_text,
        )


# =============================================================================
# Placeholder Contract
# =============================================================================


def test_missing_document_placeholder_is_rejected() -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template="No document placeholder.",
    )

    with pytest.raises(
        ValueError,
        match="exactly one",
    ):
        prompt.render(
            document_text="Medical document",
        )


def test_duplicate_document_placeholder_is_rejected() -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template=(
            "{document_text}\n"
            "{document_text}"
        ),
    )

    with pytest.raises(
        ValueError,
        match="exactly one",
    ):
        prompt.render(
            document_text="Medical document",
        )


def test_exactly_one_document_placeholder_is_allowed() -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template=(
            "BEGIN\n"
            "{document_text}\n"
            "END"
        ),
    )

    result = prompt.render(
        document_text="Medical document",
    )

    assert result == (
        "BEGIN\n"
        "Medical document\n"
        "END"
    )


# =============================================================================
# Determinism
# =============================================================================


def test_same_input_produces_same_rendered_prompt() -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template=(
            "DOCUMENT\n"
            "{document_text}"
        ),
    )

    first = prompt.render(
        document_text="CT REPORT",
    )

    second = prompt.render(
        document_text="CT REPORT",
    )

    assert first == second


def test_render_does_not_mutate_prompt() -> None:
    prompt = ExtractionPrompt(
        system="Extract facts.",
        user_template="{document_text}",
        version="1",
    )

    before = prompt.model_dump()

    prompt.render(
        document_text="Clinical content",
    )

    assert prompt.model_dump() == before


# =============================================================================
# Base Prompt Content
# =============================================================================


def test_base_system_prompt_requires_source_grounding() -> None:
    """
    The extraction LLM must be constrained to the supplied document.
    """

    lower = BASE_EXTRACTION_SYSTEM_PROMPT.lower()

    assert "only source of truth" in lower

    assert (
        "use only information explicitly supported"
        in lower
    )


def test_base_system_prompt_forbids_authorization_decision() -> None:
    """
    The design explicitly separates extraction from authorization logic.
    """

    lower = BASE_EXTRACTION_SYSTEM_PROMPT.lower()

    assert "do not" in lower
    assert "authorization decision" in lower
    assert "approve or reject" in lower
    assert "evaluate approval criteria" in lower


def test_base_system_prompt_forbids_inventing_missing_values() -> None:
    lower = BASE_EXTRACTION_SYSTEM_PROMPT.lower()

    assert "invent missing values" in lower

    assert (
        "infer undocumented clinical facts"
        in lower
    )


def test_base_system_prompt_requires_structured_output() -> None:
    lower = BASE_EXTRACTION_SYSTEM_PROMPT.lower()

    assert "structured output" in lower

    assert "response schema" in lower


def test_base_user_template_contains_document_placeholder() -> None:
    assert (
        BASE_EXTRACTION_USER_TEMPLATE.count(
            "{document_text}"
        )
        == 1
    )


def test_base_prompt_can_render_realistic_medical_text() -> None:
    prompt = ExtractionPrompt(
        system=BASE_EXTRACTION_SYSTEM_PROMPT,
        user_template=BASE_EXTRACTION_USER_TEMPLATE,
        version="1",
    )

    document_text = (
        "CT CHEST REPORT\n"
        "Right upper lobe nodule measuring 18 x 15 mm.\n"
        "Lung-RADS 4B."
    )

    rendered = prompt.render(
        document_text=document_text,
    )

    assert document_text in rendered

    assert (
        rendered.count(document_text)
        == 1
    )


# =============================================================================
# Decision Isolation
# =============================================================================


def test_prompt_contract_has_no_decision_field() -> None:
    """
    The prompt definition itself must not carry authorization state.

    Status belongs to the deterministic rule pipeline, not extraction.
    """

    prompt = ExtractionPrompt(
        system=BASE_EXTRACTION_SYSTEM_PROMPT,
        user_template=BASE_EXTRACTION_USER_TEMPLATE,
    )

    assert not hasattr(
        prompt,
        "decision",
    )

    assert not hasattr(
        prompt,
        "status",
    )

    assert not hasattr(
        prompt,
        "approved",
    )

    assert not hasattr(
        prompt,
        "criteria",
    )