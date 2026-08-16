"""
Provider-independent extraction prompt contracts.

This module defines the prompt representation used by structured medical
document extraction.

Architecture:

    ParsedDocument
          +
    ExtractionPrompt
          +
    Output Schema
          ↓
    LLMDocumentExtractor
          ↓
    LLMClient
          ↓
    Structured extraction result


Responsibilities:

- define a stable extraction-prompt representation;
- separate prompt content from LLM/provider infrastructure;
- allow each supported document type to own its extraction instructions;
- provide deterministic rendering of document text into the user prompt.

This module does NOT:

- call OpenAI or another LLM provider;
- select an extraction schema;
- determine the document type;
- parse PDFs;
- validate clinical facts;
- build evidence;
- evaluate C1-C4;
- make authorization decisions;
- generate the final clinical reason.

The extraction prompt is intentionally limited to fact extraction.

The LLM must not be asked to approve, reject, or evaluate the authorization
request during document extraction.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


# =============================================================================
# Shared Base Model
# =============================================================================


class ExtractionPromptModel(BaseModel):
    """
    Strict immutable base model for extraction prompt definitions.

    Prompt definitions are configuration-like application objects.

    They should not be mutated during a case run because doing so would make
    extraction behavior dependent on execution history.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Extraction Prompt
# =============================================================================


class ExtractionPrompt(ExtractionPromptModel):
    """
    Provider-independent prompt definition for one extraction task.

    system:
        Stable instructions describing the model's role and restrictions.

    user_template:
        Template containing the actual parsed medical document.

        Exactly one ``{document_text}`` placeholder is expected.

    version:
        Application-owned prompt version.

        This is useful for:
        - reproducibility;
        - observability;
        - extraction evaluation;
        - comparing prompt changes.

    Example:

        prompt = ExtractionPrompt(
            system="Extract facts from the supplied CT report.",
            user_template=(
                "Extract the requested structured fields.\\n\\n"
                "DOCUMENT:\\n"
                "{document_text}"
            ),
            version="1",
        )

        rendered = prompt.render(
            document_text="CT CHEST ..."
        )
    """

    system: str = Field(
        min_length=1,
    )

    user_template: str = Field(
        min_length=1,
    )

    version: str = Field(
        default="1",
        min_length=1,
    )

    def render(
        self,
        *,
        document_text: str,
    ) -> str:
        """
        Render the user message for one parsed document.

        This method performs presentation only.

        It deliberately does not:
        - truncate the document;
        - summarize the document;
        - normalize clinical terminology;
        - infer missing information;
        - alter medical values.

        Those behaviors must not be hidden inside prompt rendering.

        Raises:
            ValueError:
                If document_text is empty or whitespace-only.

                If the configured template does not contain exactly one
                ``{document_text}`` placeholder.
        """

        if not document_text.strip():
            raise ValueError(
                "document_text must not be empty."
            )

        placeholder = "{document_text}"

        placeholder_count = self.user_template.count(
            placeholder
        )

        if placeholder_count != 1:
            raise ValueError(
                "Extraction prompt user_template must contain exactly one "
                "{document_text} placeholder."
            )

        return self.user_template.replace(
            placeholder,
            document_text,
        )


# =============================================================================
# Shared Extraction System Instruction
# =============================================================================


BASE_EXTRACTION_SYSTEM_PROMPT = """
You extract structured facts from a supplied medical document.

The document is the only source of truth for this extraction task.

Use only information explicitly supported by the supplied document.

Do not:
- make an authorization decision;
- approve or reject the case;
- evaluate approval criteria;
- infer undocumented clinical facts;
- invent missing values;
- use outside medical knowledge to fill missing information;
- change measurements or clinical values;
- generate new medical recommendations.

If a requested value is not supported by the document, represent it using
the null or unknown representation allowed by the requested output schema.

Preserve clinically meaningful values and terminology as documented.

Patient-identity safety rules:
- actively look for an explicitly labeled DOB, Date of Birth, or Birth Date field;
- populate date_of_birth only from that explicitly documented patient DOB;
- never calculate or infer date_of_birth from age;
- never use encounter date, service date, requested date, authorization date,
  report date, specimen date, signature date, or another non-DOB date as date_of_birth;
- populate mrn only from an identifier explicitly labeled MRN, Medical Record Number,
  or an unambiguous equivalent medical-record identifier;
- never map an insurance/member identifier, Medicare ID/MBI, beneficiary ID,
  subscriber ID, policy number, authorization/tracking number, accession number,
  or document identifier into mrn;
- when an identity field is not explicitly established, return null rather than
  deriving it from another identity field.

Return only the structured output required by the supplied response schema.
""".strip()


# =============================================================================
# Shared User Template
# =============================================================================


BASE_EXTRACTION_USER_TEMPLATE = """
Extract the requested structured information from the medical document below.

Only facts supported by this document may appear in the structured output.

MEDICAL DOCUMENT
----------------
{document_text}
""".strip()