"""
Registry for document-specific structured extraction definitions.

This module maps each supported medical DocumentType to the exact:

    extraction prompt
    +
    structured response schema

required by the extraction pipeline.

Architecture:

    DocumentType
         │
         ▼
    ExtractionRegistry
         │
         ├──────────────► ExtractionPrompt
         │
         └──────────────► response schema
                              │
                              ▼
                       LLMDocumentExtractor


Responsibilities:

- define the prompt/schema pair for each supported document type;
- provide deterministic lookup by DocumentType;
- reject unsupported or UNKNOWN document types;
- centralize extraction routing in one place.

This module does NOT:

- parse PDFs;
- call an LLM;
- construct provider-specific requests;
- extract clinical facts itself;
- evaluate parsing quality;
- perform consistency checking;
- build evidence;
- evaluate C1-C4;
- make authorization decisions;
- generate the final clinical explanation.

Important design rule:

    Document-type routing must be explicit.

The LLM must never decide which extraction schema should be used.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from pydantic import BaseModel, ConfigDict

from app.domain.documents import DocumentType
from app.extraction.base import UnsupportedExtractionSchemaError
from app.extraction.prompts.base import ExtractionPrompt
from app.extraction.prompts.clinical_notes import (
    CLINICAL_NOTES_EXTRACTION_PROMPT,
)
from app.extraction.prompts.ct import CT_EXTRACTION_PROMPT
from app.extraction.prompts.labs import LABS_EXTRACTION_PROMPT
from app.extraction.prompts.pft import PFT_EXTRACTION_PROMPT
from app.extraction.prompts.prior_auth import (
    PRIOR_AUTH_EXTRACTION_PROMPT,
)
from app.extraction.schemas.clinical_notes import (
    ClinicalNotesExtraction,
)
from app.extraction.schemas.ct import CTExtraction
from app.extraction.schemas.labs import LaboratoryExtraction
from app.extraction.schemas.pft import PulmonaryFunctionExtraction
from app.extraction.schemas.prior_auth import PriorAuthExtraction


# =============================================================================
# Extraction Definition
# =============================================================================


class ExtractionDefinition(BaseModel):
    """
    Complete extraction configuration for one medical document type.

    The definition contains only application-level configuration:

        document type
        prompt
        response schema

    It deliberately contains no provider or model configuration.

    Example:

        ExtractionDefinition(
            document_type=DocumentType.CT_CHEST,
            prompt=CT_EXTRACTION_PROMPT,
            response_schema=CTExtraction,
        )
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    document_type: DocumentType

    prompt: ExtractionPrompt

    response_schema: type[BaseModel]


# =============================================================================
# Registry Definitions
# =============================================================================


_EXTRACTION_DEFINITIONS: Mapping[
    DocumentType,
    ExtractionDefinition,
] = MappingProxyType(
    {
        DocumentType.PRIOR_AUTH: ExtractionDefinition(
            document_type=DocumentType.PRIOR_AUTH,
            prompt=PRIOR_AUTH_EXTRACTION_PROMPT,
            response_schema=PriorAuthExtraction,
        ),
        DocumentType.CLINICAL_NOTES: ExtractionDefinition(
            document_type=DocumentType.CLINICAL_NOTES,
            prompt=CLINICAL_NOTES_EXTRACTION_PROMPT,
            response_schema=ClinicalNotesExtraction,
        ),
        DocumentType.CT_CHEST: ExtractionDefinition(
            document_type=DocumentType.CT_CHEST,
            prompt=CT_EXTRACTION_PROMPT,
            response_schema=CTExtraction,
        ),
        DocumentType.LAB_RESULTS: ExtractionDefinition(
            document_type=DocumentType.LAB_RESULTS,
            prompt=LABS_EXTRACTION_PROMPT,
            response_schema=LaboratoryExtraction,
        ),
        DocumentType.PFT: ExtractionDefinition(
            document_type=DocumentType.PFT,
            prompt=PFT_EXTRACTION_PROMPT,
            response_schema=PulmonaryFunctionExtraction,
        ),
    }
)


# =============================================================================
# Public Registry API
# =============================================================================


def get_extraction_definition(
    document_type: DocumentType,
) -> ExtractionDefinition:
    """
    Return the extraction definition for a supported document type.

    Args:
        document_type:
            Canonical medical document type.

    Returns:
        ExtractionDefinition containing the exact prompt and structured
        response schema required for that document.

    Raises:
        UnsupportedExtractionSchemaError:
            If the document type is UNKNOWN or has no registered extraction
            definition.

    The lookup is deterministic.

    It performs no LLM call and contains no fallback behavior.
    """

    try:
        return _EXTRACTION_DEFINITIONS[
            document_type
        ]

    except KeyError as exc:
        raise UnsupportedExtractionSchemaError(
            "No structured extraction definition is registered for "
            f"document type {document_type.value!r}."
        ) from exc


def get_extraction_prompt(
    document_type: DocumentType,
) -> ExtractionPrompt:
    """
    Return only the extraction prompt for a document type.

    This is a convenience function for callers that do not need the complete
    definition.
    """

    return get_extraction_definition(
        document_type
    ).prompt


def get_extraction_schema(
    document_type: DocumentType,
) -> type[BaseModel]:
    """
    Return only the structured response schema for a document type.

    The returned object is the Pydantic model class itself, not an instance.
    """

    return get_extraction_definition(
        document_type
    ).response_schema


def supported_document_types() -> tuple[DocumentType, ...]:
    """
    Return all document types supported by structured extraction.

    UNKNOWN is deliberately absent.
    """

    return tuple(
        _EXTRACTION_DEFINITIONS.keys()
    )


def is_extraction_supported(
    document_type: DocumentType,
) -> bool:
    """
    Return whether structured extraction is configured for a document type.

    This helper does not raise for UNKNOWN or future unsupported document
    types.
    """

    return (
        document_type
        in _EXTRACTION_DEFINITIONS
    )