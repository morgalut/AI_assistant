"""
Provider-independent structured document extraction contracts.

This module defines the boundary between:

    ParsedDocument
          ↓
    DocumentExtractor
          ↓
    document-specific structured data
          ↓
    ExtractedDocument
          ↓
    case normalization / ClinicalFacts


Architecture:

    app.parsing.base
          │
          ▼
     ParsedDocument
          │
          ▼
    DocumentExtractor
          ▲
          │
    ┌─────┴──────────────┐
    │                    │
LLMExtractor         Future Extractor
    │
    ▼
LLMClient
app.ports.llm


Responsibilities:

- define the structured extraction request;
- define extraction provenance;
- define normalized extraction metadata;
- define the typed extraction result;
- define provider-independent extraction errors;
- define the DocumentExtractor protocol.

This module does NOT:

- call OpenAI;
- build provider-specific requests;
- define medical approval rules;
- evaluate C1-C4;
- make authorization decisions;
- parse PDFs;
- perform cross-document consistency checking;
- convert all documents into final ClinicalFacts.

Document-specific extraction schemas belong in:

    app/extraction/schemas/

Concrete LLM extraction belongs in a later implementation.

Important design rule:

    Missing document information must remain None.

The extraction layer must never fabricate:

    False
    0
    NORMAL
    PASS

for information that is not actually established by the source document.
"""

from __future__ import annotations

from enum import Enum
from typing import (
    Generic,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.domain.documents import DocumentType
from app.parsing.base import ParsedDocument


# =============================================================================
# Generic Schema Type
# =============================================================================


ExtractionSchemaT = TypeVar(
    "ExtractionSchemaT",
    bound=BaseModel,
)


# =============================================================================
# Shared Base Model
# =============================================================================


class ExtractionModel(BaseModel):
    """
    Shared strict model configuration for extraction contracts.

    extra="forbid":
        unexpected fields are rejected.

    frozen=True:
        extraction output becomes an immutable execution artifact.

    This prevents downstream code from silently changing what the extraction
    layer originally returned.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Extraction Status
# =============================================================================


class ExtractionStatus(str, Enum):
    """
    Normalized state of one document extraction.

    SUCCESS:
        Structured output was produced and validated.

    PARTIAL:
        Structured output is valid, but one or more expected fields could not
        be established from the document.

        PARTIAL is not automatically an error.

        Missing fields should remain None and later decision logic may route
        the case to MANUAL_REVIEW.

    FAILED:
        Extraction could not produce valid structured output.

    In normal Python flow, FAILED is usually represented by an exception.
    The enum remains useful for persisted execution/audit artifacts.
    """

    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


# =============================================================================
# Source Provenance
# =============================================================================


class ExtractionSource(ExtractionModel):
    """
    Source location supporting one extracted value.

    Extraction provenance is intentionally page-oriented.

    Example:

        {
            "document_id": "03_CT_Chest_Report",
            "document_type": "CT_CHEST",
            "page_number": 1
        }

    More precise provenance such as text spans can be added later without
    changing the downstream decision architecture.
    """

    document_id: str = Field(
        min_length=1,
    )

    document_type: DocumentType

    page_number: int = Field(
        ge=1,
    )


# =============================================================================
# Extracted Field Provenance
# =============================================================================


class ExtractedFieldReference(ExtractionModel):
    """
    Provenance record for one structured field.

    field_path uses the canonical schema path.

    Examples:

        nodule.lung_rads
        pet.suv_max
        pulmonary_function.fev1_percent_predicted
        coagulation.inr

    source records where the value came from.

    excerpt is optional because retaining raw clinical text has privacy and
    storage implications. The MVP may keep it in-memory without persisting it.
    """

    field_path: str = Field(
        min_length=1,
    )

    source: ExtractionSource

    excerpt: str | None = Field(
        default=None,
        max_length=2000,
    )


# =============================================================================
# Extraction Metadata
# =============================================================================


class ExtractionMetadata(ExtractionModel):
    """
    Technical metadata describing one extraction execution.

    This is deliberately provider-neutral.

    Example:

        {
            "extractor_name": "structured-llm",
            "model": "configured-model",
            "attempt": 1
        }

    provider-specific request objects must not appear here.
    """

    extractor_name: str = Field(
        min_length=1,
    )

    model: str | None = Field(
        default=None,
        min_length=1,
    )

    attempt: int = Field(
        default=1,
        ge=1,
    )


# =============================================================================
# Extraction Request
# =============================================================================


class ExtractionRequest(ExtractionModel):
    """
    Input for structured extraction of one ParsedDocument.

    The document has already passed through:

        filesystem
            ↓
        PDF parser
            ↓
        ParsedDocument

    before reaching this boundary.

    response_schema identifies the document-specific Pydantic model expected
    from extraction.

    Example:

        ExtractionRequest(
            document=parsed_ct,
            response_schema=CTExtraction,
        )

    The extraction implementation must not decide the authorization status.
    """

    document: ParsedDocument

    response_schema: type[BaseModel]

    @model_validator(mode="after")
    def validate_document_type(
        self,
    ) -> "ExtractionRequest":
        """
        Keep the request internally consistent.

        The schema itself is not inspected here because schema-to-document
        mapping belongs in a separate registry/factory.

        This validator intentionally remains minimal.
        """

        if not self.document.document_id:
            raise ValueError(
                "Extraction document_id must not be empty."
            )

        return self


# =============================================================================
# Extracted Document
# =============================================================================


class ExtractedDocument(
    ExtractionModel,
    Generic[ExtractionSchemaT],
):
    """
    Typed structured extraction result for one document.

    Example:

        ExtractedDocument[CTExtraction](
            document_id="03_CT_Chest_Report",
            document_type=DocumentType.CT_CHEST,
            status=ExtractionStatus.SUCCESS,
            data=CTExtraction(...),
            provenance=(...),
            metadata=ExtractionMetadata(...),
        )

    `data` is document-specific structured output.

    Downstream code should consume this validated Pydantic object rather than
    raw LLM text.

    This model intentionally does not contain a decision.
    """

    document_id: str = Field(
        min_length=1,
    )

    document_type: DocumentType

    status: ExtractionStatus

    data: ExtractionSchemaT

    provenance: tuple[
        ExtractedFieldReference,
        ...,
    ] = ()

    metadata: ExtractionMetadata


# =============================================================================
# Extraction Errors
# =============================================================================


class DocumentExtractionError(RuntimeError):
    """
    Base error exposed by the structured extraction layer.

    Higher application layers should depend on this exception hierarchy rather
    than provider-specific exceptions.
    """


class UnsupportedExtractionSchemaError(
    DocumentExtractionError
):
    """
    No extraction schema/strategy exists for the requested document type.
    """


class ExtractionValidationError(
    DocumentExtractionError
):
    """
    Structured output did not satisfy the expected extraction schema.

    Invalid extraction must never continue into:

        consistency
            ↓
        evidence
            ↓
        C1-C4
            ↓
        decision
    """


class ExtractionProviderError(
    DocumentExtractionError
):
    """
    The underlying extraction provider failed.

    Concrete implementations should wrap normalized infrastructure failures
    such as LLMError in this exception when crossing into the extraction
    boundary.
    """


class EmptyExtractionInputError(
    DocumentExtractionError
):
    """
    The ParsedDocument contains no usable text for extraction.

    Normally ParsingQualityEvaluator should prevent this situation before the
    extraction layer is invoked.

    This exception remains as defense-in-depth.
    """


# =============================================================================
# Extractor Port
# =============================================================================


@runtime_checkable
class DocumentExtractor(Protocol):
    """
    Provider-independent structured document extractor.

    Implementations may include:

        LLMDocumentExtractor
        FakeDocumentExtractor
        DeterministicExtractor       [future/specific documents]

    Application code should depend only on this interface.

    The extractor receives a fully parsed document and an explicit expected
    schema.

    It must return validated structured data.
    """

    async def extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractedDocument[BaseModel]:
        """
        Extract structured information from one ParsedDocument.

        Implementations must:

        1. use only the supplied ParsedDocument;
        2. produce schema-constrained output;
        3. preserve document identity;
        4. preserve provenance where available;
        5. normalize provider failures;
        6. never generate the final authorization decision.
        """

        ...