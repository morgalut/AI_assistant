"""
Domain models for medical case documents.

This module defines the application's canonical representation of:

1. Documents received by the system.
2. Document types supported by the current PA workflow.
3. Parsed pages produced by a PDF parser.
4. Parsed documents passed to the extraction layer.
5. Parsing quality and status.

Important architectural rule:

    Domain models must not depend on infrastructure.

Therefore this file must NOT import or know about:

- PyMuPDF
- pdfplumber
- OpenAI / Anthropic
- FastAPI
- filesystem implementations
- database implementations

Infrastructure adapters convert their results into these domain models.
"""

from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Document Types
# ---------------------------------------------------------------------------


class DocumentType(str, Enum):
    """
    Supported document types for the current Prior Authorization workflow.

    Keeping this as an enum prevents arbitrary strings from spreading through
    the application.

    UNKNOWN is intentional. A document may enter the system before it has been
    classified successfully.
    """

    PRIOR_AUTH = "PRIOR_AUTH"
    CLINICAL_NOTES = "CLINICAL_NOTES"
    CT_CHEST = "CT_CHEST"
    LAB_RESULTS = "LAB_RESULTS"
    PFT = "PFT"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# Document Lifecycle
# ---------------------------------------------------------------------------


class DocumentStatus(str, Enum):
    """
    Processing state of an individual document.

    This is different from the overall case/run status.

    Example:

        RECEIVED
            ↓
        CLASSIFIED
            ↓
        PARSED

    A document can fail while other documents in the case remain valid.
    """

    RECEIVED = "RECEIVED"
    CLASSIFIED = "CLASSIFIED"
    PARSED = "PARSED"
    FAILED = "FAILED"


# ---------------------------------------------------------------------------
# Parse Quality
# ---------------------------------------------------------------------------


class ParseQuality(str, Enum):
    """
    Quality assessment of text extracted from a document.

    GOOD
        Extraction appears usable.

    DEGRADED
        Text exists but warnings or quality issues were detected.

    UNUSABLE
        Parsing did not produce enough reliable content for extraction.

    UNKNOWN
        Parsing quality has not yet been evaluated.
    """

    GOOD = "GOOD"
    DEGRADED = "DEGRADED"
    UNUSABLE = "UNUSABLE"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# Source Document
# ---------------------------------------------------------------------------


class DocumentEnvelope(BaseModel):
    """
    Metadata representing one document entering the system.

    The envelope does not contain parsed clinical information.

    It identifies the document and connects it to a case.

    Example:

        {
            "document_id": "doc-ct-001",
            "case_id": "PA-2025-847291",
            "filename": "03_CT_Chest_Report.pdf",
            "sha256": "...",
            "document_type": "CT_CHEST",
            "status": "CLASSIFIED"
        }

    sha256 allows duplicate detection and later supports idempotent ingestion.
    """

    document_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier for this document.",
    )

    case_id: str = Field(
        ...,
        min_length=1,
        description="Authorization case to which the document belongs.",
    )

    filename: str = Field(
        ...,
        min_length=1,
        description="Original uploaded filename.",
    )

    sha256: str | None = Field(
        default=None,
        description="SHA-256 digest used for integrity and duplicate detection.",
    )

    document_type: DocumentType = Field(
        default=DocumentType.UNKNOWN,
        description="Classified medical document type.",
    )

    status: DocumentStatus = Field(
        default=DocumentStatus.RECEIVED,
        description="Current processing state of the document.",
    )


# ---------------------------------------------------------------------------
# Parsed Page
# ---------------------------------------------------------------------------


class ParsedPage(BaseModel):
    """
    Text extracted from one PDF page.

    Page-level separation is intentional because later evidence must be
    traceable back to its original document and page.
    """

    page_number: int = Field(
        ...,
        ge=1,
        description="One-based PDF page number.",
    )

    text: str = Field(
        default="",
        description="Text extracted from this page.",
    )

    character_count: int = Field(
        default=0,
        ge=0,
        description="Number of extracted characters on the page.",
    )


# ---------------------------------------------------------------------------
# Parser Warning
# ---------------------------------------------------------------------------


class ParseWarning(BaseModel):
    """
    Non-fatal issue discovered during PDF parsing.

    A warning does not automatically mean the document is unusable.

    Examples:

        EMPTY_PAGE
        LOW_TEXT_VOLUME
        TABLE_EXTRACTION_DEGRADED
    """

    code: str = Field(
        ...,
        min_length=1,
        description="Machine-readable warning code.",
    )

    message: str = Field(
        ...,
        min_length=1,
        description="Human-readable warning description.",
    )

    page_number: int | None = Field(
        default=None,
        ge=1,
        description="Affected page, when applicable.",
    )


# ---------------------------------------------------------------------------
# Parsed Document
# ---------------------------------------------------------------------------


class ParsedDocument(BaseModel):
    """
    Canonical output of the document parsing layer.

    Infrastructure:

        PyMuPDF / pdfplumber

    must convert their implementation-specific results into this model.

    Downstream extraction therefore receives ParsedDocument and does not know
    which PDF library produced it.
    """

    document_id: str = Field(
        ...,
        min_length=1,
        description="Source document identifier.",
    )

    case_id: str = Field(
        ...,
        min_length=1,
        description="Authorization case identifier.",
    )

    document_type: DocumentType = Field(
        ...,
        description="Medical document type.",
    )

    parser_name: str = Field(
        ...,
        min_length=1,
        description="Parser implementation that produced this document.",
    )

    pages: list[ParsedPage] = Field(
        default_factory=list,
        description="Pages extracted from the source document.",
    )

    quality: ParseQuality = Field(
        default=ParseQuality.UNKNOWN,
        description="Overall parsing quality.",
    )

    warnings: list[ParseWarning] = Field(
        default_factory=list,
        description="Non-fatal parsing warnings.",
    )

    requires_fallback: bool = Field(
        default=False,
        description=(
            "Indicates that another parser, OCR, or vision fallback "
            "may be required."
        ),
    )

    @property
    def page_count(self) -> int:
        """Return the number of parsed pages."""

        return len(self.pages)

    @property
    def character_count(self) -> int:
        """Return the total number of extracted characters."""

        return sum(page.character_count for page in self.pages)

    @property
    def full_text(self) -> str:
        """
        Return document text in page order.

        This convenience property can later be consumed by an extraction
        service while preserving ParsedDocument as the real domain object.
        """

        return "\n\n".join(
            page.text
            for page in self.pages
            if page.text
        )


# ---------------------------------------------------------------------------
# Required Documents
# ---------------------------------------------------------------------------


REQUIRED_DOCUMENT_TYPES: frozenset[DocumentType] = frozenset(
    {
        DocumentType.PRIOR_AUTH,
        DocumentType.CLINICAL_NOTES,
        DocumentType.CT_CHEST,
        DocumentType.LAB_RESULTS,
        DocumentType.PFT,
    }
)