"""
Provider-independent document parsing contracts.

This module defines the boundary between:

    raw medical document bytes/files
            ↓
        document parser
            ↓
      ParsedDocument

Architecture:

    application / ingestion
            │
            ▼
       DocumentParser
            ▲
            │
     ┌──────┴────────┐
     ▼               ▼
 PyMuPDFParser   PDFPlumberParser
 infrastructure infrastructure


Responsibilities:

- define the parser interface;
- define parsed-page representation;
- define parsed-document representation;
- define parser metadata;
- define normalized parser errors.

This module does NOT:

- open PDFs using PyMuPDF;
- open PDFs using pdfplumber;
- perform OCR;
- call an LLM;
- extract medical facts;
- classify C1-C4;
- evaluate approval;
- generate recommendations.

The purpose is Dependency Inversion:

    application
        ↓
    parsing contract
        ↑
    PDF infrastructure
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from app.domain.documents import DocumentType


# =============================================================================
# Shared Base Model
# =============================================================================


class ParsingModel(BaseModel):
    """
    Strict immutable base model for parsing contracts.

    Parsed output should represent a stable snapshot of what the parser
    observed.

    extra="forbid":
        unexpected fields fail validation.

    frozen=True:
        parsed output cannot be silently modified later.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Parser Identity
# =============================================================================


class ParserMetadata(ParsingModel):
    """
    Metadata describing how a document was parsed.

    Example:

        {
            "parser_name": "pymupdf",
            "parser_version": "1",
        }

    parser_version refers to our adapter/contract version, not necessarily
    the underlying third-party library version.
    """

    parser_name: str = Field(
        min_length=1,
    )

    parser_version: str = Field(
        default="1",
        min_length=1,
    )


# =============================================================================
# Parsed Page
# =============================================================================


class ParsedPage(ParsingModel):
    """
    Canonical representation of one parsed PDF page.

    page_number is 1-based because audit/provenance references normally use
    human-readable PDF page numbers.

    text contains the normalized text extracted from the page.

    markdown may contain a layout-preserving representation when available,
    for example tables converted to Markdown.

    Missing layout/Markdown is represented by None rather than fabricated
    content.
    """

    page_number: int = Field(
        ge=1,
    )

    text: str = ""

    markdown: str | None = None

    character_count: int = Field(
        ge=0,
    )


# =============================================================================
# Parsed Document
# =============================================================================


class ParsedDocument(ParsingModel):
    """
    Provider-independent parsed medical document.

    This is the output of the PDF parsing layer.

    Downstream components should depend on ParsedDocument rather than directly
    on PyMuPDF/pdfplumber objects.

    Data flow:

        PDF
          ↓
      parser adapter
          ↓
    ParsedDocument
          ↓
      extraction
          ↓
      ClinicalFacts
    """

    document_id: str = Field(
        min_length=1,
    )

    document_type: DocumentType

    filename: str = Field(
        min_length=1,
    )

    page_count: int = Field(
        ge=1,
    )

    pages: tuple[ParsedPage, ...]

    total_character_count: int = Field(
        ge=0,
    )

    parser: ParserMetadata

    source_path: str | None = None

    @property
    def text(self) -> str:
        """
        Return complete document text in page order.

        Page boundaries remain visible for easier debugging and later
        provenance.

        This is a derived representation only.
        """

        return "\n\n".join(
            page.text
            for page in self.pages
            if page.text
        )

    def page(
        self,
        page_number: int,
    ) -> ParsedPage:
        """
        Return one page by human-readable 1-based page number.

        Raises:
            ValueError:
                When the requested page does not exist.
        """

        for page in self.pages:
            if page.page_number == page_number:
                return page

        raise ValueError(
            f"Page {page_number} does not exist "
            f"in document {self.document_id!r}."
        )


# =============================================================================
# Parser Input
# =============================================================================


class DocumentParseRequest(ParsingModel):
    """
    Input required to parse one medical document.

    The parser receives:

        document_id
        document_type
        file path

    It does not decide the document type itself.

    Classification belongs to ingestion/document classification.
    """

    document_id: str = Field(
        min_length=1,
    )

    document_type: DocumentType

    path: Path


# =============================================================================
# Parsing Errors
# =============================================================================


class DocumentParsingError(RuntimeError):
    """
    Base error exposed by document parsing infrastructure.
    """


class DocumentNotFoundError(DocumentParsingError):
    """
    The requested source document does not exist.
    """


class UnsupportedDocumentError(DocumentParsingError):
    """
    The supplied document cannot be processed by the parser.
    """


class CorruptDocumentError(DocumentParsingError):
    """
    The parser detected a corrupt or unreadable document.
    """


class EmptyDocumentError(DocumentParsingError):
    """
    The PDF contains no readable pages/content.
    """


# =============================================================================
# Parser Port
# =============================================================================


@runtime_checkable
class DocumentParser(Protocol):
    """
    Provider-independent document parser.

    Concrete implementations may include:

        PyMuPDFParser
        PDFPlumberParser
        OCRParser          [future]

    Application code depends only on this protocol.
    """

    async def parse(
        self,
        request: DocumentParseRequest,
    ) -> ParsedDocument:
        """
        Parse one document into the canonical ParsedDocument representation.

        Implementations must normalize library-specific exceptions into the
        parsing error hierarchy defined in this module.
        """

        ...