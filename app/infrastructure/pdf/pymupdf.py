"""
PyMuPDF implementation of the DocumentParser port.

This module is the concrete infrastructure adapter responsible for converting
a PDF file into the provider-independent ParsedDocument model.

Architecture:

    DocumentParseRequest
            │
            ▼
      PyMuPDFParser
            │
            │  PyMuPDF / fitz
            ▼
       PDF filesystem
            │
            ▼
      ParsedDocument
            │
            ▼
    ParsingQualityEvaluator
            │
            ▼
         Extraction


Important architectural boundary:

    app/parsing/base.py
        defines WHAT parsing means.

    app/infrastructure/pdf/pymupdf.py
        defines HOW a PDF is parsed with PyMuPDF.

No application, extraction, evidence, or rule component should import
PyMuPDF directly.

This module does NOT:

- classify medical documents;
- extract clinical facts;
- call an LLM;
- perform OCR;
- evaluate parsing quality;
- calculate C1-C4;
- make authorization decisions.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import fitz

from app.parsing.base import (
    CorruptDocumentError,
    DocumentNotFoundError,
    DocumentParseRequest,
    DocumentParser,
    EmptyDocumentError,
    ParsedDocument,
    ParsedPage,
    ParserMetadata,
    UnsupportedDocumentError,
)


# =============================================================================
# Constants
# =============================================================================


PARSER_NAME = "pymupdf"
PARSER_VERSION = "2"


# =============================================================================
# Parser
# =============================================================================


class PyMuPDFParser:
    """
    PyMuPDF implementation of DocumentParser.

    PyMuPDF is synchronous.

    The public parsing contract is asynchronous because the complete
    application pipeline performs external I/O and LLM calls asynchronously.

    Therefore blocking PDF work is moved to a worker thread with:

        asyncio.to_thread(...)

    This prevents PDF parsing from blocking the FastAPI event loop.
    """

    @property
    def parser_name(self) -> str:
        """Return the stable parser adapter identifier."""

        return PARSER_NAME

    async def parse(
        self,
        request: DocumentParseRequest,
    ) -> ParsedDocument:
        """
        Parse one PDF into the canonical ParsedDocument representation.

        Raises normalized parsing-domain exceptions instead of exposing
        PyMuPDF-specific exceptions to higher layers.
        """

        return await asyncio.to_thread(
            self._parse_sync,
            request,
        )

    def _parse_sync(
        self,
        request: DocumentParseRequest,
    ) -> ParsedDocument:
        """
        Synchronous implementation executed outside the event loop.
        """

        path = request.path

        self._validate_source(path)

        pdf: Any | None = None

        try:
            pdf = fitz.open(path)

            self._validate_pdf(pdf, path)

            pages = self._extract_pages(pdf)

            if not pages:
                raise EmptyDocumentError(
                    f"PDF contains no pages: {path}"
                )

            total_character_count = sum(
                page.character_count
                for page in pages
            )

            return ParsedDocument(
                document_id=request.document_id,
                document_type=request.document_type,
                filename=path.name,
                page_count=len(pages),
                pages=tuple(pages),
                total_character_count=total_character_count,
                parser=ParserMetadata(
                    parser_name=PARSER_NAME,
                    parser_version=PARSER_VERSION,
                ),
                source_path=str(path),
            )

        except (
            DocumentNotFoundError,
            UnsupportedDocumentError,
            EmptyDocumentError,
            CorruptDocumentError,
        ):
            raise

        except Exception as exc:
            raise self._normalize_exception(
                exc,
                path,
            ) from exc

        finally:
            if pdf is not None:
                try:
                    pdf.close()
                except Exception:
                    # Closing failure must not replace the original
                    # parsing result/error.
                    pass

    # =========================================================================
    # Source Validation
    # =========================================================================

    def _validate_source(
        self,
        path: Path,
    ) -> None:
        """
        Validate the source before calling PyMuPDF.

        We deliberately perform these checks ourselves so callers receive
        predictable project-specific errors.
        """

        if not path.exists():
            raise DocumentNotFoundError(
                f"Document does not exist: {path}"
            )

        if not path.is_file():
            raise UnsupportedDocumentError(
                f"Document path is not a file: {path}"
            )

        if path.suffix.lower() != ".pdf":
            raise UnsupportedDocumentError(
                "PyMuPDFParser currently supports PDF files only: "
                f"{path}"
            )

    # =========================================================================
    # PDF Validation
    # =========================================================================

    def _validate_pdf(
        self,
        pdf: Any,
        path: Path,
    ) -> None:
        """
        Validate the opened PyMuPDF document.

        An encrypted document cannot be processed safely without an explicit
        password-handling design, which is outside the current MVP.
        """

        if getattr(pdf, "needs_pass", False):
            raise UnsupportedDocumentError(
                f"Password-protected PDF is not supported: {path}"
            )

        page_count = getattr(
            pdf,
            "page_count",
            0,
        )

        if page_count <= 0:
            raise EmptyDocumentError(
                f"PDF contains no pages: {path}"
            )

    # =========================================================================
    # Page Extraction
    # =========================================================================

    def _extract_pages(
        self,
        pdf: Any,
    ) -> list[ParsedPage]:
        """
        Extract text page-by-page.

        Page-level extraction is intentional.

        We must preserve:

            clinical fact
                ↓
            extracted evidence
                ↓
            document
                ↓
            page

        rather than flattening the entire PDF immediately into one string.
        """

        pages: list[ParsedPage] = []

        for zero_based_index in range(
            pdf.page_count
        ):
            page = pdf.load_page(
                zero_based_index
            )

            text = self._extract_page_text(
                page
            )

            pages.append(
                ParsedPage(
                    page_number=zero_based_index + 1,
                    text=text,
                    markdown=None,
                    character_count=len(text),
                )
            )

        return pages

    def _extract_page_text(
        self,
        page: Any,
    ) -> str:
        """
        Extract and minimally normalize text from one PDF page.

        Do not aggressively normalize clinical text here.

        Parsing should preserve source content as closely as practical.
        Semantic normalization belongs to the extraction layer.
        """

        raw_text = page.get_text(
            "text"
        )

        if not raw_text:
            return ""

        return self._normalize_text(
            raw_text
        )

    @staticmethod
    def _normalize_text(
        text: str,
    ) -> str:
        """
        Apply only technical text normalization.

        Current normalization:

        - normalize CRLF/CR to LF;
        - remove trailing whitespace from individual lines;
        - remove surrounding blank space.

        We deliberately do NOT:

        - lowercase clinical text;
        - rewrite medical terminology;
        - combine medical values;
        - remove punctuation;
        - rewrite or normalize dates;
        - infer missing text.

        Identity labels and date punctuation must survive byte-for-byte except
        for newline and trailing-whitespace normalization.
        """

        normalized = (
            text
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )

        normalized_lines = [
            line.rstrip()
            for line in normalized.split("\n")
        ]

        return "\n".join(
            normalized_lines
        ).strip()

    # =========================================================================
    # Error Normalization
    # =========================================================================

    def _normalize_exception(
        self,
        exc: Exception,
        path: Path,
    ) -> Exception:
        """
        Convert PyMuPDF/library failures into project-level parsing errors.

        Higher layers must not need knowledge of fitz exception classes.
        """

        message = str(exc).lower()

        corrupt_signals = (
            "cannot open",
            "cannot recognize",
            "broken document",
            "malformed",
            "xref",
            "syntax error",
            "format error",
        )

        if any(
            signal in message
            for signal in corrupt_signals
        ):
            return CorruptDocumentError(
                f"Unable to parse PDF because it appears "
                f"corrupt or malformed: {path}"
            )

        return CorruptDocumentError(
            f"Unable to parse PDF document: {path}"
        )


# =============================================================================
# Architectural Assertion
# =============================================================================


def _assert_protocol_compatibility() -> None:
    """
    Development-time structural assertion.

    DocumentParser is runtime_checkable, therefore the adapter should satisfy
    the protocol without inheriting from it.
    """

    parser = PyMuPDFParser()

    if not isinstance(
        parser,
        DocumentParser,
    ):
        raise TypeError(
            "PyMuPDFParser does not satisfy DocumentParser."
        )


_assert_protocol_compatibility()