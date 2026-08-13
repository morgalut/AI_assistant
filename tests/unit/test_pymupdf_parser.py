"""
Unit tests for the PyMuPDF DocumentParser adapter.

Target:

    app/infrastructure/pdf/pymupdf.py

These tests verify the infrastructure boundary:

    PDF file
        ↓
    PyMuPDFParser
        ↓
    ParsedDocument

The tests intentionally do NOT test:

- medical fact extraction;
- LLM behavior;
- C1-C4;
- approval decisions;
- real golden-case documents;
- OCR.

Real medical PDFs belong in component/integration tests.
"""

from pathlib import Path

import fitz
import pytest

from app.domain.documents import DocumentType
from app.infrastructure.pdf.pymupdf import (
    PARSER_NAME,
    PARSER_VERSION,
    PyMuPDFParser,
)
from app.parsing.base import (
    CorruptDocumentError,
    DocumentNotFoundError,
    DocumentParseRequest,
    DocumentParser,
    EmptyDocumentError,
    ParsedDocument,
    UnsupportedDocumentError,
)


# =============================================================================
# Helpers
# =============================================================================


def create_pdf(
    path: Path,
    pages: list[str],
) -> Path:
    """
    Create a small real PDF fixture using PyMuPDF.

    This keeps the test independent from the medical packet while still
    exercising the actual PyMuPDF adapter.
    """

    document = fitz.open()

    try:
        for text in pages:
            page = document.new_page()

            if text:
                page.insert_text(
                    (72, 72),
                    text,
                )

        document.save(path)

    finally:
        document.close()

    return path


def make_request(
    path: Path,
    *,
    document_id: str = "ct-001",
    document_type: DocumentType = DocumentType.CT_CHEST,
) -> DocumentParseRequest:
    """
    Build the canonical parser request used by tests.
    """

    return DocumentParseRequest(
        document_id=document_id,
        document_type=document_type,
        path=path,
    )


# =============================================================================
# Protocol
# =============================================================================


def test_pymupdf_parser_implements_document_parser_protocol() -> None:
    """
    The adapter should satisfy the parsing port structurally.

    No inheritance from DocumentParser is required.
    """

    parser = PyMuPDFParser()

    assert isinstance(
        parser,
        DocumentParser,
    )


# =============================================================================
# Parser Identity
# =============================================================================


def test_parser_name_is_pymupdf() -> None:
    parser = PyMuPDFParser()

    assert parser.parser_name == "pymupdf"
    assert parser.parser_name == PARSER_NAME


# =============================================================================
# Valid PDF
# =============================================================================


@pytest.mark.asyncio
async def test_parse_valid_pdf_returns_parsed_document(
    tmp_path: Path,
) -> None:
    """
    A valid PDF should become a canonical ParsedDocument.
    """

    pdf_path = create_pdf(
        tmp_path / "ct.pdf",
        [
            "CT CHEST REPORT",
        ],
    )

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(pdf_path)
    )

    assert isinstance(
        result,
        ParsedDocument,
    )

    assert result.document_id == "ct-001"

    assert (
        result.document_type
        == DocumentType.CT_CHEST
    )

    assert result.filename == "ct.pdf"

    assert result.page_count == 1

    assert len(result.pages) == 1


# =============================================================================
# Extracted Text
# =============================================================================


@pytest.mark.asyncio
async def test_parse_extracts_page_text(
    tmp_path: Path,
) -> None:
    pdf_path = create_pdf(
        tmp_path / "ct.pdf",
        [
            "Right upper lobe pulmonary nodule",
        ],
    )

    result = await PyMuPDFParser().parse(
        make_request(pdf_path)
    )

    assert (
        "Right upper lobe pulmonary nodule"
        in result.pages[0].text
    )

    assert (
        "Right upper lobe pulmonary nodule"
        in result.text
    )


# =============================================================================
# Multiple Pages
# =============================================================================


@pytest.mark.asyncio
async def test_parse_preserves_multiple_pages(
    tmp_path: Path,
) -> None:
    """
    Page provenance must survive parsing.

    This is important because later evidence should be traceable to:

        evidence
            ↓
        fact
            ↓
        document
            ↓
        page
    """

    pdf_path = create_pdf(
        tmp_path / "clinical.pdf",
        [
            "Clinical history",
            "Assessment and plan",
            "Procedure recommendation",
        ],
    )

    result = await PyMuPDFParser().parse(
        make_request(
            pdf_path,
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
        )
    )

    assert result.page_count == 3

    assert [
        page.page_number
        for page in result.pages
    ] == [
        1,
        2,
        3,
    ]

    assert "Clinical history" in result.pages[0].text

    assert "Assessment and plan" in result.pages[1].text

    assert (
        "Procedure recommendation"
        in result.pages[2].text
    )


# =============================================================================
# Character Counts
# =============================================================================


@pytest.mark.asyncio
async def test_character_counts_are_calculated(
    tmp_path: Path,
) -> None:
    pdf_path = create_pdf(
        tmp_path / "labs.pdf",
        [
            "PT 12.1",
            "INR 1.0",
        ],
    )

    result = await PyMuPDFParser().parse(
        make_request(
            pdf_path,
            document_id="labs-001",
            document_type=DocumentType.LAB_RESULTS,
        )
    )

    expected_total = sum(
        page.character_count
        for page in result.pages
    )

    assert result.total_character_count == expected_total

    for page in result.pages:
        assert page.character_count == len(page.text)


# =============================================================================
# Parser Metadata
# =============================================================================


@pytest.mark.asyncio
async def test_parser_metadata_is_preserved(
    tmp_path: Path,
) -> None:
    pdf_path = create_pdf(
        tmp_path / "pft.pdf",
        [
            "FEV1 62 percent predicted",
        ],
    )

    result = await PyMuPDFParser().parse(
        make_request(
            pdf_path,
            document_id="pft-001",
            document_type=DocumentType.PFT,
        )
    )

    assert result.parser.parser_name == PARSER_NAME

    assert (
        result.parser.parser_version
        == PARSER_VERSION
    )


# =============================================================================
# Source Path
# =============================================================================


@pytest.mark.asyncio
async def test_source_path_is_preserved(
    tmp_path: Path,
) -> None:
    pdf_path = create_pdf(
        tmp_path / "source.pdf",
        [
            "Source path test",
        ],
    )

    result = await PyMuPDFParser().parse(
        make_request(pdf_path)
    )

    assert result.source_path == str(pdf_path)


# =============================================================================
# Missing File
# =============================================================================


@pytest.mark.asyncio
async def test_missing_pdf_raises_document_not_found(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.pdf"

    parser = PyMuPDFParser()

    with pytest.raises(
        DocumentNotFoundError,
        match="does not exist",
    ):
        await parser.parse(
            make_request(missing)
        )


# =============================================================================
# Directory Instead of File
# =============================================================================


@pytest.mark.asyncio
async def test_directory_is_rejected(
    tmp_path: Path,
) -> None:
    parser = PyMuPDFParser()

    with pytest.raises(
        UnsupportedDocumentError,
        match="not a file",
    ):
        await parser.parse(
            make_request(tmp_path)
        )


# =============================================================================
# Unsupported Extension
# =============================================================================


@pytest.mark.asyncio
async def test_non_pdf_file_is_rejected(
    tmp_path: Path,
) -> None:
    text_file = tmp_path / "document.txt"

    text_file.write_text(
        "Not a PDF",
        encoding="utf-8",
    )

    parser = PyMuPDFParser()

    with pytest.raises(
        UnsupportedDocumentError,
        match="PDF files only",
    ):
        await parser.parse(
            make_request(text_file)
        )


# =============================================================================
# Corrupt PDF
# =============================================================================


@pytest.mark.asyncio
async def test_corrupt_pdf_is_normalized(
    tmp_path: Path,
) -> None:
    """
    PyMuPDF exceptions must not escape the infrastructure boundary.
    """

    corrupt_pdf = tmp_path / "corrupt.pdf"

    corrupt_pdf.write_bytes(
        b"This is not actually a PDF."
    )

    parser = PyMuPDFParser()

    with pytest.raises(
        CorruptDocumentError,
    ):
        await parser.parse(
            make_request(corrupt_pdf)
        )


# =============================================================================
# Empty PDF
# =============================================================================


@pytest.mark.asyncio
async def test_pdf_without_pages_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A PDF containing zero pages must be rejected.

    PyMuPDF itself does not allow us to save a real zero-page PDF:

        ValueError: cannot save with zero pages

    Therefore this test mocks only the PyMuPDF document-opening boundary.

    The purpose is to verify our adapter behavior when the underlying PDF
    library reports a successfully opened document whose page_count is zero.

    We are testing:

        PyMuPDF reports page_count == 0
                    ↓
             PyMuPDFParser
                    ↓
           EmptyDocumentError

    We are NOT testing PyMuPDF's ability to create zero-page PDFs.
    """

    pdf_path = tmp_path / "empty.pdf"

    # The parser validates that the path exists before calling fitz.open().
    pdf_path.write_bytes(b"%PDF-test-placeholder")

    class FakeEmptyDocument:
        """
        Minimal PyMuPDF-like document representing an empty PDF.
        """

        page_count = 0

        def close(self) -> None:
            pass

    def fake_open(*args, **kwargs):
        return FakeEmptyDocument()

    monkeypatch.setattr(
        fitz,
        "open",
        fake_open,
    )

    parser = PyMuPDFParser()

    with pytest.raises(
        EmptyDocumentError,
    ):
        await parser.parse(
            make_request(pdf_path)
        )


# =============================================================================
# Blank Page
# =============================================================================


@pytest.mark.asyncio
async def test_blank_page_is_preserved(
    tmp_path: Path,
) -> None:
    """
    A blank page is different from a document with zero pages.

    The parser preserves it.

    ParsingQualityEvaluator decides later whether the blank content is
    acceptable.
    """

    pdf_path = create_pdf(
        tmp_path / "blank-page.pdf",
        [
            "",
        ],
    )

    result = await PyMuPDFParser().parse(
        make_request(pdf_path)
    )

    assert result.page_count == 1

    assert result.pages[0].page_number == 1

    assert result.pages[0].text == ""

    assert result.pages[0].character_count == 0

    assert result.total_character_count == 0


# =============================================================================
# Text Normalization
# =============================================================================


def test_normalize_text_normalizes_line_endings() -> None:
    raw = (
        "Line one\r\n"
        "Line two\r"
        "Line three\n"
    )

    result = PyMuPDFParser._normalize_text(
        raw
    )

    assert result == (
        "Line one\n"
        "Line two\n"
        "Line three"
    )


def test_normalize_text_removes_trailing_whitespace() -> None:
    raw = (
        "PT 12.1     \n"
        "INR 1.0   \n"
    )

    result = PyMuPDFParser._normalize_text(
        raw
    )

    assert result == (
        "PT 12.1\n"
        "INR 1.0"
    )


def test_normalize_text_does_not_lowercase_medical_text() -> None:
    """
    Semantic medical normalization must not occur in the PDF adapter.
    """

    raw = (
        "FEV1 62%\n"
        "DLCO 58%\n"
        "Lung-RADS 4B"
    )

    result = PyMuPDFParser._normalize_text(
        raw
    )

    assert "FEV1" in result
    assert "DLCO" in result
    assert "Lung-RADS 4B" in result


# =============================================================================
# No Clinical Interpretation
# =============================================================================


@pytest.mark.asyncio
async def test_parser_preserves_clinical_content_without_interpretation(
    tmp_path: Path,
) -> None:
    """
    The parser extracts text.

    It must not transform clinical statements into decisions.
    """

    source_text = (
        "Lung-RADS 4B. "
        "Tissue sampling is recommended."
    )

    pdf_path = create_pdf(
        tmp_path / "clinical.pdf",
        [
            source_text,
        ],
    )

    result = await PyMuPDFParser().parse(
        make_request(pdf_path)
    )

    text = result.text

    assert "Lung-RADS 4B" in text

    assert (
        "Tissue sampling is recommended"
        in text
    )

    assert "APPROVE" not in text

    assert "MANUAL_REVIEW" not in text


# =============================================================================
# Determinism
# =============================================================================


@pytest.mark.asyncio
async def test_same_pdf_produces_same_parsed_content(
    tmp_path: Path,
) -> None:
    pdf_path = create_pdf(
        tmp_path / "deterministic.pdf",
        [
            "Pulmonary Function Test",
            "FEV1 62%",
        ],
    )

    parser = PyMuPDFParser()

    request = make_request(
        pdf_path,
        document_id="pft-001",
        document_type=DocumentType.PFT,
    )

    first = await parser.parse(
        request
    )

    second = await parser.parse(
        request
    )

    assert first == second