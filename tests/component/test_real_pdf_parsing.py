"""
Component tests for parsing the real medical-case PDF packet.

Boundary under test:

    Real medical PDF
            ↓
    DocumentParseRequest
            ↓
       PyMuPDFParser
            ↓
      ParsedDocument

These tests use the real files located under:

    data/input/golden_case/

No PyMuPDF mocking is used here.

Purpose:

- prove that all five supplied PDFs can be parsed;
- preserve document identity and type;
- preserve page provenance;
- verify readable text is extracted;
- verify character-count metadata;
- verify deterministic parsing.

This component test does NOT:

- perform medical extraction;
- call an LLM;
- evaluate C1-C4;
- make an authorization decision.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.domain.documents import DocumentType
from app.infrastructure.pdf.pymupdf import (
    PARSER_NAME,
    PyMuPDFParser,
)
from app.parsing.base import (
    DocumentParseRequest,
    ParsedDocument,
)


# =============================================================================
# Paths
# =============================================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GOLDEN_CASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "input"
    / "golden_case"
)


# =============================================================================
# Golden Case Document Definitions
# =============================================================================


DOCUMENT_CASES: tuple[
    tuple[str, DocumentType],
    ...,
] = (
    (
        "01_Prior_Auth_Request_Form.pdf",
        DocumentType.PRIOR_AUTH,
    ),
    (
        "02_Clinical_Notes_H_and_P.pdf",
        DocumentType.CLINICAL_NOTES,
    ),
    (
        "03_CT_Chest_Report.pdf",
        DocumentType.CT_CHEST,
    ),
    (
        "04_Laboratory_Results.pdf",
        DocumentType.LAB_RESULTS,
    ),
    (
        "05_Pulmonary_Function_Tests.pdf",
        DocumentType.PFT,
    ),
)


EXPECTED_FILENAMES = tuple(
    filename
    for filename, _ in DOCUMENT_CASES
)


# =============================================================================
# Helpers
# =============================================================================


def get_document_path(
    filename: str,
) -> Path:
    """
    Return the absolute golden-case path for one document.
    """

    return GOLDEN_CASE_DIR / filename


def make_request(
    filename: str,
    document_type: DocumentType,
) -> DocumentParseRequest:
    """
    Build the exact request required by the production parsing contract.

    DocumentParseRequest requires:

        document_id
        document_type
        path

    The component test must not invent alternate fields such as source_path.
    """

    path = get_document_path(
        filename
    )

    return DocumentParseRequest(
        document_id=path.stem,
        document_type=document_type,
        path=path,
    )


def combined_text(
    document: ParsedDocument,
) -> str:
    """
    Return normalized complete document text.

    No clinical interpretation occurs here.
    """

    return document.text.strip()


# =============================================================================
# Fixture Presence
# =============================================================================


def test_golden_case_directory_exists() -> None:
    """
    The real medical fixture directory must exist.
    """

    assert GOLDEN_CASE_DIR.exists(), (
        f"Golden case directory does not exist: "
        f"{GOLDEN_CASE_DIR}"
    )

    assert GOLDEN_CASE_DIR.is_dir()


@pytest.mark.parametrize(
    "filename",
    EXPECTED_FILENAMES,
)
def test_expected_medical_document_exists(
    filename: str,
) -> None:
    """
    Every supplied medical PDF must exist.
    """

    path = get_document_path(
        filename
    )

    assert path.exists(), (
        f"Missing golden-case document: {path}"
    )

    assert path.is_file()


# =============================================================================
# Request Contract
# =============================================================================


@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
def test_real_document_request_matches_parser_contract(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Verify the component fixture itself matches DocumentParseRequest.

    This is useful because a broken shared request builder can otherwise make
    every parser test fail before the parser is actually executed.
    """

    request = make_request(
        filename,
        document_type,
    )

    path = get_document_path(
        filename
    )

    assert request.document_id == path.stem

    assert request.document_type == document_type

    assert request.path == path


# =============================================================================
# Real Parsing
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_real_document_can_be_parsed(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Every supplied medical PDF must successfully pass through the real
    PyMuPDF adapter.
    """

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    assert isinstance(
        result,
        ParsedDocument,
    )


# =============================================================================
# Document Metadata
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_parser_preserves_document_metadata(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    The parser must preserve identity supplied by the caller.
    """

    path = get_document_path(
        filename
    )

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    assert result.document_id == path.stem

    assert result.document_type == document_type

    assert result.filename == filename

    # ParsedDocument.source_path is str | None.
    assert result.source_path == str(path)

    assert (
        result.parser.parser_name
        == PARSER_NAME
    )


# =============================================================================
# Pages
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_real_document_contains_pages(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Every real golden-case PDF must contain at least one parsed page.
    """

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    assert result.page_count >= 1

    assert len(result.pages) == result.page_count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_page_numbers_are_one_based_and_sequential(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    ParsedPage.page_number is explicitly defined by the parsing contract as
    human-readable, one-based numbering.

    Expected:

        1, 2, 3, ...
    """

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    page_numbers = tuple(
        page.page_number
        for page in result.pages
    )

    expected = tuple(
        range(
            1,
            result.page_count + 1,
        )
    )

    assert page_numbers == expected


# =============================================================================
# Text Extraction
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_real_document_contains_extractable_text(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    The supplied golden PDFs are expected to contain digitally readable text.

    This test intentionally verifies only technical extraction.

    Medical correctness belongs to the extraction layer.
    """

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    text = combined_text(
        result
    )

    assert text, (
        f"No text extracted from {filename}"
    )

    assert len(text) >= 20, (
        f"Suspiciously little text extracted "
        f"from {filename}: {len(text)} characters"
    )


# =============================================================================
# Character Accounting
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_page_character_counts_are_correct(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Every ParsedPage.character_count must equal the normalized page-text
    length returned by the parser.
    """

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    for page in result.pages:
        assert (
            page.character_count
            == len(page.text)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_total_character_count_matches_pages(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    ParsedDocument.total_character_count must equal the sum of page-level
    character counts.

    This metadata will later be consumed by ParsingQualityEvaluator.
    """

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    calculated = sum(
        page.character_count
        for page in result.pages
    )

    assert (
        result.total_character_count
        == calculated
    )


# =============================================================================
# Page Access
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_first_page_can_be_accessed_by_page_number(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Exercise the canonical ParsedDocument.page() provenance helper.
    """

    parser = PyMuPDFParser()

    result = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    first_page = result.page(1)

    assert first_page.page_number == 1


# =============================================================================
# Determinism
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_real_pdf_parsing_is_deterministic(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Parsing belongs to the deterministic part of the architecture.

    The same input and parser should therefore produce exactly the same
    canonical ParsedDocument.
    """

    request = make_request(
        filename,
        document_type,
    )

    parser = PyMuPDFParser()

    first = await parser.parse(
        request
    )

    second = await parser.parse(
        request
    )

    assert first == second