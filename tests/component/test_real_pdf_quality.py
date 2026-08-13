"""
Component tests for parsing quality on the real medical-case PDFs.

Boundary under test:

    Real medical PDF
            ↓
       PyMuPDFParser
            ↓
      ParsedDocument
            ↓
 ParsingQualityEvaluator
            ↓
 ParsingQualityResult

The goal is to verify that the five supplied golden-case PDFs are technically
usable for downstream structured extraction.

These tests do NOT:

- extract medical facts;
- call an LLM;
- evaluate C1-C4;
- generate an authorization decision;
- validate clinical correctness.

This layer is concerned only with technical document readability.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.domain.documents import DocumentType
from app.infrastructure.pdf.pymupdf import PyMuPDFParser
from app.parsing.base import DocumentParseRequest
from app.parsing.quality import (
    ParsingQuality,
    ParsingQualityEvaluator,
    ParsingQualityIssueCode,
    ParsingQualityResult,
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
# Golden Case Documents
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


# =============================================================================
# Helpers
# =============================================================================


def document_path(
    filename: str,
) -> Path:
    """
    Return the real fixture path.
    """

    return GOLDEN_CASE_DIR / filename


def make_request(
    filename: str,
    document_type: DocumentType,
) -> DocumentParseRequest:
    """
    Build the exact parser request required by the production contract.
    """

    path = document_path(
        filename
    )

    return DocumentParseRequest(
        document_id=path.stem,
        document_type=document_type,
        path=path,
    )


async def parse_and_evaluate(
    filename: str,
    document_type: DocumentType,
) -> ParsingQualityResult:
    """
    Execute the real parser followed by deterministic quality evaluation.

    This is intentionally the shared component boundary for these tests.
    """

    parser = PyMuPDFParser()

    parsed_document = await parser.parse(
        make_request(
            filename,
            document_type,
        )
    )

    evaluator = ParsingQualityEvaluator()

    return evaluator.evaluate(
        parsed_document
    )


# =============================================================================
# Basic Quality Execution
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_real_document_can_be_quality_evaluated(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Every real medical PDF must successfully pass through the quality layer.
    """

    result = await parse_and_evaluate(
        filename,
        document_type,
    )

    assert isinstance(
        result,
        ParsingQualityResult,
    )


# =============================================================================
# Document Identity
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_quality_result_preserves_document_id(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Quality output must remain traceable to the original parsed document.
    """

    result = await parse_and_evaluate(
        filename,
        document_type,
    )

    assert (
        result.document_id
        == Path(filename).stem
    )


# =============================================================================
# Character Extraction
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_real_documents_have_extracted_characters(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    The supplied golden-case documents are expected to be digitally readable.

    Therefore each document should contain some extracted text.
    """

    result = await parse_and_evaluate(
        filename,
        document_type,
    )

    assert result.total_characters > 0


# =============================================================================
# Page Counts
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_real_documents_have_pages(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Every golden-case document must contain at least one page.
    """

    result = await parse_and_evaluate(
        filename,
        document_type,
    )

    assert result.page_count >= 1


# =============================================================================
# Empty Page Ratio
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_empty_page_ratio_is_valid(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Quality metadata must remain internally valid.
    """

    result = await parse_and_evaluate(
        filename,
        document_type,
    )

    assert 0.0 <= result.empty_page_ratio <= 1.0

    assert (
        result.empty_page_count
        <= result.page_count
    )


# =============================================================================
# Golden Case Readability
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_golden_case_document_is_usable_for_extraction(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Core component assertion.

    The supplied golden case should be usable without OCR/Vision fallback.

    ACCEPTABLE:
        normal downstream extraction.

    DEGRADED:
        extraction may continue, but warnings are preserved.

    INSUFFICIENT:
        should not continue directly to structured extraction.

    Both ACCEPTABLE and DEGRADED are considered usable according to the
    ParsingQualityResult contract.
    """

    result = await parse_and_evaluate(
        filename,
        document_type,
    )

    assert result.acceptable_for_extraction is True, (
        f"{filename} was classified as "
        f"{result.quality.value}; "
        f"issues={result.issues}"
    )

    assert result.requires_fallback is False


# =============================================================================
# No Complete Parsing Failure
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_golden_case_document_has_extracted_text(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    NO_EXTRACTED_TEXT would indicate that the current digital-PDF assumption
    is invalid and OCR/Vision would be required.
    """

    result = await parse_and_evaluate(
        filename,
        document_type,
    )

    issue_codes = {
        issue.code
        for issue in result.issues
    }

    assert (
        ParsingQualityIssueCode.NO_EXTRACTED_TEXT
        not in issue_codes
    )


# =============================================================================
# Explicit Classification
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_golden_case_is_not_insufficient(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    The golden-case PDFs should not be classified as technically unusable.
    """

    result = await parse_and_evaluate(
        filename,
        document_type,
    )

    assert (
        result.quality
        != ParsingQuality.INSUFFICIENT
    )


# =============================================================================
# Determinism
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "document_type"),
    DOCUMENT_CASES,
)
async def test_quality_evaluation_is_deterministic(
    filename: str,
    document_type: DocumentType,
) -> None:
    """
    Parsing quality is part of the deterministic pipeline.

    Same document:
        same parsed content
        same quality configuration

    must produce the same result.
    """

    first = await parse_and_evaluate(
        filename,
        document_type,
    )

    second = await parse_and_evaluate(
        filename,
        document_type,
    )

    assert first == second