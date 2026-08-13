"""
Unit tests for app.parsing.quality.

These tests intentionally use ParsedDocument objects directly.

No real PDF is required.

This proves that parsing-quality decisions are independent from:

- PyMuPDF
- pdfplumber
- OpenAI
- filesystem
- medical decision rules
"""

import pytest
from pydantic import ValidationError

from app.domain.documents import DocumentType
from app.parsing.base import (
    ParsedDocument,
    ParsedPage,
    ParserMetadata,
)
from app.parsing.quality import (
    ParsingQuality,
    ParsingQualityConfig,
    ParsingQualityEvaluator,
    ParsingQualityIssueCode,
)


# =============================================================================
# Helpers
# =============================================================================


def make_page(
    page_number: int,
    text: str,
) -> ParsedPage:
    return ParsedPage(
        page_number=page_number,
        text=text,
        character_count=len(text),
    )


def make_document(
    *pages: ParsedPage,
) -> ParsedDocument:
    return ParsedDocument(
        document_id="ct-001",
        document_type=DocumentType.CT_CHEST,
        filename="03_CT_Chest_Report.pdf",
        page_count=len(pages),
        pages=tuple(pages),
        total_character_count=sum(
            page.character_count
            for page in pages
        ),
        parser=ParserMetadata(
            parser_name="test",
        ),
    )


# =============================================================================
# Configuration
# =============================================================================


def test_default_configuration_is_valid() -> None:
    config = ParsingQualityConfig()

    assert config.min_document_characters == 100
    assert config.min_page_characters == 20


def test_invalid_empty_page_threshold_order_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
        match="insufficient_empty_page_ratio",
    ):
        ParsingQualityConfig(
            degraded_empty_page_ratio=0.75,
            insufficient_empty_page_ratio=0.25,
        )


# =============================================================================
# Acceptable
# =============================================================================


def test_good_document_is_acceptable() -> None:
    document = make_document(
        make_page(
            1,
            "A" * 100,
        ),
        make_page(
            2,
            "B" * 100,
        ),
    )

    result = ParsingQualityEvaluator().evaluate(
        document
    )

    assert result.quality == ParsingQuality.ACCEPTABLE
    assert result.requires_fallback is False
    assert result.acceptable_for_extraction is True
    assert result.empty_page_count == 0


# =============================================================================
# No Text
# =============================================================================


def test_document_without_text_is_insufficient() -> None:
    document = make_document(
        make_page(
            1,
            "",
        ),
    )

    result = ParsingQualityEvaluator().evaluate(
        document
    )

    assert result.quality == ParsingQuality.INSUFFICIENT
    assert result.requires_fallback is True
    assert result.acceptable_for_extraction is False

    codes = {
        issue.code
        for issue in result.issues
    }

    assert (
        ParsingQualityIssueCode.NO_EXTRACTED_TEXT
        in codes
    )


# =============================================================================
# Low Character Count
# =============================================================================


def test_low_character_count_is_insufficient() -> None:
    document = make_document(
        make_page(
            1,
            "Short medical document.",
        ),
    )

    evaluator = ParsingQualityEvaluator(
        ParsingQualityConfig(
            min_document_characters=100,
            min_page_characters=5,
        )
    )

    result = evaluator.evaluate(
        document
    )

    assert result.quality == ParsingQuality.INSUFFICIENT

    codes = {
        issue.code
        for issue in result.issues
    }

    assert (
        ParsingQualityIssueCode.LOW_CHARACTER_COUNT
        in codes
    )


# =============================================================================
# Empty Pages
# =============================================================================


def test_one_empty_page_can_degrade_document() -> None:
    document = make_document(
        make_page(
            1,
            "A" * 200,
        ),
        make_page(
            2,
            "",
        ),
        make_page(
            3,
            "B" * 200,
        ),
        make_page(
            4,
            "C" * 200,
        ),
    )

    result = ParsingQualityEvaluator().evaluate(
        document
    )

    assert result.quality == ParsingQuality.DEGRADED
    assert result.requires_fallback is False
    assert result.acceptable_for_extraction is True

    assert result.empty_page_count == 1
    assert result.empty_page_ratio == 0.25


def test_excessive_empty_pages_are_insufficient() -> None:
    document = make_document(
        make_page(
            1,
            "A" * 200,
        ),
        make_page(
            2,
            "",
        ),
        make_page(
            3,
            "",
        ),
        make_page(
            4,
            "",
        ),
    )

    result = ParsingQualityEvaluator().evaluate(
        document
    )

    assert result.empty_page_ratio == 0.75
    assert result.quality == ParsingQuality.INSUFFICIENT
    assert result.requires_fallback is True


# =============================================================================
# Short Pages
# =============================================================================


def test_short_page_degrades_document() -> None:
    document = make_document(
        make_page(
            1,
            "A" * 200,
        ),
        make_page(
            2,
            "tiny",
        ),
    )

    result = ParsingQualityEvaluator().evaluate(
        document
    )

    assert result.quality == ParsingQuality.DEGRADED

    codes = {
        issue.code
        for issue in result.issues
    }

    assert (
        ParsingQualityIssueCode.VERY_SHORT_PAGE
        in codes
    )


# =============================================================================
# Provenance
# =============================================================================


def test_empty_page_issue_contains_page_number() -> None:
    document = make_document(
        make_page(
            1,
            "A" * 200,
        ),
        make_page(
            2,
            "",
        ),
    )

    evaluator = ParsingQualityEvaluator(
        ParsingQualityConfig(
            degraded_empty_page_ratio=0.50,
            insufficient_empty_page_ratio=0.90,
        )
    )

    result = evaluator.evaluate(
        document
    )

    empty_page_issue = next(
        issue
        for issue in result.issues
        if issue.code == ParsingQualityIssueCode.EMPTY_PAGE
    )

    assert empty_page_issue.page_number == 2


# =============================================================================
# Determinism
# =============================================================================


def test_same_document_produces_same_result() -> None:
    document = make_document(
        make_page(
            1,
            "A" * 200,
        ),
    )

    evaluator = ParsingQualityEvaluator()

    first = evaluator.evaluate(
        document
    )

    second = evaluator.evaluate(
        document
    )

    assert first == second