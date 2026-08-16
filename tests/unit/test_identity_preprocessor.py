"""Tests for conservative deterministic patient-identity preprocessing."""

from datetime import date

from app.domain.documents import DocumentType
from app.extraction.identity_preprocessor import find_explicit_dob
from app.parsing.base import ParsedDocument, ParsedPage, ParserMetadata


def _document(text: str) -> ParsedDocument:
    return ParsedDocument(
        document_id="doc-1",
        document_type=DocumentType.CT_CHEST,
        filename="doc.pdf",
        page_count=1,
        pages=(
            ParsedPage(
                page_number=1,
                text=text,
                character_count=len(text),
            ),
        ),
        total_character_count=len(text),
        parser=ParserMetadata(
            parser_name="test",
            parser_version="1",
        ),
        source_path="/tmp/doc.pdf",
    )


def test_find_explicit_dob_from_same_line() -> None:
    evidence = find_explicit_dob(
        _document("Patient: Margaret Johnson\nDOB: 03/15/1952")
    )

    assert evidence is not None
    assert evidence.value == date(1952, 3, 15)
    assert evidence.page_number == 1


def test_find_explicit_dob_from_next_line() -> None:
    evidence = find_explicit_dob(
        _document("Date of Birth:\n1952-03-15\nReport Date: 2025-12-10")
    )

    assert evidence is not None
    assert evidence.value == date(1952, 3, 15)


def test_unrelated_date_is_not_treated_as_dob() -> None:
    evidence = find_explicit_dob(
        _document("Patient age: 73\nReport Date: 2025-12-10")
    )

    assert evidence is None


def test_conflicting_explicit_dobs_are_ambiguous() -> None:
    evidence = find_explicit_dob(
        _document("DOB: 03/15/1952\nDate of Birth: 04/15/1952")
    )

    assert evidence is None
