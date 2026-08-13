"""
Deterministic parsing-quality assessment.

This module evaluates the technical quality of ParsedDocument output before
the document is sent to clinical extraction.

Architecture:

    PDF
     ↓
DocumentParser
     ↓
ParsedDocument
     ↓
ParsingQualityEvaluator
     │
     ├── ACCEPTABLE ─────► LLM Extraction
     │
     ├── DEGRADED ───────► Continue + Warning
     │
     └── INSUFFICIENT ───► OCR / Vision Fallback
                            or controlled failure


Important:

Parsing quality is NOT clinical quality.

This module answers questions such as:

    - Did we extract enough text?
    - Are too many pages empty?
    - Is the document technically usable?

It does NOT answer:

    - Is the lesion suspicious?
    - Is FEV1 acceptable?
    - Does C1 pass?
    - Should the authorization be approved?

The evaluator is deterministic and must not use an LLM.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.parsing.base import ParsedDocument


# =============================================================================
# Shared Base Model
# =============================================================================


class ParsingQualityModel(BaseModel):
    """
    Strict immutable model used by the parsing-quality layer.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Quality State
# =============================================================================


class ParsingQuality(str, Enum):
    """
    Technical quality classification of parsed document content.

    ACCEPTABLE:
        Parsed text is sufficiently complete for normal extraction.

    DEGRADED:
        Some quality problems exist, but useful text remains.

    INSUFFICIENT:
        Parsed content should not be trusted as the sole input to clinical
        extraction. A fallback parser/OCR/Vision path is required.
    """

    ACCEPTABLE = "ACCEPTABLE"
    DEGRADED = "DEGRADED"
    INSUFFICIENT = "INSUFFICIENT"


# =============================================================================
# Quality Issue
# =============================================================================


class ParsingQualityIssueCode(str, Enum):
    """
    Machine-readable technical parsing-quality issues.
    """

    LOW_CHARACTER_COUNT = "LOW_CHARACTER_COUNT"

    EMPTY_PAGE = "EMPTY_PAGE"

    HIGH_EMPTY_PAGE_RATIO = "HIGH_EMPTY_PAGE_RATIO"

    VERY_SHORT_PAGE = "VERY_SHORT_PAGE"

    NO_EXTRACTED_TEXT = "NO_EXTRACTED_TEXT"


class ParsingQualityIssue(ParsingQualityModel):
    """
    One deterministic parsing-quality finding.

    page_number is None when the issue applies to the complete document.
    """

    code: ParsingQualityIssueCode

    message: str = Field(
        min_length=1,
    )

    page_number: int | None = Field(
        default=None,
        ge=1,
    )


# =============================================================================
# Configuration
# =============================================================================


class ParsingQualityConfig(ParsingQualityModel):
    """
    Thresholds controlling parsing-quality evaluation.

    These are technical parsing thresholds, not medical-policy thresholds.

    min_document_characters:
        Documents below this total character count are considered suspicious.

    min_page_characters:
        Non-empty pages below this count are classified as very short.

    degraded_empty_page_ratio:
        Empty-page ratio at or above this value marks the document DEGRADED.

    insufficient_empty_page_ratio:
        Empty-page ratio at or above this value marks the document
        INSUFFICIENT.

    The insufficient threshold must be greater than or equal to the degraded
    threshold.
    """

    min_document_characters: int = Field(
        default=100,
        ge=0,
    )

    min_page_characters: int = Field(
        default=20,
        ge=0,
    )

    degraded_empty_page_ratio: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
    )

    insufficient_empty_page_ratio: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def validate_empty_page_thresholds(
        self,
    ) -> "ParsingQualityConfig":
        """
        Ensure quality thresholds are logically ordered.
        """

        if (
            self.insufficient_empty_page_ratio
            < self.degraded_empty_page_ratio
        ):
            raise ValueError(
                "insufficient_empty_page_ratio must be greater than "
                "or equal to degraded_empty_page_ratio."
            )

        return self


# =============================================================================
# Quality Result
# =============================================================================


class ParsingQualityResult(ParsingQualityModel):
    """
    Complete technical quality result for one ParsedDocument.

    requires_fallback is explicit because orchestration should not have to
    infer fallback behavior from human-readable messages.
    """

    document_id: str = Field(
        min_length=1,
    )

    quality: ParsingQuality

    total_characters: int = Field(
        ge=0,
    )

    page_count: int = Field(
        ge=1,
    )

    empty_page_count: int = Field(
        ge=0,
    )

    empty_page_ratio: float = Field(
        ge=0.0,
        le=1.0,
    )

    issues: tuple[ParsingQualityIssue, ...] = ()

    requires_fallback: bool

    @property
    def acceptable_for_extraction(self) -> bool:
        """
        Return whether normal structured extraction may continue.

        DEGRADED documents remain technically usable.

        INSUFFICIENT documents require another parsing path.
        """

        return self.quality in {
            ParsingQuality.ACCEPTABLE,
            ParsingQuality.DEGRADED,
        }


# =============================================================================
# Evaluator
# =============================================================================


class ParsingQualityEvaluator:
    """
    Deterministic evaluator for ParsedDocument technical quality.

    This class is intentionally stateless apart from immutable configuration.
    """

    def __init__(
        self,
        config: ParsingQualityConfig | None = None,
    ) -> None:
        self._config = config or ParsingQualityConfig()

    @property
    def config(self) -> ParsingQualityConfig:
        """
        Return the immutable quality configuration.
        """

        return self._config

    def evaluate(
        self,
        document: ParsedDocument,
    ) -> ParsingQualityResult:
        """
        Evaluate one parsed document.

        Precedence:

            no text
                ↓
            INSUFFICIENT

            excessive empty pages
                ↓
            INSUFFICIENT

            low total text
                ↓
            INSUFFICIENT

            some empty/short pages
                ↓
            DEGRADED

            otherwise
                ↓
            ACCEPTABLE
        """

        issues: list[ParsingQualityIssue] = []

        empty_pages = [
            page
            for page in document.pages
            if not page.text.strip()
        ]

        empty_page_count = len(empty_pages)

        empty_page_ratio = (
            empty_page_count / document.page_count
        )

        # ------------------------------------------------------------------
        # No extracted text
        # ------------------------------------------------------------------

        if document.total_character_count == 0:
            issues.append(
                ParsingQualityIssue(
                    code=ParsingQualityIssueCode.NO_EXTRACTED_TEXT,
                    message=(
                        "The parser did not extract readable text "
                        "from the document."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # Document-level character count
        # ------------------------------------------------------------------

        elif (
            document.total_character_count
            < self._config.min_document_characters
        ):
            issues.append(
                ParsingQualityIssue(
                    code=ParsingQualityIssueCode.LOW_CHARACTER_COUNT,
                    message=(
                        "The extracted document contains fewer characters "
                        "than the configured minimum."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # Empty pages
        # ------------------------------------------------------------------

        for page in empty_pages:
            issues.append(
                ParsingQualityIssue(
                    code=ParsingQualityIssueCode.EMPTY_PAGE,
                    page_number=page.page_number,
                    message=(
                        f"Page {page.page_number} contains no extracted text."
                    ),
                )
            )

        if (
            empty_page_ratio
            >= self._config.degraded_empty_page_ratio
            and empty_page_count > 0
        ):
            issues.append(
                ParsingQualityIssue(
                    code=(
                        ParsingQualityIssueCode.HIGH_EMPTY_PAGE_RATIO
                    ),
                    message=(
                        "The document contains a high ratio of pages "
                        "without extracted text."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # Very short non-empty pages
        # ------------------------------------------------------------------

        short_pages = [
            page
            for page in document.pages
            if (
                page.text.strip()
                and page.character_count
                < self._config.min_page_characters
            )
        ]

        for page in short_pages:
            issues.append(
                ParsingQualityIssue(
                    code=ParsingQualityIssueCode.VERY_SHORT_PAGE,
                    page_number=page.page_number,
                    message=(
                        f"Page {page.page_number} contains very little "
                        "extracted text."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # Final deterministic classification
        # ------------------------------------------------------------------

        quality = self._determine_quality(
            document=document,
            empty_page_ratio=empty_page_ratio,
            empty_page_count=empty_page_count,
            short_page_count=len(short_pages),
        )

        return ParsingQualityResult(
            document_id=document.document_id,
            quality=quality,
            total_characters=document.total_character_count,
            page_count=document.page_count,
            empty_page_count=empty_page_count,
            empty_page_ratio=empty_page_ratio,
            issues=tuple(issues),
            requires_fallback=(
                quality == ParsingQuality.INSUFFICIENT
            ),
        )

    def _determine_quality(
        self,
        *,
        document: ParsedDocument,
        empty_page_ratio: float,
        empty_page_count: int,
        short_page_count: int,
    ) -> ParsingQuality:
        """
        Calculate the final technical quality classification.

        This method contains no clinical logic.
        """

        if document.total_character_count == 0:
            return ParsingQuality.INSUFFICIENT

        if (
            empty_page_ratio
            >= self._config.insufficient_empty_page_ratio
        ):
            return ParsingQuality.INSUFFICIENT

        if (
            document.total_character_count
            < self._config.min_document_characters
        ):
            return ParsingQuality.INSUFFICIENT

        if (
            empty_page_count > 0
            or short_page_count > 0
        ):
            return ParsingQuality.DEGRADED

        return ParsingQuality.ACCEPTABLE