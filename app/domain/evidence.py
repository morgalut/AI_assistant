"""
Evidence domain models for the Prior Authorization review system.

This module defines how validated facts are represented as traceable evidence.

The main goal is provenance.

Every decision-critical fact should be traceable through:

    Decision
        ↓
    Criterion
        ↓
    EvidenceFact
        ↓
    SourceReference
        ↓
    Document + Page

This module does NOT:
- parse PDFs;
- call an LLM;
- decide PASS / FAIL;
- approve or reject a case;
- contain clinical thresholds.

It only defines evidence structures.
"""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from app.domain.documents import DocumentType


# ---------------------------------------------------------------------------
# Evidence Types
# ---------------------------------------------------------------------------


class EvidenceValueType(str, Enum):
    """
    Optional classification of the value carried by an EvidenceFact.

    This is useful for serialization, debugging, and test assertions.
    """

    STRING = "STRING"
    NUMBER = "NUMBER"
    BOOLEAN = "BOOLEAN"
    DATE = "DATE"
    LIST = "LIST"
    OBJECT = "OBJECT"
    UNKNOWN = "UNKNOWN"


class EvidenceConfidence(str, Enum):
    """
    Coarse-grained confidence assigned to extracted evidence.

    Important:
        Confidence is descriptive metadata only.

    It must NOT directly determine approval.

    The rule engine should evaluate:
        validated facts
        evidence completeness
        rule criteria

    rather than doing something like:

        if confidence > 0.8:
            approve()
    """

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# Source Reference
# ---------------------------------------------------------------------------


class SourceReference(BaseModel):
    """
    Exact source location for a fact.

    A source reference allows engineers and future reviewers to trace a value
    back to the document where it originated.

    Example:

        {
            "document_id": "ct-001",
            "document_type": "CT_CHEST",
            "page_number": 1,
            "section": "IMPRESSION"
        }
    """

    document_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier of the source document.",
    )

    document_type: DocumentType = Field(
        ...,
        description="Type of source medical document.",
    )

    page_number: int | None = Field(
        default=None,
        ge=1,
        description="One-based page number when available.",
    )

    section: str | None = Field(
        default=None,
        description="Named section such as FINDINGS or IMPRESSION.",
    )

    excerpt: str | None = Field(
        default=None,
        description=(
            "Optional short source excerpt used for debugging or review. "
            "This should not contain more clinical text than necessary."
        ),
    )


# ---------------------------------------------------------------------------
# Evidence Fact
# ---------------------------------------------------------------------------


class EvidenceFact(BaseModel):
    """
    One normalized fact with explicit provenance.

    Example:

        field:
            nodule.lung_rads

        value:
            "4B"

        source:
            CT report, page 1

    The evidence_id should be stable and meaningful.

    Examples:

        ct.nodule_size
        ct.lung_rads
        clinical.pet_suv
        pft.fev1
        labs.inr
    """

    evidence_id: str = Field(
        ...,
        min_length=1,
        description="Stable identifier for this piece of evidence.",
    )

    field: str = Field(
        ...,
        min_length=1,
        description="Canonical domain field represented by this evidence.",
    )

    value: Any = Field(
        ...,
        description="Validated value extracted from the source.",
    )

    value_type: EvidenceValueType = Field(
        default=EvidenceValueType.UNKNOWN,
        description="Normalized type of the evidence value.",
    )

    source: SourceReference = Field(
        ...,
        description="Location from which the evidence was extracted.",
    )

    confidence: EvidenceConfidence = Field(
        default=EvidenceConfidence.UNKNOWN,
        description="Extraction confidence metadata.",
    )


# ---------------------------------------------------------------------------
# Evidence Collection
# ---------------------------------------------------------------------------


class EvidenceCollection(BaseModel):
    """
    Collection of evidence belonging to one case.

    This object is intentionally generic.

    It does not know about C1, C2, C3, or C4 yet.

    The Evidence Builder later maps EvidenceFacts to criteria.
    """

    case_id: str = Field(
        ...,
        min_length=1,
        description="Case to which the evidence belongs.",
    )

    facts: list[EvidenceFact] = Field(
        default_factory=list,
        description="Validated evidence facts associated with the case.",
    )

    def get_by_id(self, evidence_id: str) -> EvidenceFact | None:
        """
        Return one evidence fact by its stable ID.
        """

        return next(
            (
                fact
                for fact in self.facts
                if fact.evidence_id == evidence_id
            ),
            None,
        )

    def get_by_field(self, field: str) -> list[EvidenceFact]:
        """
        Return all evidence associated with a canonical field.

        Multiple documents may support the same fact.
        """

        return [
            fact
            for fact in self.facts
            if fact.field == field
        ]

    def get_by_document_type(
        self,
        document_type: DocumentType,
    ) -> list[EvidenceFact]:
        """
        Return all evidence extracted from a specific document type.
        """

        return [
            fact
            for fact in self.facts
            if fact.source.document_type == document_type
        ]

    def contains(self, evidence_id: str) -> bool:
        """
        Return True when a specific evidence ID exists.
        """

        return self.get_by_id(evidence_id) is not None