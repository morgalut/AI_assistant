"""
Case-level domain models for the Prior Authorization review system.

This module defines the aggregate representing one medical authorization case.

It connects:

    Case
      ├── Documents
      ├── Clinical Facts
      ├── Evidence
      └── Consistency State

It does NOT:

- parse PDFs;
- call an LLM;
- evaluate C1-C4;
- calculate APPROVE / MANUAL_REVIEW;
- generate the final reason;
- persist data;
- manage HTTP requests.

Those responsibilities belong to application, rules, reasoning, and
infrastructure layers.

Architectural flow:

    MedicalCase
        ↓
    ReviewCase application service
        ↓
    Parse documents
        ↓
    Extract facts
        ↓
    Build evidence
        ↓
    Check consistency
        ↓
    Evaluate criteria
        ↓
    DecisionResult
"""


from enum import Enum

from pydantic import BaseModel, Field

from app.domain.documents import (
    DocumentEnvelope,
    DocumentType,
    REQUIRED_DOCUMENT_TYPES,
)
from app.domain.evidence import EvidenceCollection
from app.domain.facts import ClinicalFacts


# ---------------------------------------------------------------------------
# Case Status
# ---------------------------------------------------------------------------


class CaseStatus(str, Enum):
    """
    High-level lifecycle state of a Prior Authorization case.

    This represents the case itself rather than a particular pipeline run.

    A future run model may have more detailed execution states such as:

        PARSING
        EXTRACTING
        EVALUATING

    Those belong to runtime/observability rather than this domain object.
    """

    RECEIVED = "RECEIVED"
    READY = "READY"
    IN_REVIEW = "IN_REVIEW"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# ---------------------------------------------------------------------------
# Consistency
# ---------------------------------------------------------------------------


class ConflictSeverity(str, Enum):
    """
    Severity assigned to a cross-document conflict.

    WARNING
        Difference exists but does not invalidate automatic evaluation.

        Example:
            age 72 in one document and 73 in another,
            while DOB and MRN match.

    MATERIAL
        Difference may indicate incorrect or unsafe case assembly.

        Example:
            MRN differs between laboratory and Prior Authorization records.
    """

    WARNING = "WARNING"
    MATERIAL = "MATERIAL"


class ConsistencyConflict(BaseModel):
    """
    One detected cross-document inconsistency.

    The consistency engine creates these objects later.

    Example:

        {
            "field": "patient.mrn",
            "severity": "MATERIAL",
            "document_ids": [
                "prior-auth-001",
                "labs-001"
            ],
            "values": [
                "847291",
                "123456"
            ],
            "message": "Patient MRN differs between documents."
        }
    """

    field: str = Field(
        ...,
        min_length=1,
        description="Canonical field containing the conflict.",
    )

    severity: ConflictSeverity = Field(
        ...,
        description="Severity of the detected inconsistency.",
    )

    document_ids: list[str] = Field(
        default_factory=list,
        description="Documents participating in the conflict.",
    )

    values: list[str] = Field(
        default_factory=list,
        description=(
            "Normalized conflicting values. Values are represented here "
            "for diagnostics rather than medical computation."
        ),
    )

    message: str = Field(
        ...,
        min_length=1,
        description="Deterministic human-readable conflict description.",
    )


class ConsistencyResult(BaseModel):
    """
    Complete cross-document consistency result for a case.

    An empty conflict list means that no conflict was detected.

    The decision engine will later use has_material_conflict as a blocker
    for automatic approval.
    """

    conflicts: list[ConsistencyConflict] = Field(
        default_factory=list,
        description="Cross-document conflicts detected in the case.",
    )

    @property
    def has_material_conflict(self) -> bool:
        """Return True if at least one material conflict exists."""

        return any(
            conflict.severity == ConflictSeverity.MATERIAL
            for conflict in self.conflicts
        )

    @property
    def has_warnings(self) -> bool:
        """Return True if at least one non-material warning exists."""

        return any(
            conflict.severity == ConflictSeverity.WARNING
            for conflict in self.conflicts
        )

    @property
    def material_conflicts(self) -> list[ConsistencyConflict]:
        """Return only material conflicts."""

        return [
            conflict
            for conflict in self.conflicts
            if conflict.severity == ConflictSeverity.MATERIAL
        ]

    @property
    def warnings(self) -> list[ConsistencyConflict]:
        """Return only non-material consistency warnings."""

        return [
            conflict
            for conflict in self.conflicts
            if conflict.severity == ConflictSeverity.WARNING
        ]


# ---------------------------------------------------------------------------
# Document Completeness
# ---------------------------------------------------------------------------


class DocumentCompleteness(BaseModel):
    """
    Result of checking whether all document types required by the current
    workflow are present.

    This is intentionally separate from clinical criteria.

    Example:

        Missing CT
            ↓
        DocumentCompleteness
            missing = [CT_CHEST]
            complete = False
            ↓
        downstream evidence cannot establish C1
            ↓
        MANUAL_REVIEW

    The completeness check itself does not make the final decision.
    """

    present: set[DocumentType] = Field(
        default_factory=set,
        description="Required document types currently present.",
    )

    missing: set[DocumentType] = Field(
        default_factory=set,
        description="Required document types not currently present.",
    )

    @property
    def complete(self) -> bool:
        """Return True when no required document type is missing."""

        return not self.missing


# ---------------------------------------------------------------------------
# Medical Case
# ---------------------------------------------------------------------------


class MedicalCase(BaseModel):
    """
    Aggregate root for one Prior Authorization medical case.

    This is the main domain object manipulated by the application layer.

    During the workflow it may progressively contain:

        documents
            ↓
        facts
            ↓
        evidence
            ↓
        consistency result

    Criteria and final decisions are intentionally NOT stored here.

    Those are outputs of the review process rather than intrinsic properties
    of the medical case.
    """

    case_id: str = Field(
        ...,
        min_length=1,
        description="Unique Prior Authorization case identifier.",
    )

    status: CaseStatus = Field(
        default=CaseStatus.RECEIVED,
        description="Current high-level case lifecycle state.",
    )

    documents: list[DocumentEnvelope] = Field(
        default_factory=list,
        description="Documents belonging to this case.",
    )

    facts: ClinicalFacts | None = Field(
        default=None,
        description=(
            "Normalized clinical facts assembled from validated extraction."
        ),
    )

    evidence: EvidenceCollection | None = Field(
        default=None,
        description="Traceable evidence assembled for this case.",
    )

    consistency: ConsistencyResult | None = Field(
        default=None,
        description="Cross-document consistency result.",
    )

    def document_types(self) -> set[DocumentType]:
        """
        Return all recognized document types currently attached to the case.

        UNKNOWN documents are deliberately excluded.
        """

        return {
            document.document_type
            for document in self.documents
            if document.document_type != DocumentType.UNKNOWN
        }

    def document_completeness(self) -> DocumentCompleteness:
        """
        Compare attached documents against the required document set.

        This does not decide the authorization.

        It only describes whether expected source documents are available.
        """

        available = self.document_types()

        present = REQUIRED_DOCUMENT_TYPES.intersection(available)
        missing = REQUIRED_DOCUMENT_TYPES.difference(available)

        return DocumentCompleteness(
            present=present,
            missing=missing,
        )

    def documents_by_type(
        self,
        document_type: DocumentType,
    ) -> list[DocumentEnvelope]:
        """
        Return documents matching a specific document type.

        A list is returned instead of a single document because duplicate
        or supplementary documents may exist.
        """

        return [
            document
            for document in self.documents
            if document.document_type == document_type
        ]

    def has_document_type(
        self,
        document_type: DocumentType,
    ) -> bool:
        """
        Return True when at least one document of the requested type exists.
        """

        return bool(self.documents_by_type(document_type))