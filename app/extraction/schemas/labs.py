"""
Structured extraction schema for laboratory reports.

This module defines the structured output expected when extracting information
from a laboratory-results document.

Pipeline:

    04_Laboratory_Results.pdf
              ↓
        DocumentParser
              ↓
       ParsedDocument
              ↓
      DocumentExtractor
              ↓
     LaboratoryExtraction
              ↓
    consistency / normalization
              ↓
        ClinicalFacts
              ↓
           Evidence
              ↓
             C4


Architectural responsibility
----------------------------

This schema represents document-local laboratory observations.

For the current prior-authorization workflow, the decision-relevant laboratory
measurements are:

    PT
    INR
    PTT

The extraction layer records values explicitly established by the source
document.

It does NOT:

- calculate CoagulationStatus;
- decide whether PT is normal;
- decide whether INR is acceptable;
- decide whether PTT is normal;
- apply laboratory reference ranges;
- determine procedural safety;
- evaluate C4;
- make an authorization decision;
- combine values from multiple documents.

Important invariant:

    Missing information remains None.

For example, if INR does not appear in the source document:

    inr = None

It must never silently become:

    inr = 0.0

or:

    inr = 1.0

Likewise, the LLM must not manufacture a high-level NORMAL/ABNORMAL status.
That status belongs to deterministic downstream processing.
"""

from __future__ import annotations

from datetime import date

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


# =============================================================================
# Shared Base Model
# =============================================================================


class LaboratoryModel(BaseModel):
    """
    Strict immutable base model for laboratory extraction data.

    extra="forbid":
        Prevent unexpected fields from silently entering the extraction
        contract.

    frozen=True:
        The extraction result represents a stable snapshot of the source
        document and cannot be silently modified later.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Patient Identity
# =============================================================================


class LaboratoryPatient(LaboratoryModel):
    """
    Patient identity explicitly documented in the laboratory report.

    Identity remains document-local at this stage.

    Cross-document identity matching belongs to the consistency layer.
    """

    name: str | None = Field(
        default=None,
        description=(
            "Patient full name when explicitly documented in the "
            "laboratory report."
        ),
    )

    date_of_birth: date | None = Field(
        default=None,
        description=(
            "Patient date of birth when explicitly documented."
        ),
    )

    mrn: str | None = Field(
        default=None,
        description=(
            "Medical Record Number when explicitly documented."
        ),
    )


# =============================================================================
# Coagulation Measurements
# =============================================================================


class CoagulationMeasurements(LaboratoryModel):
    """
    Raw normalized coagulation measurements extracted from the report.

    These are measurements, not interpretations.

    Example:

        PT  = 12.1 sec
        INR = 1.0
        PTT = 28.4 sec

    becomes:

        pt_seconds = 12.1
        inr = 1.0
        ptt_seconds = 28.4

    No NORMAL / ABNORMAL classification is performed here.
    """

    pt_seconds: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Documented prothrombin time (PT), normalized to seconds."
        ),
    )

    inr: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Documented International Normalized Ratio (INR)."
        ),
    )

    ptt_seconds: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Documented partial thromboplastin time (PTT/aPTT), "
            "normalized to seconds."
        ),
    )


# =============================================================================
# Report Context
# =============================================================================


class LaboratoryReportContext(LaboratoryModel):
    """
    Non-decision report metadata useful for provenance and consistency.

    These fields describe the laboratory report itself.

    They do not contain rule-engine state.
    """

    collection_date: date | None = Field(
        default=None,
        description=(
            "Specimen collection date when explicitly documented."
        ),
    )

    report_date: date | None = Field(
        default=None,
        description=(
            "Laboratory report/result date when explicitly documented."
        ),
    )


# =============================================================================
# Root Extraction Schema
# =============================================================================


class LaboratoryExtraction(LaboratoryModel):
    """
    Complete structured extraction from one laboratory-results document.

    Example:

        LaboratoryExtraction(
            patient=LaboratoryPatient(
                name="Margaret A. Johnson",
                mrn="847291",
            ),
            coagulation=CoagulationMeasurements(
                pt_seconds=12.1,
                inr=1.0,
                ptt_seconds=28.4,
            ),
        )

    Important distinction:

        LaboratoryExtraction

    means:

        "What measurements did this laboratory document establish?"

    while:

        ClinicalFacts.coagulation

    means:

        "What canonical coagulation facts did the case-level pipeline accept
         after validation, consistency checking, and deterministic
         normalization?"

    These concepts must remain separate.
    """

    patient: LaboratoryPatient = Field(
        default_factory=LaboratoryPatient,
    )

    coagulation: CoagulationMeasurements = Field(
        default_factory=CoagulationMeasurements,
    )

    report: LaboratoryReportContext = Field(
        default_factory=LaboratoryReportContext,
    )