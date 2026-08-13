"""
Structured extraction schema for CT Chest reports.

This module defines the validated structured output expected from a document
classified as a CT chest report.

Pipeline:

    03_CT_Chest_Report.pdf
              ↓
        DocumentParser
              ↓
       ParsedDocument
              ↓
      DocumentExtractor
              ↓
         CTExtraction
              ↓
    consistency / normalization
              ↓
        ClinicalFacts
              ↓
           Evidence
              ↓
             C1


Architectural responsibility
----------------------------

This schema represents document-local facts extracted from a CT report.

It may contain:

- patient identity;
- pulmonary nodule location;
- pulmonary nodule dimensions;
- morphology;
- Lung-RADS category;
- documented interval growth;
- report impression.

It does NOT:

- evaluate C1;
- determine whether a lesion is sufficiently suspicious;
- determine medical necessity;
- combine CT facts with Clinical Notes;
- resolve cross-document conflicts;
- infer PET findings;
- make an authorization decision;
- calculate clinical thresholds.

Important invariant:

    Missing information remains None.

For example:

    interval growth not mentioned

must NOT automatically become:

    interval_growth = False

Likewise, an absent morphology term must not be invented by the extractor.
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


class CTModel(BaseModel):
    """
    Strict immutable base model for CT extraction data.

    extra="forbid":
        provider-specific or unexpected fields cannot silently enter the
        extraction result.

    frozen=True:
        extraction results represent an immutable snapshot of what was
        extracted from the source document.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Patient Identity
# =============================================================================


class CTPatient(CTModel):
    """
    Patient identity explicitly documented in the CT report.

    These values remain document-local.

    They may later be compared against identity information from:

        Prior Authorization request
        Clinical Notes
        Laboratory Results
        Pulmonary Function Tests

    The CT extraction layer does not resolve identity conflicts.
    """

    name: str | None = Field(
        default=None,
        description=(
            "Patient full name when explicitly documented in the CT report."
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
# Pulmonary Nodule
# =============================================================================


class CTNodule(CTModel):
    """
    Pulmonary lesion facts explicitly documented in the CT report.

    Dimensions are represented numerically.

    Example source representation:

        18 x 15 mm

    becomes:

        size_long_axis_mm = 18.0
        size_short_axis_mm = 15.0

    This normalization is structural only.

    The schema does not interpret whether 18 mm is clinically significant.
    """

    location: str | None = Field(
        default=None,
        description=(
            "Documented anatomical location of the pulmonary lesion, "
            "for example 'RUL' or 'right upper lobe'."
        ),
    )

    size_long_axis_mm: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Long-axis lesion dimension in millimeters."
        ),
    )

    size_short_axis_mm: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Short-axis lesion dimension in millimeters."
        ),
    )

    morphology: tuple[str, ...] = Field(
        default_factory=tuple,
        description=(
            "Morphologic characteristics explicitly documented in the "
            "CT report, for example 'part-solid' or 'spiculated'."
        ),
    )

    lung_rads: str | None = Field(
        default=None,
        description=(
            "Lung-RADS category when explicitly documented."
        ),
    )

    interval_growth: bool | None = Field(
        default=None,
        description=(
            "Whether interval growth is explicitly established by the "
            "CT report. None means the report does not establish the fact."
        ),
    )


# =============================================================================
# Report Context
# =============================================================================


class CTReportContext(CTModel):
    """
    Non-decision report-level information useful for provenance and later
    consistency analysis.

    These fields preserve clinically meaningful report context without
    introducing rule-engine state.
    """

    study_date: date | None = Field(
        default=None,
        description=(
            "Date of the CT examination when explicitly documented."
        ),
    )

    comparison_text: str | None = Field(
        default=None,
        description=(
            "Documented comparison study information when available."
        ),
    )

    impression: str | None = Field(
        default=None,
        description=(
            "Relevant CT report impression as documented by the radiologist."
        ),
    )


# =============================================================================
# Root Extraction Schema
# =============================================================================


class CTExtraction(CTModel):
    """
    Complete structured extraction from one CT Chest report.

    Example:

        CTExtraction(
            patient=CTPatient(
                name="Margaret A. Johnson",
                mrn="847291",
            ),
            nodule=CTNodule(
                location="RUL",
                size_long_axis_mm=18.0,
                size_short_axis_mm=15.0,
                morphology=(
                    "part-solid",
                    "spiculated",
                ),
                lung_rads="4B",
            ),
        )

    Important:

    CTExtraction is NOT ClinicalFacts.

    CTExtraction represents:

        "What did this CT document say?"

    ClinicalFacts represents:

        "What canonical facts has the case-level pipeline accepted after
         extraction, validation, and consistency processing?"

    Keeping those concepts separate prevents one document from silently
    becoming the authoritative case state.
    """

    patient: CTPatient = Field(
        default_factory=CTPatient,
    )

    nodule: CTNodule = Field(
        default_factory=CTNodule,
    )

    report: CTReportContext = Field(
        default_factory=CTReportContext,
    )