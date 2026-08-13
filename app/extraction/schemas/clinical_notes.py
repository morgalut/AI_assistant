"""
Structured extraction schema for Clinical Notes / History & Physical.

This module defines the validated structured output expected from a document
classified as:

    DocumentType.CLINICAL_NOTES

Pipeline:

    02_Clinical_Notes_H_and_P.pdf
                ↓
          DocumentParser
                ↓
         ParsedDocument
                ↓
        DocumentExtractor
                ↓
    ClinicalNotesExtraction
                ↓
       consistency / normalization
                ↓
          ClinicalFacts


The schema represents only information established by this individual
clinical-notes document.

It does NOT:

- combine facts from other documents;
- evaluate C1-C4;
- determine medical necessity;
- make an authorization decision;
- infer undocumented clinical facts;
- calculate rule thresholds;
- call an LLM.

Important invariant:

    Missing information remains None.

For example:

    no smoking history mentioned

does NOT automatically mean:

    smoking_history_documented = False

unless the document explicitly establishes the negative fact.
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


class ClinicalNotesModel(BaseModel):
    """
    Strict immutable base model for Clinical Notes extraction.

    extra="forbid":
        unexpected structured-output fields are rejected.

    frozen=True:
        extracted document facts cannot be silently changed downstream.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Patient Identity
# =============================================================================


class ClinicalNotesPatient(ClinicalNotesModel):
    """
    Patient identity explicitly documented in the clinical notes.

    These values remain document-local until cross-document consistency
    checking and case normalization occur.
    """

    name: str | None = Field(
        default=None,
        description="Patient full name when documented.",
    )

    date_of_birth: date | None = Field(
        default=None,
        description="Patient date of birth when documented.",
    )

    mrn: str | None = Field(
        default=None,
        description="Medical Record Number when documented.",
    )


# =============================================================================
# Pulmonary Lesion
# =============================================================================


class ClinicalNotesNodule(ClinicalNotesModel):
    """
    Pulmonary nodule information explicitly repeated or described in the
    clinical notes.

    These values may later be compared with the dedicated CT extraction.

    They must not automatically override CT findings.
    """

    location: str | None = Field(
        default=None,
        description=(
            "Documented anatomical location of the pulmonary lesion."
        ),
    )

    size_long_axis_mm: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Documented long-axis lesion dimension in millimeters."
        ),
    )

    size_short_axis_mm: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Documented short-axis lesion dimension in millimeters."
        ),
    )

    morphology: tuple[str, ...] = Field(
        default_factory=tuple,
        description=(
            "Explicitly documented lesion morphology such as "
            "'part-solid' or 'spiculated'."
        ),
    )

    lung_rads: str | None = Field(
        default=None,
        description=(
            "Lung-RADS category when explicitly documented in the notes."
        ),
    )

    interval_growth: bool | None = Field(
        default=None,
        description=(
            "Whether interval lesion growth is explicitly documented."
        ),
    )


# =============================================================================
# PET
# =============================================================================


class ClinicalNotesPET(ClinicalNotesModel):
    """
    PET findings explicitly documented in the clinical notes.

    The current architecture allows PET information to originate from the
    notes even when the packet does not contain a separate PET report.

    This model records the fact only.

    It does not determine whether the PET result satisfies C1.
    """

    suv_max: float | None = Field(
        default=None,
        ge=0,
        description="Documented lesion SUVmax.",
    )

    fdg_avid: bool | None = Field(
        default=None,
        description=(
            "Whether the lesion is explicitly described as FDG-avid."
        ),
    )


# =============================================================================
# Relevant Clinical History
# =============================================================================


class ClinicalNotesHistory(ClinicalNotesModel):
    """
    Decision-relevant history explicitly established by the notes.

    Optional booleans are intentional.

        True:
            the condition/history is explicitly established.

        False:
            the document explicitly establishes its absence.

        None:
            the document does not establish the fact.
    """

    copd_documented: bool | None = Field(
        default=None,
        description="Whether COPD is explicitly documented.",
    )

    smoking_history_documented: bool | None = Field(
        default=None,
        description=(
            "Whether a smoking history is explicitly documented."
        ),
    )

    prior_malignancy_documented: bool | None = Field(
        default=None,
        description=(
            "Whether prior malignancy is explicitly documented."
        ),
    )


# =============================================================================
# Tissue Sampling Recommendation
# =============================================================================


class ClinicalNotesRecommendation(ClinicalNotesModel):
    """
    Clinical recommendations explicitly documented in the notes.

    This information later contributes evidence to C2 and C3.

    This schema does not itself decide whether either criterion passes.
    """

    tissue_sampling_recommended: bool | None = Field(
        default=None,
        description=(
            "Whether tissue sampling is explicitly recommended."
        ),
    )

    biopsy_recommended: bool | None = Field(
        default=None,
        description=(
            "Whether biopsy is explicitly recommended."
        ),
    )

    robotic_bronchoscopy_rationale: str | None = Field(
        default=None,
        description=(
            "Documented rationale for robotic bronchoscopy or the "
            "requested bronchoscopic approach."
        ),
    )

    lower_pneumothorax_risk_documented: bool | None = Field(
        default=None,
        description=(
            "Whether reduced pneumothorax risk is explicitly documented "
            "as part of the procedural rationale."
        ),
    )


# =============================================================================
# Procedure Discussion
# =============================================================================


class ClinicalNotesProcedure(ClinicalNotesModel):
    """
    Procedure information discussed in the clinical notes.

    This is intentionally separate from the Prior Authorization request.

    Later consistency/normalization logic may compare:

        requested procedure
            vs.
        clinically documented procedure
    """

    procedure_name: str | None = Field(
        default=None,
        description=(
            "Procedure discussed or recommended in the clinical notes."
        ),
    )

    planned: bool | None = Field(
        default=None,
        description=(
            "Whether the procedure is explicitly described as planned."
        ),
    )


# =============================================================================
# Root Extraction Schema
# =============================================================================


class ClinicalNotesExtraction(ClinicalNotesModel):
    """
    Complete structured extraction from one Clinical Notes / H&P document.

    Architectural distinction:

        ClinicalNotesExtraction
                │
                │ document-local observations
                ▼
        consistency / normalization
                │
                ▼
            ClinicalFacts

    The extraction schema deliberately resembles parts of ClinicalFacts but
    is not interchangeable with it.

    This distinction allows us to detect cases such as:

        Clinical Notes:
            location = RUL

        CT:
            location = LUL

    before selecting or constructing a canonical case-level value.
    """

    patient: ClinicalNotesPatient = Field(
        default_factory=ClinicalNotesPatient,
    )

    nodule: ClinicalNotesNodule = Field(
        default_factory=ClinicalNotesNodule,
    )

    pet: ClinicalNotesPET = Field(
        default_factory=ClinicalNotesPET,
    )

    history: ClinicalNotesHistory = Field(
        default_factory=ClinicalNotesHistory,
    )

    recommendation: ClinicalNotesRecommendation = Field(
        default_factory=ClinicalNotesRecommendation,
    )

    procedure: ClinicalNotesProcedure = Field(
        default_factory=ClinicalNotesProcedure,
    )