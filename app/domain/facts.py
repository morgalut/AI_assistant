"""
Canonical clinical facts for the Prior Authorization review domain.

This module defines WHAT the system knows after document extraction and
normalization.

It does NOT define:

- how facts are extracted;
- how PDFs are parsed;
- which LLM provider is used;
- whether a criterion passes or fails;
- whether a case is approved;
- clinical thresholds.

Those responsibilities belong to other layers.

Data flow:

    PDF
      ↓
    ParsedDocument
      ↓
    LLM Extraction
      ↓
    Document-specific extraction schema
      ↓
    ClinicalFacts
      ↓
    Consistency / Evidence / Rules

Important rule:

    Missing information remains None.

The system must never silently convert missing information into:
- False
- 0
- "Normal"
- PASS
"""

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared Enums
# ---------------------------------------------------------------------------


class CoagulationStatus(str, Enum):
    """
    Normalized high-level coagulation status.

    UNKNOWN is intentionally different from NORMAL.

    The final status should normally be calculated from validated laboratory
    values by deterministic code rather than guessed by the LLM.
    """

    NORMAL = "NORMAL"
    ABNORMAL = "ABNORMAL"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# Patient Identity
# ---------------------------------------------------------------------------


class PatientIdentity(BaseModel):
    """
    Canonical patient identity extracted from a document or assembled case.

    Identity may initially be incomplete because individual documents can
    contain different subsets of the patient's information.

    Cross-document consistency is evaluated later.
    """

    name: str | None = Field(
        default=None,
        description="Patient's full name as documented.",
    )

    date_of_birth: date | None = Field(
        default=None,
        description="Patient date of birth.",
    )

    mrn: str | None = Field(
        default=None,
        description="Medical Record Number.",
    )


# ---------------------------------------------------------------------------
# Procedure Request
# ---------------------------------------------------------------------------


class ProcedureRequest(BaseModel):
    """
    Requested procedure information from the Prior Authorization packet.

    This model represents the request itself.

    It does not determine whether the procedure is appropriate.
    """

    procedure_name: str | None = Field(
        default=None,
        description="Requested medical procedure.",
    )

    cpt_codes: list[str] = Field(
        default_factory=list,
        description="Requested CPT procedure codes.",
    )

    diagnosis_codes: list[str] = Field(
        default_factory=list,
        description="Associated diagnosis codes.",
    )

    requested_date: date | None = Field(
        default=None,
        description="Requested procedure date.",
    )

    requesting_physician: str | None = Field(
        default=None,
        description="Physician requesting authorization.",
    )

    facility: str | None = Field(
        default=None,
        description="Requested facility when documented.",
    )


# ---------------------------------------------------------------------------
# Pulmonary Nodule / Imaging
# ---------------------------------------------------------------------------


class PulmonaryNoduleFacts(BaseModel):
    """
    Normalized facts describing the decision-relevant pulmonary lesion.

    The current supplied case contains a right upper lobe pulmonary nodule.

    Dimensions are stored numerically where possible instead of preserving
    only a display string such as '18 x 15 mm'.

    This allows deterministic comparisons later.
    """

    location: str | None = Field(
        default=None,
        description="Anatomical location of the pulmonary nodule.",
    )

    finding: str | None = Field(
        default=None,
        description=(
            "Canonical source-supported pulmonary finding summary. "
            "This value must come from extracted report content and must "
            "not be inferred by the API layer."
        ),
    )

    size_long_axis_mm: float | None = Field(
        default=None,
        ge=0,
        description="Long-axis lesion dimension in millimeters.",
    )

    size_short_axis_mm: float | None = Field(
        default=None,
        ge=0,
        description="Short-axis lesion dimension in millimeters.",
    )

    morphology: list[str] = Field(
        default_factory=list,
        description=(
            "Documented imaging characteristics such as "
            "'part-solid' or 'spiculated'."
        ),
    )

    lung_rads: str | None = Field(
        default=None,
        description="Documented Lung-RADS category.",
    )

    interval_growth: bool | None = Field(
        default=None,
        description=(
            "Whether interval growth is explicitly documented. "
            "None means the information is unknown."
        ),
    )


# ---------------------------------------------------------------------------
# PET Findings
# ---------------------------------------------------------------------------


class PETFacts(BaseModel):
    """
    PET-related facts relevant to the pulmonary lesion.

    PET information may come from clinical notes rather than a dedicated
    PET report in the current case packet.
    """

    suv_max: float | None = Field(
        default=None,
        ge=0,
        description="Maximum standardized uptake value (SUVmax).",
    )

    fdg_avid: bool | None = Field(
        default=None,
        description=(
            "Whether the lesion is explicitly described as FDG-avid. "
            "None means the source does not establish this fact."
        ),
    )


# ---------------------------------------------------------------------------
# Pulmonary Function
# ---------------------------------------------------------------------------


class PulmonaryFunctionFacts(BaseModel):
    """
    Decision-relevant pulmonary function measurements.

    Percent-predicted values are represented numerically so deterministic
    rule evaluation can occur later.

    No approval threshold belongs in this model.
    """

    fev1_percent_predicted: float | None = Field(
        default=None,
        ge=0,
        description="FEV1 percentage of predicted value.",
    )

    dlco_percent_predicted: float | None = Field(
        default=None,
        ge=0,
        description="DLCO percentage of predicted value.",
    )

    procedure_tolerated: bool | None = Field(
        default=None,
        description=(
            "Whether the PFT interpretation explicitly indicates that "
            "bronchoscopic procedures are expected to be tolerated."
        ),
    )


# ---------------------------------------------------------------------------
# Laboratory / Coagulation
# ---------------------------------------------------------------------------


class CoagulationFacts(BaseModel):
    """
    Coagulation measurements used during pre-procedure evaluation.

    The raw numeric measurements are preserved.

    The NORMAL/ABNORMAL interpretation should be calculated later from the
    configured rule set rather than trusted solely as free-text interpretation.
    """

    pt_seconds: float | None = Field(
        default=None,
        ge=0,
        description="Prothrombin time in seconds.",
    )

    inr: float | None = Field(
        default=None,
        ge=0,
        description="International Normalized Ratio.",
    )

    ptt_seconds: float | None = Field(
        default=None,
        ge=0,
        description="Partial thromboplastin time in seconds.",
    )

    status: CoagulationStatus = Field(
        default=CoagulationStatus.UNKNOWN,
        description=(
            "Normalized coagulation status. This should normally be derived "
            "deterministically from the numeric laboratory values."
        ),
    )


# ---------------------------------------------------------------------------
# Clinical Recommendation
# ---------------------------------------------------------------------------


class ClinicalRecommendationFacts(BaseModel):
    """
    Clinical recommendations and rationale documented in the case.

    These fields describe what the medical documentation states.

    They do NOT represent the authorization system's own decision.
    """

    tissue_sampling_recommended: bool | None = Field(
        default=None,
        description=(
            "Whether the supplied documentation explicitly recommends "
            "tissue sampling or biopsy."
        ),
    )

    biopsy_recommended: bool | None = Field(
        default=None,
        description="Whether biopsy is explicitly recommended.",
    )

    robotic_bronchoscopy_rationale: str | None = Field(
        default=None,
        description=(
            "Documented rationale for choosing robotic bronchoscopy."
        ),
    )

    lower_pneumothorax_risk_documented: bool | None = Field(
        default=None,
        description=(
            "Whether reduced pneumothorax risk is explicitly documented "
            "as part of the procedure rationale."
        ),
    )


# ---------------------------------------------------------------------------
# Relevant Medical History
# ---------------------------------------------------------------------------


class RelevantHistoryFacts(BaseModel):
    """
    Small subset of history relevant to the current authorization workflow.

    This is deliberately not a complete patient medical-history model.
    """

    copd_documented: bool | None = Field(
        default=None,
        description="Whether COPD is documented.",
    )

    smoking_history_documented: bool | None = Field(
        default=None,
        description="Whether smoking history is documented.",
    )

    prior_malignancy_documented: bool | None = Field(
        default=None,
        description="Whether prior malignancy is documented.",
    )


# ---------------------------------------------------------------------------
# Canonical Clinical Facts
# ---------------------------------------------------------------------------


class ClinicalFacts(BaseModel):
    """
    Canonical decision-relevant facts for one Prior Authorization case.

    This is the central normalized clinical model.

    Individual extraction schemas may initially produce document-specific
    models. Those results are later normalized/assembled into ClinicalFacts.

    ClinicalFacts contains facts only.

    It must NOT contain:
        C1/C2/C3/C4
        PASS/FAIL
        APPROVE/MANUAL_REVIEW
        rule thresholds
        final reason
    """

    patient: PatientIdentity = Field(
        default_factory=PatientIdentity,
    )

    request: ProcedureRequest = Field(
        default_factory=ProcedureRequest,
    )

    nodule: PulmonaryNoduleFacts = Field(
        default_factory=PulmonaryNoduleFacts,
    )

    pet: PETFacts = Field(
        default_factory=PETFacts,
    )

    pulmonary_function: PulmonaryFunctionFacts = Field(
        default_factory=PulmonaryFunctionFacts,
    )

    coagulation: CoagulationFacts = Field(
        default_factory=CoagulationFacts,
    )

    recommendation: ClinicalRecommendationFacts = Field(
        default_factory=ClinicalRecommendationFacts,
    )

    history: RelevantHistoryFacts = Field(
        default_factory=RelevantHistoryFacts,
    )