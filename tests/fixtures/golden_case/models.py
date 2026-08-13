"""
Canonical test-data builders for the supplied Prior Authorization golden case.

This module centralizes reusable test objects representing the expected
normalized state of the supplied medical case.

Production code MUST NOT import this module.

Used by:

    tests/unit/
    tests/component/
    tests/integration/
    tests/e2e/

The goal is to avoid repeating values such as:

    MRN
    Lung-RADS
    PET SUV
    FEV1
    DLCO
    PT / INR / PTT
    procedure
    CPT codes

throughout individual tests.

Important testing principle:

    Golden fixture
        +
    one controlled mutation
        ↓
    expected behavioral change

Example:

    golden case
        ↓
    INR 1.0 -> 2.8
        ↓
    only C4 should change
"""

from __future__ import annotations

from datetime import date

from app.domain.criteria import (
    CriterionCode,
    CriterionState,
)
from app.domain.documents import DocumentType
from app.domain.evidence import (
    EvidenceCollection,
    EvidenceFact,
    EvidenceValueType,
    SourceReference,
)
from app.domain.facts import (
    ClinicalFacts,
    ClinicalRecommendationFacts,
    CoagulationFacts,
    PETFacts,
    PatientIdentity,
    ProcedureRequest,
    PulmonaryFunctionFacts,
    PulmonaryNoduleFacts,
    RelevantHistoryFacts,
)
from app.reasoning.base import ReasonCriterion


# =============================================================================
# Golden Case Constants
# =============================================================================


GOLDEN_CASE_ID = "PA-2025-847291"

GOLDEN_PATIENT_NAME = "Margaret A. Johnson"
GOLDEN_PATIENT_DOB = date(1952, 3, 15)
GOLDEN_PATIENT_MRN = "847291"

GOLDEN_PROCEDURE = (
    "Robotic-Assisted Transbronchial Lung Biopsy"
)

GOLDEN_CPT_CODES = (
    "31629",
    "31632",
    "77012",
)

GOLDEN_REQUESTED_DATE = date(2025, 12, 10)

GOLDEN_NODULE_LOCATION = "Right upper lobe"
GOLDEN_NODULE_LONG_AXIS_MM = 18
GOLDEN_NODULE_SHORT_AXIS_MM = 15

GOLDEN_LUNG_RADS = "4B"
GOLDEN_SUV_MAX = 4.2

GOLDEN_FEV1_PERCENT = 62.0
GOLDEN_DLCO_PERCENT = 58.0

GOLDEN_PT_SECONDS = 12.1
GOLDEN_INR = 1.0
GOLDEN_PTT_SECONDS = 28.4


# =============================================================================
# Document IDs
# =============================================================================


PRIOR_AUTH_DOCUMENT_ID = "prior-auth-001"
CLINICAL_NOTES_DOCUMENT_ID = "clinical-001"
CT_DOCUMENT_ID = "ct-001"
LAB_DOCUMENT_ID = "labs-001"
PFT_DOCUMENT_ID = "pft-001"


# =============================================================================
# Clinical Facts
# =============================================================================


def make_golden_facts() -> ClinicalFacts:
    """
    Build the canonical normalized facts for the golden case.

    A fresh immutable-compatible object is returned for every call so tests
    can safely derive controlled mutations with model_copy().
    """

    return ClinicalFacts(
        patient=PatientIdentity(
            name=GOLDEN_PATIENT_NAME,
            date_of_birth=GOLDEN_PATIENT_DOB,
            mrn=GOLDEN_PATIENT_MRN,
        ),
        request=ProcedureRequest(
            procedure_name=GOLDEN_PROCEDURE,
            cpt_codes=list(GOLDEN_CPT_CODES),
            requested_date=GOLDEN_REQUESTED_DATE,
        ),
        nodule=PulmonaryNoduleFacts(
            location=GOLDEN_NODULE_LOCATION,
            size_long_axis_mm=GOLDEN_NODULE_LONG_AXIS_MM,
            size_short_axis_mm=GOLDEN_NODULE_SHORT_AXIS_MM,
            morphology=[
                "part-solid",
                "spiculated",
            ],
            lung_rads=GOLDEN_LUNG_RADS,
        ),
        pet=PETFacts(
            suv_max=GOLDEN_SUV_MAX,
            fdg_avid=True,
        ),
        pulmonary_function=PulmonaryFunctionFacts(
            fev1_percent_predicted=GOLDEN_FEV1_PERCENT,
            dlco_percent_predicted=GOLDEN_DLCO_PERCENT,
            procedure_tolerated=True,
        ),
        coagulation=CoagulationFacts(
            pt_seconds=GOLDEN_PT_SECONDS,
            inr=GOLDEN_INR,
            ptt_seconds=GOLDEN_PTT_SECONDS,
        ),
        recommendation=ClinicalRecommendationFacts(
            tissue_sampling_recommended=True,
            biopsy_recommended=True,
            robotic_bronchoscopy_rationale=(
                "The peripheral pulmonary lesion and documented "
                "clinical condition support robotic bronchoscopy."
            ),
            lower_pneumothorax_risk_documented=True,
        ),
        history=RelevantHistoryFacts(
            copd_documented=True,
            smoking_history_documented=True,
        ),
    )


# =============================================================================
# Evidence Factory
# =============================================================================


def make_evidence_fact(
    *,
    evidence_id: str,
    field: str,
    value: object,
    document_id: str,
    document_type: DocumentType,
    page_number: int = 1,
) -> EvidenceFact:
    """
    Construct one evidence fact.

    This factory intentionally does not run the production EvidenceBuilder.

    Unit tests that test evaluation should not also test evidence extraction.
    """

    if isinstance(value, bool):
        value_type = EvidenceValueType.BOOLEAN

    elif isinstance(value, (int, float)):
        value_type = EvidenceValueType.NUMBER

    elif isinstance(value, (list, tuple)):
        value_type = EvidenceValueType.LIST

    else:
        value_type = EvidenceValueType.STRING

    return EvidenceFact(
        evidence_id=evidence_id,
        field=field,
        value=value,
        value_type=value_type,
        source=SourceReference(
            document_id=document_id,
            document_type=document_type,
            page_number=page_number,
        ),
    )


# =============================================================================
# Golden Evidence
# =============================================================================


def make_golden_evidence(
    *,
    case_id: str = GOLDEN_CASE_ID,
) -> EvidenceCollection:
    """
    Build decision-relevant evidence for the golden case.

    The evidence set contains sufficient support for C1-C4.
    """

    return EvidenceCollection(
        case_id=case_id,
        facts=[
            # -----------------------------------------------------------------
            # C1 - Suspicious pulmonary finding
            # -----------------------------------------------------------------

            make_evidence_fact(
                evidence_id="ct.lung_rads",
                field="nodule.lung_rads",
                value=GOLDEN_LUNG_RADS,
                document_id=CT_DOCUMENT_ID,
                document_type=DocumentType.CT_CHEST,
            ),
            make_evidence_fact(
                evidence_id="ct.morphology",
                field="nodule.morphology",
                value=[
                    "part-solid",
                    "spiculated",
                ],
                document_id=CT_DOCUMENT_ID,
                document_type=DocumentType.CT_CHEST,
            ),
            make_evidence_fact(
                evidence_id="clinical.pet_suv",
                field="pet.suv_max",
                value=GOLDEN_SUV_MAX,
                document_id=CLINICAL_NOTES_DOCUMENT_ID,
                document_type=DocumentType.CLINICAL_NOTES,
            ),

            # -----------------------------------------------------------------
            # C2 - Tissue sampling recommendation
            # -----------------------------------------------------------------

            make_evidence_fact(
                evidence_id="clinical.tissue_sampling_recommended",
                field=(
                    "recommendation."
                    "tissue_sampling_recommended"
                ),
                value=True,
                document_id=CLINICAL_NOTES_DOCUMENT_ID,
                document_type=DocumentType.CLINICAL_NOTES,
            ),
            make_evidence_fact(
                evidence_id="clinical.biopsy_recommended",
                field="recommendation.biopsy_recommended",
                value=True,
                document_id=CLINICAL_NOTES_DOCUMENT_ID,
                document_type=DocumentType.CLINICAL_NOTES,
            ),

            # -----------------------------------------------------------------
            # C3 - Procedure alignment
            # -----------------------------------------------------------------

            make_evidence_fact(
                evidence_id="prior_auth.procedure",
                field="request.procedure_name",
                value=GOLDEN_PROCEDURE,
                document_id=PRIOR_AUTH_DOCUMENT_ID,
                document_type=DocumentType.PRIOR_AUTH,
            ),
            make_evidence_fact(
                evidence_id="prior_auth.cpt_codes",
                field="request.cpt_codes",
                value=list(GOLDEN_CPT_CODES),
                document_id=PRIOR_AUTH_DOCUMENT_ID,
                document_type=DocumentType.PRIOR_AUTH,
            ),
            make_evidence_fact(
                evidence_id="clinical.procedure_rationale",
                field=(
                    "recommendation."
                    "robotic_bronchoscopy_rationale"
                ),
                value=(
                    "The peripheral pulmonary lesion and documented "
                    "clinical condition support robotic bronchoscopy."
                ),
                document_id=CLINICAL_NOTES_DOCUMENT_ID,
                document_type=DocumentType.CLINICAL_NOTES,
            ),

            # -----------------------------------------------------------------
            # C4 - Pulmonary function
            # -----------------------------------------------------------------

            make_evidence_fact(
                evidence_id="pft.fev1",
                field=(
                    "pulmonary_function."
                    "fev1_percent_predicted"
                ),
                value=GOLDEN_FEV1_PERCENT,
                document_id=PFT_DOCUMENT_ID,
                document_type=DocumentType.PFT,
            ),
            make_evidence_fact(
                evidence_id="pft.dlco",
                field=(
                    "pulmonary_function."
                    "dlco_percent_predicted"
                ),
                value=GOLDEN_DLCO_PERCENT,
                document_id=PFT_DOCUMENT_ID,
                document_type=DocumentType.PFT,
            ),

            # -----------------------------------------------------------------
            # C4 - Coagulation
            # -----------------------------------------------------------------

            make_evidence_fact(
                evidence_id="labs.pt",
                field="coagulation.pt_seconds",
                value=GOLDEN_PT_SECONDS,
                document_id=LAB_DOCUMENT_ID,
                document_type=DocumentType.LAB_RESULTS,
            ),
            make_evidence_fact(
                evidence_id="labs.inr",
                field="coagulation.inr",
                value=GOLDEN_INR,
                document_id=LAB_DOCUMENT_ID,
                document_type=DocumentType.LAB_RESULTS,
            ),
            make_evidence_fact(
                evidence_id="labs.ptt",
                field="coagulation.ptt_seconds",
                value=GOLDEN_PTT_SECONDS,
                document_id=LAB_DOCUMENT_ID,
                document_type=DocumentType.LAB_RESULTS,
            ),
        ],
    )


# =============================================================================
# Reason Criteria
# =============================================================================


def make_passing_reason_criteria() -> tuple[ReasonCriterion, ...]:
    """
    Build the canonical PASS representation of C1-C4.

    These are already-evaluated criterion results.

    The reason layer must not calculate them again.
    """

    return (
        ReasonCriterion(
            criterion=CriterionCode.C1,
            state=CriterionState.PASS,
            reason=(
                "Validated evidence establishes a suspicious "
                "pulmonary finding."
            ),
        ),
        ReasonCriterion(
            criterion=CriterionCode.C2,
            state=CriterionState.PASS,
            reason=(
                "Validated documentation contains a recommendation "
                "for tissue sampling."
            ),
        ),
        ReasonCriterion(
            criterion=CriterionCode.C3,
            state=CriterionState.PASS,
            reason=(
                "The requested procedure is aligned with the "
                "validated clinical documentation."
            ),
        ),
        ReasonCriterion(
            criterion=CriterionCode.C4,
            state=CriterionState.PASS,
            reason=(
                "Validated pre-procedure evidence satisfies the "
                "configured suitability requirements."
            ),
        ),
    )


# =============================================================================
# Controlled Mutation Helpers
# =============================================================================


def make_failed_reason_criteria(
    criterion_code: CriterionCode,
) -> tuple[ReasonCriterion, ...]:
    """
    Return C1-C4 with exactly one criterion changed from PASS to FAIL.

    Useful for one-variable mutation testing.
    """

    result: list[ReasonCriterion] = []

    for item in make_passing_reason_criteria():
        if item.criterion == criterion_code:
            result.append(
                item.model_copy(
                    update={
                        "state": CriterionState.FAIL,
                        "reason": (
                            f"{criterion_code.value} was not satisfied "
                            "by the validated evidence."
                        ),
                    }
                )
            )
        else:
            result.append(item)

    return tuple(result)


def make_unknown_reason_criteria(
    criterion_code: CriterionCode,
) -> tuple[ReasonCriterion, ...]:
    """
    Return C1-C4 with exactly one criterion changed from PASS to UNKNOWN.

    UNKNOWN means insufficient evidence, not failed evidence.
    """

    result: list[ReasonCriterion] = []

    for item in make_passing_reason_criteria():
        if item.criterion == criterion_code:
            result.append(
                item.model_copy(
                    update={
                        "state": CriterionState.UNKNOWN,
                        "reason": (
                            f"{criterion_code.value} could not be "
                            "established from validated evidence."
                        ),
                    }
                )
            )
        else:
            result.append(item)

    return tuple(result)