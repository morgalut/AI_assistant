"""
Unit tests for ClinicalFactsAssembler.

These tests protect the deterministic normalization boundary:

    PriorAuthExtraction
            │
    ClinicalNotesExtraction
            │
        CTExtraction
            │
    LaboratoryExtraction
            │
    PulmonaryFunctionExtraction
            │
            ▼
    ClinicalFactsAssembler
            │
            ▼
       ClinicalFacts

The assembler is responsible for deterministic representation mapping only.

These tests verify:

- all five supported document types can participate in assembly;
- Prior Authorization owns canonical request facts;
- CT owns canonical pulmonary-nodule facts;
- Clinical Notes owns PET, history, and recommendation facts;
- Laboratory Results own raw coagulation measurements;
- PFT owns pulmonary-function measurements and explicit tolerance;
- patient identity can be assembled from all document types;
- identity conflicts are not silently resolved;
- repeated Clinical Notes imaging does not override CT;
- repeated Clinical Notes procedure information does not override PA;
- missing information remains unknown;
- tuple-based extraction values are converted to canonical lists;
- no deterministic clinical/rule classification leaks into assembly;
- assembly is deterministic.

These tests deliberately do NOT test:

- PDF parsing;
- prompt rendering;
- LLM extraction;
- extraction registry routing;
- cross-document conflict reporting;
- evidence construction;
- C1-C4 evaluation;
- APPROVE / MANUAL_REVIEW;
- natural-language reason generation.

Cross-document conflict reporting belongs in:

    app.consistency.checker

The assembler only prevents contradictory identity values from being silently
selected as canonical values.
"""

from datetime import date

from app.domain.facts import CoagulationStatus
from app.extraction.assembler import (
    ClinicalFactsAssembler,
    ClinicalFactsAssemblyInput,
)
from app.extraction.schemas.clinical_notes import (
    ClinicalNotesExtraction,
    ClinicalNotesHistory,
    ClinicalNotesNodule,
    ClinicalNotesPatient,
    ClinicalNotesPET,
    ClinicalNotesProcedure,
    ClinicalNotesRecommendation,
)
from app.extraction.schemas.ct import (
    CTExtraction,
    CTNodule,
    CTPatient,
)
from app.extraction.schemas.labs import (
    CoagulationMeasurements,
    LaboratoryExtraction,
    LaboratoryPatient,
)
from app.extraction.schemas.pft import (
    PulmonaryFunctionExtraction,
    PulmonaryFunctionInterpretation,
    PulmonaryFunctionMeasurements,
    PulmonaryFunctionPatient,
)
from app.extraction.schemas.prior_auth import (
    PriorAuthExtraction,
    PriorAuthFacility,
    PriorAuthPatient,
    PriorAuthProcedure,
    PriorAuthRequestingProvider,
)


# =============================================================================
# Shared Test Data
# =============================================================================


PATIENT_NAME = "Margaret A. Johnson"
PATIENT_MRN = "847291"
PATIENT_DOB = date(
    1958,
    4,
    12,
)


# =============================================================================
# Empty Assembly
# =============================================================================


def test_empty_input_produces_empty_canonical_facts() -> None:
    """
    An empty packet must remain empty.

    The assembler must not invent default clinical facts.
    """

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput()
    )

    # Patient
    assert facts.patient.name is None
    assert facts.patient.mrn is None
    assert facts.patient.date_of_birth is None

    # Request
    assert facts.request.procedure_name is None
    assert facts.request.cpt_codes == []
    assert facts.request.diagnosis_codes == []
    assert facts.request.requested_date is None
    assert facts.request.requesting_physician is None
    assert facts.request.facility is None

    # Nodule
    assert facts.nodule.location is None
    assert facts.nodule.size_long_axis_mm is None
    assert facts.nodule.size_short_axis_mm is None
    assert facts.nodule.morphology == []
    assert facts.nodule.lung_rads is None
    assert facts.nodule.interval_growth is None

    # PET
    assert facts.pet.suv_max is None
    assert facts.pet.fdg_avid is None

    # PFT
    assert (
        facts.pulmonary_function.fev1_percent_predicted
        is None
    )
    assert (
        facts.pulmonary_function.dlco_percent_predicted
        is None
    )
    assert (
        facts.pulmonary_function.procedure_tolerated
        is None
    )

    # Laboratory
    assert facts.coagulation.pt_seconds is None
    assert facts.coagulation.inr is None
    assert facts.coagulation.ptt_seconds is None
    assert (
        facts.coagulation.status
        == CoagulationStatus.UNKNOWN
    )

    # Recommendation
    assert (
        facts.recommendation.tissue_sampling_recommended
        is None
    )
    assert (
        facts.recommendation.biopsy_recommended
        is None
    )
    assert (
        facts.recommendation.robotiс_bronchoscopy_rationale
        if False
        else True
    )

    assert (
        facts.recommendation.robotiс_bronchoscopy_rationale
        if False
        else True
    )

    assert (
        facts.recommendation.robotic_bronchoscopy_rationale
        is None
    )
    assert (
        facts.recommendation.lower_pneumothorax_risk_documented
        is None
    )

    # History
    assert facts.history.copd_documented is None
    assert (
        facts.history.smoking_history_documented
        is None
    )
    assert (
        facts.history.prior_malignancy_documented
        is None
    )


# =============================================================================
# Prior Authorization Mapping
# =============================================================================


def test_prior_auth_request_is_mapped_to_clinical_facts() -> None:
    """
    Prior Authorization is the canonical source for the requested procedure.
    """

    extraction = PriorAuthExtraction(
        procedure=PriorAuthProcedure(
            procedure_name="Robotic bronchoscopy",
            cpt_codes=(
                "31627",
                "31654",
            ),
            diagnosis_codes=(
                "R91.1",
            ),
            requested_date=date(
                2025,
                6,
                20,
            ),
        ),
        requesting_provider=PriorAuthRequestingProvider(
            name="Dr. Sarah Miller",
        ),
        facility=PriorAuthFacility(
            name="Central Medical Center",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            prior_auth=extraction,
        )
    )

    assert (
        facts.request.procedure_name
        == "Robotic bronchoscopy"
    )
    assert facts.request.cpt_codes == [
        "31627",
        "31654",
    ]
    assert facts.request.diagnosis_codes == [
        "R91.1",
    ]
    assert facts.request.requested_date == date(
        2025,
        6,
        20,
    )
    assert (
        facts.request.requesting_physician
        == "Dr. Sarah Miller"
    )
    assert (
        facts.request.facility
        == "Central Medical Center"
    )


def test_prior_auth_tuple_codes_become_canonical_lists() -> None:
    """
    Extraction schemas use immutable tuples while ClinicalFacts uses lists.

    The assembler owns this representation conversion.
    """

    extraction = PriorAuthExtraction(
        procedure=PriorAuthProcedure(
            cpt_codes=(
                "31627",
                "31654",
            ),
            diagnosis_codes=(
                "R91.1",
                "J44.9",
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            prior_auth=extraction,
        )
    )

    assert facts.request.cpt_codes == [
        "31627",
        "31654",
    ]
    assert isinstance(
        facts.request.cpt_codes,
        list,
    )

    assert facts.request.diagnosis_codes == [
        "R91.1",
        "J44.9",
    ]
    assert isinstance(
        facts.request.diagnosis_codes,
        list,
    )


def test_missing_prior_auth_produces_empty_request() -> None:
    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput()
    )

    assert facts.request.procedure_name is None
    assert facts.request.cpt_codes == []
    assert facts.request.diagnosis_codes == []
    assert facts.request.requested_date is None
    assert facts.request.requesting_physician is None
    assert facts.request.facility is None


# =============================================================================
# CT Mapping
# =============================================================================


def test_ct_nodule_is_mapped_to_clinical_facts() -> None:
    """
    Dedicated CT findings become the canonical imaging facts.
    """

    extraction = CTExtraction(
        nodule=CTNodule(
            location="RUL",
            size_long_axis_mm=18.0,
            size_short_axis_mm=15.0,
            morphology=(
                "part-solid",
                "spiculated",
            ),
            lung_rads="4B",
            interval_growth=True,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            ct=extraction,
        )
    )

    assert facts.nodule.location == "RUL"
    assert facts.nodule.size_long_axis_mm == 18.0
    assert facts.nodule.size_short_axis_mm == 15.0

    assert facts.nodule.morphology == [
        "part-solid",
        "spiculated",
    ]

    assert isinstance(
        facts.nodule.morphology,
        list,
    )

    assert facts.nodule.lung_rads == "4B"
    assert facts.nodule.interval_growth is True


def test_missing_ct_values_remain_unknown() -> None:
    extraction = CTExtraction(
        nodule=CTNodule(
            location="RUL",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            ct=extraction,
        )
    )

    assert facts.nodule.location == "RUL"
    assert facts.nodule.size_long_axis_mm is None
    assert facts.nodule.size_short_axis_mm is None
    assert facts.nodule.morphology == []
    assert facts.nodule.lung_rads is None

    # Critical:
    # absence of growth documentation is NOT "no growth".
    assert facts.nodule.interval_growth is None


# =============================================================================
# CT Ownership
# =============================================================================


def test_clinical_notes_nodule_does_not_override_ct() -> None:
    """
    Clinical Notes may repeat imaging findings.

    CT remains the canonical imaging source.

    This deliberately creates contradictory values to prove that the
    assembler does not silently prefer the Clinical Notes version.
    """

    ct = CTExtraction(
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

    clinical_notes = ClinicalNotesExtraction(
        nodule=ClinicalNotesNodule(
            location="LUL",
            size_long_axis_mm=9.0,
            size_short_axis_mm=8.0,
            morphology=(
                "smooth",
            ),
            lung_rads="2",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            ct=ct,
            clinical_notes=clinical_notes,
        )
    )

    assert facts.nodule.location == "RUL"
    assert facts.nodule.size_long_axis_mm == 18.0
    assert facts.nodule.size_short_axis_mm == 15.0
    assert facts.nodule.morphology == [
        "part-solid",
        "spiculated",
    ]
    assert facts.nodule.lung_rads == "4B"


def test_clinical_notes_nodule_is_not_used_as_ct_fallback() -> None:
    """
    Source ownership must remain explicit.

    If CT is absent, the assembler must not automatically promote repeated
    Clinical Notes imaging into canonical CT facts.

    Changing this behavior requires an explicit normalization policy.
    """

    clinical_notes = ClinicalNotesExtraction(
        nodule=ClinicalNotesNodule(
            location="RUL",
            size_long_axis_mm=18.0,
            lung_rads="4B",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=clinical_notes,
        )
    )

    assert facts.nodule.location is None
    assert facts.nodule.size_long_axis_mm is None
    assert facts.nodule.lung_rads is None


# =============================================================================
# Clinical Notes PET Mapping
# =============================================================================


def test_clinical_notes_pet_is_mapped() -> None:
    extraction = ClinicalNotesExtraction(
        pet=ClinicalNotesPET(
            suv_max=6.2,
            fdg_avid=True,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=extraction,
        )
    )

    assert facts.pet.suv_max == 6.2
    assert facts.pet.fdg_avid is True


def test_missing_pet_values_remain_unknown() -> None:
    extraction = ClinicalNotesExtraction()

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=extraction,
        )
    )

    assert facts.pet.suv_max is None
    assert facts.pet.fdg_avid is None


def test_ct_does_not_infer_pet_findings() -> None:
    """
    Suspicious CT findings must never become PET findings.

    The assembler performs mapping, not clinical inference.
    """

    ct = CTExtraction(
        nodule=CTNodule(
            size_long_axis_mm=18.0,
            morphology=(
                "spiculated",
            ),
            lung_rads="4B",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            ct=ct,
        )
    )

    assert facts.pet.suv_max is None
    assert facts.pet.fdg_avid is None


# =============================================================================
# Clinical Notes History Mapping
# =============================================================================


def test_clinical_notes_history_is_mapped() -> None:
    extraction = ClinicalNotesExtraction(
        history=ClinicalNotesHistory(
            copd_documented=True,
            smoking_history_documented=True,
            prior_malignancy_documented=False,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=extraction,
        )
    )

    assert facts.history.copd_documented is True
    assert (
        facts.history.smoking_history_documented
        is True
    )

    # Explicit False must survive assembly.
    assert (
        facts.history.prior_malignancy_documented
        is False
    )


def test_missing_history_values_remain_none_not_false() -> None:
    extraction = ClinicalNotesExtraction(
        history=ClinicalNotesHistory()
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=extraction,
        )
    )

    assert facts.history.copd_documented is None
    assert (
        facts.history.smoking_history_documented
        is None
    )
    assert (
        facts.history.prior_malignancy_documented
        is None
    )


# =============================================================================
# Clinical Notes Recommendation Mapping
# =============================================================================


def test_clinical_notes_recommendation_is_mapped() -> None:
    extraction = ClinicalNotesExtraction(
        recommendation=ClinicalNotesRecommendation(
            tissue_sampling_recommended=True,
            biopsy_recommended=True,
            robotic_bronchoscopy_rationale=(
                "Peripheral lesion location favors robotic navigation."
            ),
            lower_pneumothorax_risk_documented=True,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=extraction,
        )
    )

    assert (
        facts.recommendation.tissue_sampling_recommended
        is True
    )
    assert (
        facts.recommendation.biopsy_recommended
        is True
    )
    assert (
        facts.recommendation.robotic_bronchoscopy_rationale
        == (
            "Peripheral lesion location favors robotic "
            "navigation."
        )
    )
    assert (
        facts.recommendation.lower_pneumothorax_risk_documented
        is True
    )


def test_missing_recommendation_values_remain_unknown() -> None:
    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=ClinicalNotesExtraction(),
        )
    )

    assert (
        facts.recommendation.tissue_sampling_recommended
        is None
    )
    assert (
        facts.recommendation.biopsy_recommended
        is None
    )
    assert (
        facts.recommendation.robotic_bronchoscopy_rationale
        is None
    )
    assert (
        facts.recommendation.lower_pneumothorax_risk_documented
        is None
    )


# =============================================================================
# Prior Authorization Procedure Ownership
# =============================================================================


def test_clinical_notes_procedure_does_not_override_prior_auth() -> None:
    """
    Prior Authorization owns the requested procedure.

    Clinical Notes may describe another procedure, but that disagreement
    belongs to consistency checking.
    """

    prior_auth = PriorAuthExtraction(
        procedure=PriorAuthProcedure(
            procedure_name="Robotic bronchoscopy",
        ),
    )

    clinical_notes = ClinicalNotesExtraction(
        procedure=ClinicalNotesProcedure(
            procedure_name="CT-guided biopsy",
            planned=True,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            prior_auth=prior_auth,
            clinical_notes=clinical_notes,
        )
    )

    assert (
        facts.request.procedure_name
        == "Robotic bronchoscopy"
    )


def test_clinical_notes_procedure_is_not_used_as_pa_fallback() -> None:
    """
    Missing PA request data must not automatically be replaced by the
    procedure discussed in Clinical Notes.

    They represent different source concepts.
    """

    clinical_notes = ClinicalNotesExtraction(
        procedure=ClinicalNotesProcedure(
            procedure_name="Robotic bronchoscopy",
            planned=True,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=clinical_notes,
        )
    )

    assert facts.request.procedure_name is None


# =============================================================================
# Laboratory Mapping
# =============================================================================


def test_laboratory_values_are_mapped_to_clinical_facts() -> None:
    extraction = LaboratoryExtraction(
        coagulation=CoagulationMeasurements(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            laboratory=extraction,
        )
    )

    assert facts.coagulation.pt_seconds == 12.1
    assert facts.coagulation.inr == 1.0
    assert facts.coagulation.ptt_seconds == 28.4


def test_assembler_does_not_classify_coagulation() -> None:
    """
    Apparently normal measurements must not cause the assembler to perform
    deterministic coagulation classification or C4 evaluation.
    """

    extraction = LaboratoryExtraction(
        coagulation=CoagulationMeasurements(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            laboratory=extraction,
        )
    )

    assert (
        facts.coagulation.status
        == CoagulationStatus.UNKNOWN
    )


def test_partial_laboratory_values_remain_partial() -> None:
    laboratory = LaboratoryExtraction(
        coagulation=CoagulationMeasurements(
            inr=1.0,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            laboratory=laboratory,
        )
    )

    assert facts.coagulation.pt_seconds is None
    assert facts.coagulation.inr == 1.0
    assert facts.coagulation.ptt_seconds is None

    assert (
        facts.coagulation.status
        == CoagulationStatus.UNKNOWN
    )


# =============================================================================
# PFT Mapping
# =============================================================================


def test_pft_values_are_mapped_to_clinical_facts() -> None:
    extraction = PulmonaryFunctionExtraction(
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            dlco_percent_predicted=58.0,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            pulmonary_function=extraction,
        )
    )

    assert (
        facts.pulmonary_function.fev1_percent_predicted
        == 62.0
    )
    assert (
        facts.pulmonary_function.dlco_percent_predicted
        == 58.0
    )


def test_explicit_procedure_tolerance_is_mapped() -> None:
    extraction = PulmonaryFunctionExtraction(
        interpretation=PulmonaryFunctionInterpretation(
            procedure_tolerated=True,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            pulmonary_function=extraction,
        )
    )

    assert (
        facts.pulmonary_function.procedure_tolerated
        is True
    )


def test_explicit_negative_procedure_tolerance_is_preserved() -> None:
    """
    Explicit False is information.

    It must not be converted to None.
    """

    extraction = PulmonaryFunctionExtraction(
        interpretation=PulmonaryFunctionInterpretation(
            procedure_tolerated=False,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            pulmonary_function=extraction,
        )
    )

    assert (
        facts.pulmonary_function.procedure_tolerated
        is False
    )


def test_missing_tolerance_remains_unknown() -> None:
    extraction = PulmonaryFunctionExtraction(
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
            dlco_percent_predicted=58.0,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            pulmonary_function=extraction,
        )
    )

    assert (
        facts.pulmonary_function.procedure_tolerated
        is None
    )


def test_partial_pft_values_remain_partial() -> None:
    pft = PulmonaryFunctionExtraction(
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=62.0,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            pulmonary_function=pft,
        )
    )

    assert (
        facts.pulmonary_function.fev1_percent_predicted
        == 62.0
    )
    assert (
        facts.pulmonary_function.dlco_percent_predicted
        is None
    )
    assert (
        facts.pulmonary_function.procedure_tolerated
        is None
    )


# =============================================================================
# Identity - Individual Documents
# =============================================================================


def test_identity_from_prior_auth_is_preserved() -> None:
    extraction = PriorAuthExtraction(
        patient=PriorAuthPatient(
            name=PATIENT_NAME,
            mrn=PATIENT_MRN,
            date_of_birth=PATIENT_DOB,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            prior_auth=extraction,
        )
    )

    assert facts.patient.name == PATIENT_NAME
    assert facts.patient.mrn == PATIENT_MRN
    assert facts.patient.date_of_birth == PATIENT_DOB


def test_identity_from_clinical_notes_is_preserved() -> None:
    extraction = ClinicalNotesExtraction(
        patient=ClinicalNotesPatient(
            name=PATIENT_NAME,
            mrn=PATIENT_MRN,
            date_of_birth=PATIENT_DOB,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            clinical_notes=extraction,
        )
    )

    assert facts.patient.name == PATIENT_NAME
    assert facts.patient.mrn == PATIENT_MRN
    assert facts.patient.date_of_birth == PATIENT_DOB


def test_identity_from_ct_is_preserved() -> None:
    extraction = CTExtraction(
        patient=CTPatient(
            name=PATIENT_NAME,
            mrn=PATIENT_MRN,
            date_of_birth=PATIENT_DOB,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            ct=extraction,
        )
    )

    assert facts.patient.name == PATIENT_NAME
    assert facts.patient.mrn == PATIENT_MRN
    assert facts.patient.date_of_birth == PATIENT_DOB


def test_identity_from_laboratory_is_preserved() -> None:
    extraction = LaboratoryExtraction(
        patient=LaboratoryPatient(
            name=PATIENT_NAME,
            mrn=PATIENT_MRN,
            date_of_birth=PATIENT_DOB,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            laboratory=extraction,
        )
    )

    assert facts.patient.name == PATIENT_NAME
    assert facts.patient.mrn == PATIENT_MRN
    assert facts.patient.date_of_birth == PATIENT_DOB


def test_identity_from_pft_is_preserved() -> None:
    extraction = PulmonaryFunctionExtraction(
        patient=PulmonaryFunctionPatient(
            name=PATIENT_NAME,
            mrn=PATIENT_MRN,
            date_of_birth=PATIENT_DOB,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            pulmonary_function=extraction,
        )
    )

    assert facts.patient.name == PATIENT_NAME
    assert facts.patient.mrn == PATIENT_MRN
    assert facts.patient.date_of_birth == PATIENT_DOB


# =============================================================================
# Identity - Five-Document Agreement
# =============================================================================


def test_matching_identity_across_all_five_documents_is_preserved() -> None:
    """
    All five supported document types participate in identity assembly.
    """

    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            patient=PriorAuthPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
        ),
        clinical_notes=ClinicalNotesExtraction(
            patient=ClinicalNotesPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
        ),
        ct=CTExtraction(
            patient=CTPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
        ),
        laboratory=LaboratoryExtraction(
            patient=LaboratoryPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
        ),
        pulmonary_function=PulmonaryFunctionExtraction(
            patient=PulmonaryFunctionPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    assert facts.patient.name == PATIENT_NAME
    assert facts.patient.mrn == PATIENT_MRN
    assert facts.patient.date_of_birth == PATIENT_DOB


def test_missing_identity_in_some_documents_does_not_erase_known_value() -> None:
    """
    Missing is not disagreement.

    Documents that do not establish an identity field must not erase an
    otherwise consistently established value.
    """

    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            patient=PriorAuthPatient(
                mrn=PATIENT_MRN,
            ),
        ),
        clinical_notes=ClinicalNotesExtraction(),
        ct=CTExtraction(
            patient=CTPatient(
                mrn=PATIENT_MRN,
            ),
        ),
        laboratory=LaboratoryExtraction(),
        pulmonary_function=PulmonaryFunctionExtraction(),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    assert facts.patient.mrn == PATIENT_MRN


# =============================================================================
# Identity - Conflict Protection
# =============================================================================


def test_conflicting_mrn_is_not_silently_selected() -> None:
    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            patient=PriorAuthPatient(
                mrn=PATIENT_MRN,
            ),
        ),
        ct=CTExtraction(
            patient=CTPatient(
                mrn="999999",
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    assert facts.patient.mrn is None


def test_conflicting_name_is_not_silently_selected() -> None:
    source = ClinicalFactsAssemblyInput(
        clinical_notes=ClinicalNotesExtraction(
            patient=ClinicalNotesPatient(
                name=PATIENT_NAME,
            ),
        ),
        laboratory=LaboratoryExtraction(
            patient=LaboratoryPatient(
                name="Different Patient",
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    assert facts.patient.name is None


def test_conflicting_date_of_birth_is_not_silently_selected() -> None:
    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            patient=PriorAuthPatient(
                date_of_birth=PATIENT_DOB,
            ),
        ),
        pulmonary_function=PulmonaryFunctionExtraction(
            patient=PulmonaryFunctionPatient(
                date_of_birth=date(
                    1960,
                    1,
                    1,
                ),
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    assert facts.patient.date_of_birth is None


def test_one_conflicting_identity_field_does_not_erase_other_fields() -> None:
    """
    Identity fields are reconciled independently.

    A conflicting MRN must not erase an otherwise consistent name and DOB.
    """

    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            patient=PriorAuthPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
        ),
        ct=CTExtraction(
            patient=CTPatient(
                name=PATIENT_NAME,
                mrn="999999",
                date_of_birth=PATIENT_DOB,
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    assert facts.patient.name == PATIENT_NAME
    assert facts.patient.date_of_birth == PATIENT_DOB

    assert facts.patient.mrn is None


# =============================================================================
# Identity - No Hidden Normalization
# =============================================================================


def test_assembler_does_not_normalize_patient_names() -> None:
    """
    Identity normalization belongs to ConsistencyChecker.

    The assembler currently performs exact equality only.

    This test protects that separation of responsibility.
    """

    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            patient=PriorAuthPatient(
                name="Margaret A. Johnson",
            ),
        ),
        ct=CTExtraction(
            patient=CTPatient(
                name="MARGARET A JOHNSON",
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    assert facts.patient.name is None


def test_assembler_does_not_normalize_mrn_formatting() -> None:
    """
    MRN normalization belongs to ConsistencyChecker.

    The assembler must not quietly implement a second normalization policy.
    """

    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            patient=PriorAuthPatient(
                mrn="847291",
            ),
        ),
        ct=CTExtraction(
            patient=CTPatient(
                mrn="MRN-847291",
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    assert facts.patient.mrn is None


# =============================================================================
# Full Five-Document Golden Assembly
# =============================================================================


def test_all_five_documents_build_complete_canonical_facts() -> None:
    """
    Golden assembler test.

    This verifies the complete normalization path for all five supported
    document types without involving parsers, LLMs, evidence, or rules.
    """

    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            patient=PriorAuthPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
            procedure=PriorAuthProcedure(
                procedure_name="Robotic bronchoscopy",
                cpt_codes=(
                    "31627",
                ),
                diagnosis_codes=(
                    "R91.1",
                ),
                requested_date=date(
                    2025,
                    6,
                    20,
                ),
            ),
            requesting_provider=PriorAuthRequestingProvider(
                name="Dr. Sarah Miller",
            ),
            facility=PriorAuthFacility(
                name="Central Medical Center",
            ),
        ),
        clinical_notes=ClinicalNotesExtraction(
            patient=ClinicalNotesPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
            pet=ClinicalNotesPET(
                suv_max=6.2,
                fdg_avid=True,
            ),
            history=ClinicalNotesHistory(
                copd_documented=True,
                smoking_history_documented=True,
                prior_malignancy_documented=False,
            ),
            recommendation=ClinicalNotesRecommendation(
                tissue_sampling_recommended=True,
                biopsy_recommended=True,
                robotic_bronchoscopy_rationale=(
                    "Peripheral lesion location favors robotic navigation."
                ),
                lower_pneumothorax_risk_documented=True,
            ),
        ),
        ct=CTExtraction(
            patient=CTPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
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
                interval_growth=True,
            ),
        ),
        laboratory=LaboratoryExtraction(
            patient=LaboratoryPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
            coagulation=CoagulationMeasurements(
                pt_seconds=12.1,
                inr=1.0,
                ptt_seconds=28.4,
            ),
        ),
        pulmonary_function=PulmonaryFunctionExtraction(
            patient=PulmonaryFunctionPatient(
                name=PATIENT_NAME,
                mrn=PATIENT_MRN,
                date_of_birth=PATIENT_DOB,
            ),
            measurements=PulmonaryFunctionMeasurements(
                fev1_percent_predicted=62.0,
                dlco_percent_predicted=58.0,
            ),
            interpretation=PulmonaryFunctionInterpretation(
                procedure_tolerated=True,
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        source
    )

    # Patient
    assert facts.patient.name == PATIENT_NAME
    assert facts.patient.mrn == PATIENT_MRN
    assert facts.patient.date_of_birth == PATIENT_DOB

    # Request
    assert (
        facts.request.procedure_name
        == "Robotic bronchoscopy"
    )
    assert facts.request.cpt_codes == [
        "31627",
    ]
    assert facts.request.diagnosis_codes == [
        "R91.1",
    ]
    assert facts.request.requested_date == date(
        2025,
        6,
        20,
    )
    assert (
        facts.request.requesting_physician
        == "Dr. Sarah Miller"
    )
    assert (
        facts.request.facility
        == "Central Medical Center"
    )

    # Imaging
    assert facts.nodule.location == "RUL"
    assert facts.nodule.size_long_axis_mm == 18.0
    assert facts.nodule.size_short_axis_mm == 15.0
    assert facts.nodule.morphology == [
        "part-solid",
        "spiculated",
    ]
    assert facts.nodule.lung_rads == "4B"
    assert facts.nodule.interval_growth is True

    # PET
    assert facts.pet.suv_max == 6.2
    assert facts.pet.fdg_avid is True

    # History
    assert facts.history.copd_documented is True
    assert (
        facts.history.smoking_history_documented
        is True
    )
    assert (
        facts.history.prior_malignancy_documented
        is False
    )

    # Recommendation
    assert (
        facts.recommendation.tissue_sampling_recommended
        is True
    )
    assert (
        facts.recommendation.biopsy_recommended
        is True
    )
    assert (
        facts.recommendation.robotic_bronchoscopy_rationale
        == (
            "Peripheral lesion location favors robotic "
            "navigation."
        )
    )
    assert (
        facts.recommendation.lower_pneumothorax_risk_documented
        is True
    )

    # Laboratory
    assert facts.coagulation.pt_seconds == 12.1
    assert facts.coagulation.inr == 1.0
    assert facts.coagulation.ptt_seconds == 28.4

    # Assembly must not perform classification.
    assert (
        facts.coagulation.status
        == CoagulationStatus.UNKNOWN
    )

    # PFT
    assert (
        facts.pulmonary_function.fev1_percent_predicted
        == 62.0
    )
    assert (
        facts.pulmonary_function.dlco_percent_predicted
        == 58.0
    )
    assert (
        facts.pulmonary_function.procedure_tolerated
        is True
    )


# =============================================================================
# No Cross-Domain Inference
# =============================================================================


def test_assembler_does_not_infer_recommendation_from_suspicious_ct() -> None:
    """
    A suspicious CT does not automatically establish a clinical
    recommendation.

    That would cross the extraction/normalization boundary.
    """

    ct = CTExtraction(
        nodule=CTNodule(
            size_long_axis_mm=18.0,
            morphology=(
                "spiculated",
            ),
            lung_rads="4B",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            ct=ct,
        )
    )

    assert (
        facts.recommendation.tissue_sampling_recommended
        is None
    )
    assert (
        facts.recommendation.biopsy_recommended
        is None
    )


def test_assembler_does_not_infer_pft_tolerance_from_numbers() -> None:
    """
    Numeric PFT values alone must not create procedure tolerance.
    """

    pft = PulmonaryFunctionExtraction(
        measurements=PulmonaryFunctionMeasurements(
            fev1_percent_predicted=90.0,
            dlco_percent_predicted=90.0,
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            pulmonary_function=pft,
        )
    )

    assert (
        facts.pulmonary_function.procedure_tolerated
        is None
    )


# =============================================================================
# Determinism
# =============================================================================


def test_same_assembly_input_produces_same_facts() -> None:
    source = ClinicalFactsAssemblyInput(
        prior_auth=PriorAuthExtraction(
            procedure=PriorAuthProcedure(
                procedure_name="Robotic bronchoscopy",
                cpt_codes=(
                    "31627",
                ),
            ),
        ),
        clinical_notes=ClinicalNotesExtraction(
            pet=ClinicalNotesPET(
                suv_max=6.2,
                fdg_avid=True,
            ),
        ),
        ct=CTExtraction(
            nodule=CTNodule(
                location="RUL",
                size_long_axis_mm=18.0,
                lung_rads="4B",
            ),
        ),
        laboratory=LaboratoryExtraction(
            coagulation=CoagulationMeasurements(
                pt_seconds=12.1,
                inr=1.0,
                ptt_seconds=28.4,
            ),
        ),
        pulmonary_function=PulmonaryFunctionExtraction(
            measurements=PulmonaryFunctionMeasurements(
                fev1_percent_predicted=62.0,
                dlco_percent_predicted=58.0,
            ),
        ),
    )

    assembler = ClinicalFactsAssembler()

    first = assembler.assemble(
        source
    )
    second = assembler.assemble(
        source
    )

    assert first == second

    assert (
        first.model_dump(
            mode="json"
        )
        == second.model_dump(
            mode="json"
        )
    )