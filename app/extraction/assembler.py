"""
Case-level clinical-facts assembler.

This module converts validated document-specific extraction results into the
canonical ClinicalFacts domain model.

Architecture:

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
            │
      ┌─────┴─────┐
      ▼           ▼
 consistency    evidence
                  │
                  ▼
                C1-C4


Purpose
-------

Document-specific extraction models answer:

    "What did this individual document say?"

ClinicalFacts answers:

    "What canonical decision-relevant facts are available to the
     deterministic case-level pipeline?"

Those concepts must remain separate.

The assembler is the deterministic boundary that maps validated,
document-local extraction results into the canonical ClinicalFacts model.


Responsibilities
----------------

This module may:

- copy validated extraction values into ClinicalFacts;
- combine complementary facts from different document types;
- preserve missing information as None;
- perform deterministic representation mapping;
- convert extraction tuples into canonical list representations;
- use explicitly defined source ownership;
- avoid selecting a value when patient identity sources disagree.

This module must NOT:

- call an LLM;
- parse PDFs;
- select prompts;
- select extraction schemas;
- evaluate C1-C4;
- make an APPROVE or MANUAL_REVIEW decision;
- resolve material cross-document conflicts;
- invent missing clinical information;
- infer PET findings from CT findings;
- infer recommendations from imaging findings;
- apply medical thresholds;
- classify coagulation measurements;
- silently let repeated Clinical Notes values override dedicated sources.


Canonical source ownership
--------------------------

The current workflow defines the following source ownership.

Prior Authorization:
    - requested procedure;
    - CPT codes;
    - diagnosis codes;
    - requested date;
    - requesting physician;
    - requested facility;
    - patient identity candidate.

Clinical Notes:
    - PET findings;
    - relevant history;
    - documented clinical recommendation;
    - patient identity candidate.

CT Chest:
    - canonical pulmonary nodule / imaging facts;
    - patient identity candidate.

Laboratory Results:
    - coagulation measurements;
    - patient identity candidate.

Pulmonary Function Tests:
    - pulmonary-function measurements;
    - explicitly documented procedure tolerance;
    - patient identity candidate.


Important repeated-data rule
----------------------------

Clinical Notes may repeat:

    nodule information
    procedure information

but those values do not automatically become canonical.

For example:

    Clinical Notes nodule
        vs.
    CT nodule

must be available to consistency checking.

The assembler uses CT as the canonical imaging source.

Likewise:

    Clinical Notes procedure
        vs.
    Prior Authorization requested procedure

must be available to consistency checking.

The assembler uses Prior Authorization as the canonical request source.


Identity rule
-------------

Patient identity is different because no single source is silently trusted.

All available non-null patient identity values participate.

If available values disagree, the canonical field remains None.

The consistency layer is responsible for recording the actual conflict.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TypeVar

from app.domain.facts import (
    ClinicalFacts,
    ClinicalRecommendationFacts,
    CoagulationFacts,
    CoagulationStatus,
    PatientIdentity,
    PETFacts,
    ProcedureRequest,
    PulmonaryFunctionFacts,
    PulmonaryNoduleFacts,
    RelevantHistoryFacts,
)
from app.extraction.schemas.clinical_notes import (
    ClinicalNotesExtraction,
)
from app.extraction.schemas.ct import CTExtraction
from app.extraction.schemas.labs import LaboratoryExtraction
from app.extraction.schemas.pft import PulmonaryFunctionExtraction
from app.extraction.schemas.prior_auth import PriorAuthExtraction


# =============================================================================
# Generic Helper Type
# =============================================================================


T = TypeVar("T")


# =============================================================================
# Assembly Input
# =============================================================================


@dataclass(
    frozen=True,
    slots=True,
)
class ClinicalFactsAssemblyInput:
    """
    Validated document-specific extraction results available for assembly.

    Every document extraction is optional.

    This is intentional.

    The application must be able to represent incomplete medical packets
    without fabricating replacement information.

    Example:

        ClinicalFactsAssemblyInput(
            prior_auth=prior_auth_extraction,
            clinical_notes=clinical_notes_extraction,
            ct=ct_extraction,
            laboratory=laboratory_extraction,
            pulmonary_function=pft_extraction,
        )

    Missing documents remain None.
    """

    prior_auth: PriorAuthExtraction | None = None

    clinical_notes: ClinicalNotesExtraction | None = None

    ct: CTExtraction | None = None

    laboratory: LaboratoryExtraction | None = None

    pulmonary_function: PulmonaryFunctionExtraction | None = None


# =============================================================================
# Assembler
# =============================================================================


class ClinicalFactsAssembler:
    """
    Deterministically assemble document-local extraction results.

    Identical ClinicalFactsAssemblyInput must always produce identical
    ClinicalFacts.

    No external service or LLM is allowed at this boundary.
    """

    def assemble(
        self,
        source: ClinicalFactsAssemblyInput,
    ) -> ClinicalFacts:
        """
        Build canonical ClinicalFacts.

        Each canonical section is delegated to a focused mapping method.

        This keeps the mapping rules explicit and independently testable.
        """

        return ClinicalFacts(
            patient=self._build_patient(
                source
            ),
            request=self._build_request(
                source.prior_auth
            ),
            nodule=self._build_nodule(
                source.ct
            ),
            pet=self._build_pet(
                source.clinical_notes
            ),
            pulmonary_function=self._build_pulmonary_function(
                source.pulmonary_function
            ),
            coagulation=self._build_coagulation(
                source.laboratory
            ),
            recommendation=self._build_recommendation(
                source.clinical_notes
            ),
            history=self._build_history(
                source.clinical_notes
            ),
        )

    # =========================================================================
    # Patient Identity
    # =========================================================================

    @staticmethod
    def _build_patient(
        source: ClinicalFactsAssemblyInput,
    ) -> PatientIdentity:
        """
        Build canonical patient identity from all available documents.

        A value is accepted only when all available non-null values for that
        field agree exactly.

        Example:

            PA MRN       = "847291"
            Notes MRN    = "847291"
            CT MRN       = "847291"
            Labs MRN     = "847291"
            PFT MRN      = "847291"

                -> "847291"

        Conflict example:

            PA MRN       = "847291"
            CT MRN       = "999999"

                -> None

        This method does not create ConsistencyConflict objects.

        Conflict reporting belongs to app.consistency.checker.
        """

        names: list[str] = []
        mrns: list[str] = []
        dates_of_birth: list[date] = []

        # ---------------------------------------------------------------------
        # Prior Authorization
        # ---------------------------------------------------------------------

        if source.prior_auth is not None:
            patient = source.prior_auth.patient

            _append_if_not_none(
                names,
                patient.name,
            )

            _append_if_not_none(
                mrns,
                patient.mrn,
            )

            _append_if_not_none(
                dates_of_birth,
                patient.date_of_birth,
            )

        # ---------------------------------------------------------------------
        # Clinical Notes
        # ---------------------------------------------------------------------

        if source.clinical_notes is not None:
            patient = source.clinical_notes.patient

            _append_if_not_none(
                names,
                patient.name,
            )

            _append_if_not_none(
                mrns,
                patient.mrn,
            )

            _append_if_not_none(
                dates_of_birth,
                patient.date_of_birth,
            )

        # ---------------------------------------------------------------------
        # CT Chest
        # ---------------------------------------------------------------------

        if source.ct is not None:
            patient = source.ct.patient

            _append_if_not_none(
                names,
                patient.name,
            )

            _append_if_not_none(
                mrns,
                patient.mrn,
            )

            _append_if_not_none(
                dates_of_birth,
                patient.date_of_birth,
            )

        # ---------------------------------------------------------------------
        # Laboratory Results
        # ---------------------------------------------------------------------

        if source.laboratory is not None:
            patient = source.laboratory.patient

            _append_if_not_none(
                names,
                patient.name,
            )

            _append_if_not_none(
                mrns,
                patient.mrn,
            )

            _append_if_not_none(
                dates_of_birth,
                patient.date_of_birth,
            )

        # ---------------------------------------------------------------------
        # Pulmonary Function Tests
        # ---------------------------------------------------------------------

        if source.pulmonary_function is not None:
            patient = source.pulmonary_function.patient

            _append_if_not_none(
                names,
                patient.name,
            )

            _append_if_not_none(
                mrns,
                patient.mrn,
            )

            _append_if_not_none(
                dates_of_birth,
                patient.date_of_birth,
            )

        return PatientIdentity(
            name=_single_consistent_value(
                names
            ),
            date_of_birth=_single_consistent_value(
                dates_of_birth
            ),
            mrn=_single_consistent_value(
                mrns
            ),
        )

    # =========================================================================
    # Procedure Request
    # =========================================================================

    @staticmethod
    def _build_request(
        extraction: PriorAuthExtraction | None,
    ) -> ProcedureRequest:
        """
        Map the Prior Authorization request into canonical procedure facts.

        Prior Authorization owns the canonical requested-procedure fields.

        Clinical Notes may independently describe a planned/recommended
        procedure, but that information must not silently replace the
        authorization request.

        Mapping:

            procedure.procedure_name
                -> request.procedure_name

            procedure.cpt_codes
                -> request.cpt_codes

            procedure.diagnosis_codes
                -> request.diagnosis_codes

            procedure.requested_date
                -> request.requested_date

            requesting_provider.name
                -> request.requesting_physician

            facility.name
                -> request.facility
        """

        if extraction is None:
            return ProcedureRequest()

        return ProcedureRequest(
            procedure_name=(
                extraction
                .procedure
                .procedure_name
            ),
            cpt_codes=list(
                extraction
                .procedure
                .cpt_codes
            ),
            diagnosis_codes=list(
                extraction
                .procedure
                .diagnosis_codes
            ),
            requested_date=(
                extraction
                .procedure
                .requested_date
            ),
            requesting_physician=(
                extraction
                .requesting_provider
                .name
            ),
            facility=(
                extraction
                .facility
                .name
            ),
        )

    # =========================================================================
    # Pulmonary Nodule
    # =========================================================================

    @staticmethod
    def _build_nodule(
        extraction: CTExtraction | None,
    ) -> PulmonaryNoduleFacts:
        """
        Map dedicated CT findings into canonical pulmonary-nodule facts.

        CT is the canonical imaging source for the current workflow.

        Clinical Notes may repeat nodule information, but repeated values
        should be used by consistency checking rather than silently replacing
        dedicated CT findings.

        No clinical interpretation occurs here.
        """

        if extraction is None:
            return PulmonaryNoduleFacts()

        nodule = extraction.nodule

        return PulmonaryNoduleFacts(
            location=nodule.location,
            finding=extraction.report.impression,
            size_long_axis_mm=(
                nodule.size_long_axis_mm
            ),
            size_short_axis_mm=(
                nodule.size_short_axis_mm
            ),
            morphology=list(
                nodule.morphology
            ),
            lung_rads=nodule.lung_rads,
            interval_growth=nodule.interval_growth,
        )

    # =========================================================================
    # PET
    # =========================================================================

    @staticmethod
    def _build_pet(
        extraction: ClinicalNotesExtraction | None,
    ) -> PETFacts:
        """
        Map explicitly documented PET information from Clinical Notes.

        The current packet does not require a dedicated PET document.

        PET facts must not be inferred from:

            CT morphology
            lesion size
            Lung-RADS
            clinical recommendation

        Only the validated ClinicalNotesPET fields are copied.
        """

        if extraction is None:
            return PETFacts()

        return PETFacts(
            suv_max=(
                extraction
                .pet
                .suv_max
            ),
            fdg_avid=(
                extraction
                .pet
                .fdg_avid
            ),
        )

    # =========================================================================
    # Pulmonary Function
    # =========================================================================

    @staticmethod
    def _build_pulmonary_function(
        extraction: PulmonaryFunctionExtraction | None,
    ) -> PulmonaryFunctionFacts:
        """
        Map PFT extraction into canonical pulmonary-function facts.

        No C4 rule is evaluated here.

        Specifically, this method does not:

        - compare FEV1 with a threshold;
        - compare DLCO with a threshold;
        - calculate predicted values;
        - infer procedure tolerance from measurements.

        procedure_tolerated is copied only when the PFT extraction explicitly
        establishes it.
        """

        if extraction is None:
            return PulmonaryFunctionFacts()

        return PulmonaryFunctionFacts(
            fev1_percent_predicted=(
                extraction
                .measurements
                .fev1_percent_predicted
            ),
            dlco_percent_predicted=(
                extraction
                .measurements
                .dlco_percent_predicted
            ),
            procedure_tolerated=(
                extraction
                .interpretation
                .procedure_tolerated
            ),
        )

    # =========================================================================
    # Coagulation
    # =========================================================================

    @staticmethod
    def _build_coagulation(
        extraction: LaboratoryExtraction | None,
    ) -> CoagulationFacts:
        """
        Map laboratory measurements into canonical coagulation facts.

        Numeric source measurements are preserved.

        NORMAL / ABNORMAL is deliberately not calculated here.

        That classification belongs to deterministic rule/configuration code.

        Therefore status remains UNKNOWN at assembly time.
        """

        if extraction is None:
            return CoagulationFacts(
                status=CoagulationStatus.UNKNOWN,
            )

        return CoagulationFacts(
            pt_seconds=(
                extraction
                .coagulation
                .pt_seconds
            ),
            inr=(
                extraction
                .coagulation
                .inr
            ),
            ptt_seconds=(
                extraction
                .coagulation
                .ptt_seconds
            ),
            status=CoagulationStatus.UNKNOWN,
        )

    # =========================================================================
    # Clinical Recommendation
    # =========================================================================

    @staticmethod
    def _build_recommendation(
        extraction: ClinicalNotesExtraction | None,
    ) -> ClinicalRecommendationFacts:
        """
        Map documented clinical recommendations from Clinical Notes.

        These values describe what the clinician documented.

        They are not the authorization system's own recommendation.

        For example:

            biopsy_recommended = True

        means:

            the supplied clinical documentation explicitly recommends biopsy

        It does NOT mean:

            authorization decision = APPROVE
        """

        if extraction is None:
            return ClinicalRecommendationFacts()

        recommendation = extraction.recommendation

        return ClinicalRecommendationFacts(
            tissue_sampling_recommended=(
                recommendation
                .tissue_sampling_recommended
            ),
            biopsy_recommended=(
                recommendation
                .biopsy_recommended
            ),
            robotic_bronchoscopy_rationale=(
                recommendation
                .robotic_bronchoscopy_rationale
            ),
            lower_pneumothorax_risk_documented=(
                recommendation
                .lower_pneumothorax_risk_documented
            ),
        )

    # =========================================================================
    # Relevant History
    # =========================================================================

    @staticmethod
    def _build_history(
        extraction: ClinicalNotesExtraction | None,
    ) -> RelevantHistoryFacts:
        """
        Map explicitly documented relevant history from Clinical Notes.

        Optional boolean semantics are preserved:

            True
                explicitly established

            False
                explicitly established as absent

            None
                not established by the document

        Missing information must never automatically become False.
        """

        if extraction is None:
            return RelevantHistoryFacts()

        history = extraction.history

        return RelevantHistoryFacts(
            copd_documented=(
                history
                .copd_documented
            ),
            smoking_history_documented=(
                history
                .smoking_history_documented
            ),
            prior_malignancy_documented=(
                history
                .prior_malignancy_documented
            ),
        )


# =============================================================================
# Helpers
# =============================================================================


def _append_if_not_none(
    values: list[T],
    value: T | None,
) -> None:
    """
    Append a value only when it is explicitly available.

    Only None means missing.

    The helper deliberately does not use:

        if value:

    because valid domain values may include:

        False
        0
        0.0
        ""

    and must not be silently converted into missing information.
    """

    if value is not None:
        values.append(
            value
        )


def _single_consistent_value(
    values: list[T],
) -> T | None:
    """
    Return a value only when all available values agree.

    Examples:

        []
            -> None

        ["847291"]
            -> "847291"

        ["847291", "847291"]
            -> "847291"

        ["847291", "999999"]
            -> None

    Conflict reporting does not happen here.

    app.consistency.checker owns that responsibility.

    This helper only prevents canonical assembly from silently selecting one
    contradictory value.

    It deliberately performs exact comparison rather than identity
    normalization.

    For example:

        "Margaret A. Johnson"

    and:

        "MARGARET A JOHNSON"

    are not normalized here.

    Normalization policy belongs to the consistency layer.
    """

    if not values:
        return None

    first = values[0]

    if all(
        value == first
        for value in values
    ):
        return first

    return None