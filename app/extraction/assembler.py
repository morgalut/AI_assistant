"""
Case-level clinical-facts assembler.

This module converts validated document-specific extraction results into the
canonical ClinicalFacts domain model.

Architecture:

    PriorAuthorizationExtraction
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
        ┌───────┴────────┐
        ▼                ▼
   consistency        evidence
                         │
                         ▼
                       C1-C4


Why this layer exists
---------------------

Document extraction models represent what individual source documents say.

ClinicalFacts represents the canonical case-level information consumed by
the deterministic application pipeline.

Those are intentionally different concepts.

The assembler creates a controlled boundary between them instead of allowing
individual extractors to mutate ClinicalFacts directly.


Responsibilities
----------------

This module may:

- copy validated extraction values into ClinicalFacts;
- combine complementary values from different document types;
- preserve missing values as None;
- perform deterministic representation mapping;
- calculate deterministic derived representation fields only when that
  derivation is explicitly part of canonical normalization.

This module must NOT:

- call an LLM;
- parse PDFs;
- evaluate C1-C4;
- decide APPROVE or MANUAL_REVIEW;
- resolve material cross-document conflicts;
- silently choose between contradictory values;
- invent missing clinical information;
- apply authorization thresholds.


Important invariant
-------------------

Conflicting source values must not be silently resolved here.

Example:

    PA request MRN = "123"
    CT report MRN  = "999"

The assembler must not arbitrarily decide which MRN is correct.

Cross-document disagreement belongs to the consistency layer.

For that reason, the assembler uses explicit source precedence only for fields
whose source ownership is defined by the application contract.
"""

from __future__ import annotations

from dataclasses import dataclass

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

from app.extraction.schemas.labs import LaboratoryExtraction
from app.extraction.schemas.pft import PulmonaryFunctionExtraction


# =============================================================================
# Input
# =============================================================================


@dataclass(frozen=True, slots=True)
class ClinicalFactsAssemblyInput:
    """
    Validated extraction results available for case-level assembly.

    Each extraction is optional because the application must be able to
    represent incomplete packets.

    Missing documents remain None.

    The assembler must never fabricate a replacement document or replacement
    facts.
    """

    laboratory: LaboratoryExtraction | None = None

    pulmonary_function: PulmonaryFunctionExtraction | None = None


# =============================================================================
# Assembler
# =============================================================================


class ClinicalFactsAssembler:
    """
    Convert validated document extraction results into ClinicalFacts.

    This class is intentionally deterministic.

    The same extraction input must always produce the same ClinicalFacts.
    """

    def assemble(
        self,
        source: ClinicalFactsAssemblyInput,
    ) -> ClinicalFacts:
        """
        Build canonical ClinicalFacts.

        At the current development stage, laboratory and pulmonary-function
        schemas are wired here.

        The PA request, clinical-notes, and CT schemas should be added to the
        assembly input as their exact contracts are finalized.

        We deliberately do not guess their field names here.
        """

        return ClinicalFacts(
            patient=self._build_patient(
                source
            ),
            request=ProcedureRequest(),
            nodule=PulmonaryNoduleFacts(),
            pet=PETFacts(),
            pulmonary_function=self._build_pulmonary_function(
                source.pulmonary_function
            ),
            coagulation=self._build_coagulation(
                source.laboratory
            ),
            recommendation=ClinicalRecommendationFacts(),
            history=RelevantHistoryFacts(),
        )

    # =========================================================================
    # Patient
    # =========================================================================

    @staticmethod
    def _build_patient(
        source: ClinicalFactsAssemblyInput,
    ) -> PatientIdentity:
        """
        Build patient identity without hiding cross-document conflicts.

        For now, we use a value only when all available non-null values for
        that field agree.

        If two extraction results disagree, the canonical value remains None.

        The consistency layer remains responsible for recording the actual
        conflict.
        """

        names: list[str] = []
        mrns: list[str] = []
        dates_of_birth = []

        if source.laboratory is not None:
            patient = source.laboratory.patient

            if patient.name is not None:
                names.append(patient.name)

            if patient.mrn is not None:
                mrns.append(patient.mrn)

            if patient.date_of_birth is not None:
                dates_of_birth.append(
                    patient.date_of_birth
                )

        if source.pulmonary_function is not None:
            patient = source.pulmonary_function.patient

            if patient.name is not None:
                names.append(patient.name)

            if patient.mrn is not None:
                mrns.append(patient.mrn)

            if patient.date_of_birth is not None:
                dates_of_birth.append(
                    patient.date_of_birth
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
    # Pulmonary Function
    # =========================================================================

    @staticmethod
    def _build_pulmonary_function(
        extraction: PulmonaryFunctionExtraction | None,
    ) -> PulmonaryFunctionFacts:
        """
        Map PFT extraction into canonical pulmonary-function facts.

        No C4 thresholds are evaluated here.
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

        Important:

        NORMAL / ABNORMAL must not be guessed here.

        The laboratory extraction does not establish the deterministic
        classification.

        Until the dedicated deterministic coagulation normalizer evaluates
        the measurements, status remains UNKNOWN.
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


# =============================================================================
# Helpers
# =============================================================================


def _single_consistent_value(
    values: list,
):
    """
    Return a value only when all available values agree.

    Examples:

        []                  -> None
        ["847291"]          -> "847291"
        ["847291", "847291"] -> "847291"
        ["847291", "999999"] -> None

    This helper intentionally does not report the conflict.

    Conflict reporting belongs to the consistency layer.

    Its purpose here is simply to prevent the assembler from silently choosing
    one contradictory source over another.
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