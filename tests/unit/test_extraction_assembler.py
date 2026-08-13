"""
Unit tests for ClinicalFactsAssembler.

These tests verify the boundary:

    document-specific extraction
                ↓
         ClinicalFacts

They do not test:

- PDF parsing;
- LLM extraction;
- consistency reporting;
- evidence construction;
- C1-C4;
- final authorization decisions.
"""

from datetime import date

from app.domain.facts import CoagulationStatus
from app.extraction.assembler import (
    ClinicalFactsAssembler,
    ClinicalFactsAssemblyInput,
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


# =============================================================================
# Empty Assembly
# =============================================================================


def test_empty_input_produces_empty_canonical_facts() -> None:
    assembler = ClinicalFactsAssembler()

    facts = assembler.assemble(
        ClinicalFactsAssemblyInput()
    )

    assert facts.patient.name is None
    assert facts.patient.mrn is None

    assert (
        facts.pulmonary_function.fev1_percent_predicted
        is None
    )

    assert (
        facts.pulmonary_function.dlco_percent_predicted
        is None
    )

    assert facts.coagulation.pt_seconds is None
    assert facts.coagulation.inr is None
    assert facts.coagulation.ptt_seconds is None

    assert (
        facts.coagulation.status
        == CoagulationStatus.UNKNOWN
    )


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
    Having apparently normal measurements must not cause this layer to
    perform C4-related classification.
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


# =============================================================================
# Identity Mapping
# =============================================================================


def test_identity_from_single_document_is_preserved() -> None:
    laboratory = LaboratoryExtraction(
        patient=LaboratoryPatient(
            name="Margaret A. Johnson",
            mrn="847291",
            date_of_birth=date(
                1958,
                4,
                12,
            ),
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            laboratory=laboratory,
        )
    )

    assert facts.patient.name == "Margaret A. Johnson"
    assert facts.patient.mrn == "847291"

    assert facts.patient.date_of_birth == date(
        1958,
        4,
        12,
    )


def test_matching_identity_across_documents_is_preserved() -> None:
    laboratory = LaboratoryExtraction(
        patient=LaboratoryPatient(
            name="Margaret A. Johnson",
            mrn="847291",
        ),
    )

    pft = PulmonaryFunctionExtraction(
        patient=PulmonaryFunctionPatient(
            name="Margaret A. Johnson",
            mrn="847291",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            laboratory=laboratory,
            pulmonary_function=pft,
        )
    )

    assert facts.patient.name == "Margaret A. Johnson"
    assert facts.patient.mrn == "847291"


def test_conflicting_mrn_is_not_silently_selected() -> None:
    laboratory = LaboratoryExtraction(
        patient=LaboratoryPatient(
            mrn="847291",
        ),
    )

    pft = PulmonaryFunctionExtraction(
        patient=PulmonaryFunctionPatient(
            mrn="999999",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            laboratory=laboratory,
            pulmonary_function=pft,
        )
    )

    assert facts.patient.mrn is None


def test_conflicting_name_is_not_silently_selected() -> None:
    laboratory = LaboratoryExtraction(
        patient=LaboratoryPatient(
            name="Margaret A. Johnson",
        ),
    )

    pft = PulmonaryFunctionExtraction(
        patient=PulmonaryFunctionPatient(
            name="Different Patient",
        ),
    )

    facts = ClinicalFactsAssembler().assemble(
        ClinicalFactsAssemblyInput(
            laboratory=laboratory,
            pulmonary_function=pft,
        )
    )

    assert facts.patient.name is None


# =============================================================================
# Missing Information
# =============================================================================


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


# =============================================================================
# Determinism
# =============================================================================


def test_same_assembly_input_produces_same_facts() -> None:
    source = ClinicalFactsAssemblyInput(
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

    first = assembler.assemble(source)
    second = assembler.assemble(source)

    assert first == second

    assert (
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
    )