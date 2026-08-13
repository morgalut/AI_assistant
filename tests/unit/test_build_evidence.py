"""
Unit tests for app.application.build_evidence.

These tests verify that:

- normalized facts become evidence;
- provenance is preserved;
- missing facts are not invented;
- facts without provenance are not trusted;
- multiple source documents can support one fact;
- evidence generation is deterministic.
"""

from datetime import date

import pytest

from app.application.build_evidence import (
    FactSource,
    build_evidence,
)
from app.domain.documents import DocumentType
from app.domain.evidence import EvidenceConfidence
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


CASE_ID = "PA-2025-847291"


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def golden_facts() -> ClinicalFacts:
    return ClinicalFacts(
        patient=PatientIdentity(
            name="Margaret A. Johnson",
            date_of_birth=date(1952, 3, 15),
            mrn="847291",
        ),
        request=ProcedureRequest(
            procedure_name=(
                "Robotic-Assisted Transbronchial Lung Biopsy"
            ),
            cpt_codes=[
                "31629",
                "31632",
                "77012",
            ],
            requested_date=date(2025, 12, 10),
        ),
        nodule=PulmonaryNoduleFacts(
            location="Right upper lobe",
            size_long_axis_mm=18,
            size_short_axis_mm=15,
            morphology=[
                "part-solid",
                "spiculated",
            ],
            lung_rads="4B",
        ),
        pet=PETFacts(
            suv_max=4.2,
            fdg_avid=True,
        ),
        pulmonary_function=PulmonaryFunctionFacts(
            fev1_percent_predicted=62,
            dlco_percent_predicted=58,
            procedure_tolerated=True,
        ),
        coagulation=CoagulationFacts(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
        ),
        recommendation=ClinicalRecommendationFacts(
            tissue_sampling_recommended=True,
            biopsy_recommended=True,
            robotic_bronchoscopy_rationale=(
                "Peripheral lesion with lower pneumothorax "
                "risk in COPD."
            ),
            lower_pneumothorax_risk_documented=True,
        ),
        history=RelevantHistoryFacts(
            copd_documented=True,
            smoking_history_documented=True,
        ),
    )


@pytest.fixture
def golden_sources() -> list[FactSource]:
    return [
        # Patient
        FactSource(
            field="patient.name",
            document_id="prior-auth-001",
            document_type=DocumentType.PRIOR_AUTH,
            page_number=1,
        ),
        FactSource(
            field="patient.date_of_birth",
            document_id="prior-auth-001",
            document_type=DocumentType.PRIOR_AUTH,
            page_number=1,
        ),
        FactSource(
            field="patient.mrn",
            document_id="prior-auth-001",
            document_type=DocumentType.PRIOR_AUTH,
            page_number=1,
        ),

        # Request
        FactSource(
            field="request.procedure_name",
            document_id="prior-auth-001",
            document_type=DocumentType.PRIOR_AUTH,
            page_number=1,
        ),
        FactSource(
            field="request.cpt_codes",
            document_id="prior-auth-001",
            document_type=DocumentType.PRIOR_AUTH,
            page_number=1,
        ),

        # CT
        FactSource(
            field="nodule.lung_rads",
            document_id="ct-001",
            document_type=DocumentType.CT_CHEST,
            page_number=2,
            section="IMPRESSION",
            confidence=EvidenceConfidence.HIGH,
        ),
        FactSource(
            field="nodule.morphology",
            document_id="ct-001",
            document_type=DocumentType.CT_CHEST,
            page_number=1,
            section="FINDINGS",
        ),
        FactSource(
            field="nodule.size_long_axis_mm",
            document_id="ct-001",
            document_type=DocumentType.CT_CHEST,
            page_number=1,
        ),
        FactSource(
            field="nodule.size_short_axis_mm",
            document_id="ct-001",
            document_type=DocumentType.CT_CHEST,
            page_number=1,
        ),

        # PET / Clinical Notes
        FactSource(
            field="pet.suv_max",
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
            page_number=1,
        ),
        FactSource(
            field="pet.fdg_avid",
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
            page_number=1,
        ),
        FactSource(
            field="recommendation.tissue_sampling_recommended",
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
            page_number=3,
        ),
        FactSource(
            field="recommendation.biopsy_recommended",
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
            page_number=3,
        ),
        FactSource(
            field="recommendation.robotic_bronchoscopy_rationale",
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
            page_number=3,
        ),
        FactSource(
            field="recommendation.lower_pneumothorax_risk_documented",
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
            page_number=3,
        ),
        FactSource(
            field="history.copd_documented",
            document_id="clinical-001",
            document_type=DocumentType.CLINICAL_NOTES,
            page_number=3,
        ),

        # PFT
        FactSource(
            field="pulmonary_function.fev1_percent_predicted",
            document_id="pft-001",
            document_type=DocumentType.PFT,
            page_number=1,
        ),
        FactSource(
            field="pulmonary_function.dlco_percent_predicted",
            document_id="pft-001",
            document_type=DocumentType.PFT,
            page_number=1,
        ),
        FactSource(
            field="pulmonary_function.procedure_tolerated",
            document_id="pft-001",
            document_type=DocumentType.PFT,
            page_number=2,
        ),

        # Labs
        FactSource(
            field="coagulation.pt_seconds",
            document_id="labs-001",
            document_type=DocumentType.LAB_RESULTS,
            page_number=2,
        ),
        FactSource(
            field="coagulation.inr",
            document_id="labs-001",
            document_type=DocumentType.LAB_RESULTS,
            page_number=2,
        ),
        FactSource(
            field="coagulation.ptt_seconds",
            document_id="labs-001",
            document_type=DocumentType.LAB_RESULTS,
            page_number=2,
        ),
    ]


# =============================================================================
# Golden Case
# =============================================================================


def test_build_golden_evidence(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    evidence = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=golden_sources,
    )

    assert evidence.case_id == CASE_ID

    assert evidence.contains(
        "ct.lung_rads"
    )

    assert evidence.contains(
        "clinical.pet_suv"
    )

    assert evidence.contains(
        "pft.fev1"
    )

    assert evidence.contains(
        "labs.inr"
    )


def test_lung_rads_preserves_provenance(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    evidence = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=golden_sources,
    )

    fact = evidence.get_by_id(
        "ct.lung_rads"
    )

    assert fact is not None
    assert fact.value == "4B"

    assert (
        fact.source.document_type
        == DocumentType.CT_CHEST
    )

    assert fact.source.document_id == "ct-001"
    assert fact.source.page_number == 2
    assert fact.source.section == "IMPRESSION"

    assert (
        fact.confidence
        == EvidenceConfidence.HIGH
    )


# =============================================================================
# Missing Facts
# =============================================================================


def test_missing_fact_does_not_create_evidence(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    golden_facts.pet.suv_max = None

    evidence = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=golden_sources,
    )

    assert evidence.contains(
        "clinical.pet_suv"
    ) is False


# =============================================================================
# Missing Provenance
# =============================================================================


def test_fact_without_source_does_not_create_trusted_evidence(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    sources = [
        source
        for source in golden_sources
        if source.field
        != "pulmonary_function.fev1_percent_predicted"
    ]

    evidence = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=sources,
    )

    # Fact exists in ClinicalFacts.
    assert (
        golden_facts
        .pulmonary_function
        .fev1_percent_predicted
        == 62
    )

    # But it does not become trusted EvidenceFact
    # without provenance.
    assert evidence.contains(
        "pft.fev1"
    ) is False


# =============================================================================
# False Boolean Values
# =============================================================================


def test_false_boolean_is_real_evidence(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    """
    False must not be treated as missing.

    This distinction is essential:

        None  -> unknown
        False -> explicit negative evidence
    """

    golden_facts.recommendation.biopsy_recommended = False

    evidence = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=golden_sources,
    )

    fact = evidence.get_by_id(
        "clinical.biopsy_recommended"
    )

    assert fact is not None
    assert fact.value is False


# =============================================================================
# Multiple Sources
# =============================================================================


def test_same_fact_can_have_multiple_sources(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    sources = list(
        golden_sources
    )

    sources.append(
        FactSource(
            field="pet.suv_max",
            document_id="prior-auth-001",
            document_type=DocumentType.PRIOR_AUTH,
            page_number=2,
        )
    )

    evidence = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=sources,
    )

    facts = evidence.get_by_field(
        "pet.suv_max"
    )

    assert len(facts) == 2

    ids = {
        fact.evidence_id
        for fact in facts
    }

    assert ids == {
        "clinical.pet_suv.1",
        "clinical.pet_suv.2",
    }

    document_ids = {
        fact.source.document_id
        for fact in facts
    }

    assert document_ids == {
        "clinical-001",
        "prior-auth-001",
    }


# =============================================================================
# Value Types
# =============================================================================


def test_evidence_value_types_are_detected(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    evidence = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=golden_sources,
    )

    lung_rads = evidence.get_by_id(
        "ct.lung_rads"
    )

    fev1 = evidence.get_by_id(
        "pft.fev1"
    )

    biopsy = evidence.get_by_id(
        "clinical.biopsy_recommended"
    )

    morphology = evidence.get_by_id(
        "ct.morphology"
    )

    assert lung_rads is not None
    assert fev1 is not None
    assert biopsy is not None
    assert morphology is not None

    assert lung_rads.value_type.value == "STRING"
    assert fev1.value_type.value == "NUMBER"
    assert biopsy.value_type.value == "BOOLEAN"
    assert morphology.value_type.value == "LIST"


# =============================================================================
# Evidence Completeness
# =============================================================================


def test_decision_critical_golden_fields_have_evidence(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    evidence = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=golden_sources,
    )

    required = {
        "ct.lung_rads",
        "clinical.biopsy_recommended",
        "prior_auth.procedure",
        "clinical.procedure_rationale",
        "pft.fev1",
        "pft.dlco",
        "labs.pt",
        "labs.inr",
        "labs.ptt",
    }

    present = {
        fact.evidence_id
        for fact in evidence.facts
    }

    assert required.issubset(
        present
    )


# =============================================================================
# Determinism
# =============================================================================


def test_evidence_building_is_deterministic(
    golden_facts: ClinicalFacts,
    golden_sources: list[FactSource],
) -> None:
    first = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=golden_sources,
    )

    second = build_evidence(
        case_id=CASE_ID,
        facts=golden_facts,
        sources=golden_sources,
    )

    assert first == second

    assert (
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
    )