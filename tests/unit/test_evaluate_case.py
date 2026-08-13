"""
Unit tests for app.application.evaluate_case.

This suite tests application orchestration.

Detailed medical rule testing belongs in:

    tests/unit/test_approval_rules.py

This file verifies:

- successful golden-case orchestration;
- criteria propagation;
- decision cause propagation;
- material conflict behavior;
- warning behavior;
- case isolation;
- service wrapper behavior;
- deterministic execution.

No PDF parser or LLM is required.
"""

from datetime import date

import pytest

from app.application.evaluate_case import (
    CaseEvaluator,
    evaluate_case,
)
from app.domain.case import (
    ConflictSeverity,
    ConsistencyConflict,
    ConsistencyResult,
)
from app.domain.criteria import CriterionState
from app.domain.decisions import (
    DecisionCause,
    DecisionStatus,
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
from app.rules.config import (
    RuleConfig,
    load_rule_config,
)


CASE_ID = "PA-2025-847291"


# =============================================================================
# Configuration
# =============================================================================


@pytest.fixture(scope="session")
def rule_config() -> RuleConfig:
    """
    Load the real validated prototype rule configuration.

    Configuration loading itself should have dedicated config unit tests.
    """

    return load_rule_config()


# =============================================================================
# Golden Facts
# =============================================================================


@pytest.fixture
def golden_facts() -> ClinicalFacts:
    """
    Validated normalized facts representing the supplied golden case.
    """

    return ClinicalFacts(
        patient=PatientIdentity(
            name="Margaret A. Johnson",
            date_of_birth=date(
                1952,
                3,
                15,
            ),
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
            requested_date=date(
                2025,
                12,
                10,
            ),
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
                "Robotic bronchoscopy is preferred for the peripheral "
                "lesion because it provides lower pneumothorax risk "
                "in the setting of COPD."
            ),
            lower_pneumothorax_risk_documented=True,
        ),
        history=RelevantHistoryFacts(
            copd_documented=True,
            smoking_history_documented=True,
        ),
    )


# =============================================================================
# Evidence
# =============================================================================


def make_evidence(
    *,
    evidence_id: str,
    field: str,
    value: object,
    document_id: str,
    document_type: DocumentType,
) -> EvidenceFact:
    """
    Construct trusted test evidence without invoking build_evidence().

    evaluate_case tests should remain isolated from the evidence-builder tests.
    """

    if isinstance(value, bool):
        value_type = EvidenceValueType.BOOLEAN

    elif isinstance(value, (int, float)):
        value_type = EvidenceValueType.NUMBER

    elif isinstance(value, list):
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
            page_number=1,
        ),
    )


@pytest.fixture
def golden_evidence() -> EvidenceCollection:
    """
    Decision-critical evidence for the golden case.
    """

    return EvidenceCollection(
        case_id=CASE_ID,
        facts=[
            # C1
            make_evidence(
                evidence_id="ct.lung_rads",
                field="nodule.lung_rads",
                value="4B",
                document_id="ct-001",
                document_type=DocumentType.CT_CHEST,
            ),
            make_evidence(
                evidence_id="clinical.pet_suv",
                field="pet.suv_max",
                value=4.2,
                document_id="clinical-001",
                document_type=DocumentType.CLINICAL_NOTES,
            ),

            # C2
            make_evidence(
                evidence_id="clinical.biopsy_recommended",
                field="recommendation.biopsy_recommended",
                value=True,
                document_id="clinical-001",
                document_type=DocumentType.CLINICAL_NOTES,
            ),

            # C3
            make_evidence(
                evidence_id="prior_auth.procedure",
                field="request.procedure_name",
                value=(
                    "Robotic-Assisted Transbronchial Lung Biopsy"
                ),
                document_id="prior-auth-001",
                document_type=DocumentType.PRIOR_AUTH,
            ),
            make_evidence(
                evidence_id="prior_auth.cpt_codes",
                field="request.cpt_codes",
                value=[
                    "31629",
                    "31632",
                    "77012",
                ],
                document_id="prior-auth-001",
                document_type=DocumentType.PRIOR_AUTH,
            ),
            make_evidence(
                evidence_id="clinical.procedure_rationale",
                field=(
                    "recommendation."
                    "robotic_bronchoscopy_rationale"
                ),
                value=(
                    "Peripheral lesion with lower pneumothorax "
                    "risk in COPD."
                ),
                document_id="clinical-001",
                document_type=DocumentType.CLINICAL_NOTES,
            ),

            # C4 - pulmonary
            make_evidence(
                evidence_id="pft.fev1",
                field=(
                    "pulmonary_function."
                    "fev1_percent_predicted"
                ),
                value=62,
                document_id="pft-001",
                document_type=DocumentType.PFT,
            ),
            make_evidence(
                evidence_id="pft.dlco",
                field=(
                    "pulmonary_function."
                    "dlco_percent_predicted"
                ),
                value=58,
                document_id="pft-001",
                document_type=DocumentType.PFT,
            ),

            # C4 - coagulation
            make_evidence(
                evidence_id="labs.pt",
                field="coagulation.pt_seconds",
                value=12.1,
                document_id="labs-001",
                document_type=DocumentType.LAB_RESULTS,
            ),
            make_evidence(
                evidence_id="labs.inr",
                field="coagulation.inr",
                value=1.0,
                document_id="labs-001",
                document_type=DocumentType.LAB_RESULTS,
            ),
            make_evidence(
                evidence_id="labs.ptt",
                field="coagulation.ptt_seconds",
                value=28.4,
                document_id="labs-001",
                document_type=DocumentType.LAB_RESULTS,
            ),
        ],
    )


@pytest.fixture
def clean_consistency() -> ConsistencyResult:
    return ConsistencyResult()


# =============================================================================
# Golden Case
# =============================================================================


def test_golden_case_is_approved(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    result = evaluate_case(
        case_id=CASE_ID,
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        rule_config=rule_config,
    )

    assert result.case_id == CASE_ID

    assert result.status == DecisionStatus.APPROVE

    assert (
        result.cause
        == DecisionCause.ALL_CRITERIA_PASSED
    )

    assert result.criteria.all_passed is True

    assert result.rule_version == rule_config.rule_version


# =============================================================================
# Criteria
# =============================================================================


def test_all_four_criteria_are_visible(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    result = evaluate_case(
        case_id=CASE_ID,
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        rule_config=rule_config,
    )

    assert result.criteria.c1.state == CriterionState.PASS
    assert result.criteria.c2.state == CriterionState.PASS
    assert result.criteria.c3.state == CriterionState.PASS
    assert result.criteria.c4.state == CriterionState.PASS


# =============================================================================
# Material Conflict
# =============================================================================


def test_material_conflict_routes_to_manual_review(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    consistency = ConsistencyResult(
        conflicts=[
            ConsistencyConflict(
                field="patient.mrn",
                severity=ConflictSeverity.MATERIAL,
                document_ids=[
                    "prior-auth-001",
                    "labs-001",
                ],
                values=[
                    "847291",
                    "123456",
                ],
                message=(
                    "Different patient MRNs were identified "
                    "across the submitted documents."
                ),
            )
        ]
    )

    result = evaluate_case(
        case_id=CASE_ID,
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=consistency,
        rule_config=rule_config,
    )

    assert (
        result.status
        == DecisionStatus.MANUAL_REVIEW
    )

    assert (
        result.cause
        == DecisionCause.MATERIAL_CONFLICT
    )

    # Medical criteria remain independently inspectable.
    assert result.criteria.all_passed is True

    # But identity safety blocks automatic approval.
    assert (
        result.consistency.has_material_conflict
        is True
    )


# =============================================================================
# Warning
# =============================================================================


def test_warning_does_not_block_golden_case(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    consistency = ConsistencyResult(
        conflicts=[
            ConsistencyConflict(
                field="patient.age",
                severity=ConflictSeverity.WARNING,
                document_ids=[
                    "clinical-001",
                    "ct-001",
                ],
                values=[
                    "72",
                    "73",
                ],
                message=(
                    "Minor patient age variation was identified."
                ),
            )
        ]
    )

    result = evaluate_case(
        case_id=CASE_ID,
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=consistency,
        rule_config=rule_config,
    )

    assert result.consistency.has_warnings is True

    assert (
        result.consistency.has_material_conflict
        is False
    )

    assert result.status == DecisionStatus.APPROVE


# =============================================================================
# Case Isolation
# =============================================================================


def test_wrong_case_evidence_is_rejected(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    Protect against cross-case evidence contamination.
    """

    wrong_case_evidence = golden_evidence.model_copy(
        update={
            "case_id": "PA-OTHER-CASE",
        }
    )

    with pytest.raises(
        ValueError,
        match="Evidence case_id does not match",
    ):
        evaluate_case(
            case_id=CASE_ID,
            facts=golden_facts,
            evidence=wrong_case_evidence,
            consistency=clean_consistency,
            rule_config=rule_config,
        )


# =============================================================================
# Service Wrapper
# =============================================================================


def test_case_evaluator_wrapper(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    evaluator = CaseEvaluator(
        rule_config=rule_config,
    )

    result = evaluator.evaluate(
        case_id=CASE_ID,
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
    )

    assert result.status == DecisionStatus.APPROVE

    assert result.rule_version == rule_config.rule_version


# =============================================================================
# Determinism
# =============================================================================


def test_same_input_produces_identical_evaluation(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    first = evaluate_case(
        case_id=CASE_ID,
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        rule_config=rule_config,
    )

    second = evaluate_case(
        case_id=CASE_ID,
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        rule_config=rule_config,
    )

    assert first == second

    assert (
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
    )