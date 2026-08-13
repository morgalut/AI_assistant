"""
Unit tests for the deterministic Prior Authorization approval engine.

These tests validate the core business rules independently from:

- PDF parsing;
- LLM extraction;
- FastAPI;
- persistence;
- external services;
- observability infrastructure.

Testing strategy
----------------

Start with one known-good golden case:

    C1 = PASS
    C2 = PASS
    C3 = PASS
    C4 = PASS
    no material conflict

        -> APPROVE

Negative tests then mutate exactly one relevant input.

This makes failures easy to diagnose and protects the deterministic
decision boundary from future extraction/LLM changes.

Design scenarios covered here:

    T01 - Golden case
    T03 - Missing PFT evidence
    T04 - Abnormal coagulation
    T05 - Non-suspicious lesion
    T06 - Procedure mismatch
    T07 - Patient identity conflict
    T08 - Minor consistency warning

T02 (missing CT document) belongs partly to document/evidence integration
testing because the rule engine receives normalized facts rather than raw
documents. We nevertheless test the equivalent rule-level condition:
missing C1 evidence -> UNKNOWN -> MANUAL_REVIEW.
"""

from copy import deepcopy

import pytest

from app.domain.case import (
    ConflictSeverity,
    ConsistencyConflict,
    ConsistencyResult,
)
from app.domain.criteria import (
    CriterionCode,
    CriterionState,
)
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
    PatientIdentity,
    PETFacts,
    ProcedureRequest,
    PulmonaryFunctionFacts,
    PulmonaryNoduleFacts,
    RelevantHistoryFacts,
)
from app.rules.approval import (
    determine_decision,
    evaluate_approval,
    evaluate_c1_suspicious_nodule,
    evaluate_c2_tissue_sampling,
    evaluate_c3_procedure_alignment,
    evaluate_c4_preprocedure_suitability,
    evaluate_criteria,
)
from app.rules.config import RuleConfig, load_rule_config


CASE_ID = "PA-2025-847291"


# =============================================================================
# Shared Fixtures
# =============================================================================


@pytest.fixture(scope="session")
def rule_config() -> RuleConfig:
    """
    Load the same rule configuration used by the application.

    The rule configuration is immutable, so session scope is safe.
    """

    return load_rule_config()


@pytest.fixture
def golden_facts() -> ClinicalFacts:
    """
    Return normalized facts representing the supplied golden case.

    No PDF or LLM is involved.

    This fixture represents the expected result AFTER extraction and
    normalization have succeeded.
    """

    return ClinicalFacts(
        patient=PatientIdentity(
            name="Margaret A. Johnson",
            date_of_birth="1952-03-15",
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
            requested_date="2025-12-10",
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
                "lesion because it provides airway access and lower "
                "pneumothorax risk in the setting of COPD."
            ),
            lower_pneumothorax_risk_documented=True,
        ),
        history=RelevantHistoryFacts(
            copd_documented=True,
            smoking_history_documented=True,
        ),
    )


def make_evidence(
    *,
    evidence_id: str,
    field: str,
    value: object,
    document_id: str,
    document_type: DocumentType,
    page: int = 1,
) -> EvidenceFact:
    """
    Small test helper for creating evidence with provenance.
    """

    return EvidenceFact(
        evidence_id=evidence_id,
        field=field,
        value=value,
        value_type=EvidenceValueType.UNKNOWN,
        source=SourceReference(
            document_id=document_id,
            document_type=document_type,
            page_number=page,
        ),
    )


@pytest.fixture
def golden_evidence() -> EvidenceCollection:
    """
    Evidence supporting the golden case.

    The important property is that every rule-critical value can be traced
    to a document/page.
    """

    return EvidenceCollection(
        case_id=CASE_ID,
        facts=[
            # -------------------------------------------------------------
            # C1
            # -------------------------------------------------------------
            make_evidence(
                evidence_id="ct.lung_rads",
                field="nodule.lung_rads",
                value="4B",
                document_id="ct-001",
                document_type=DocumentType.CT_CHEST,
                page=2,
            ),
            make_evidence(
                evidence_id="ct.morphology",
                field="nodule.morphology",
                value=[
                    "part-solid",
                    "spiculated",
                ],
                document_id="ct-001",
                document_type=DocumentType.CT_CHEST,
                page=1,
            ),
            make_evidence(
                evidence_id="clinical.pet_suv",
                field="pet.suv_max",
                value=4.2,
                document_id="clinical-001",
                document_type=DocumentType.CLINICAL_NOTES,
                page=2,
            ),

            # -------------------------------------------------------------
            # C2
            # -------------------------------------------------------------
            make_evidence(
                evidence_id="clinical.biopsy_recommended",
                field="recommendation.biopsy_recommended",
                value=True,
                document_id="clinical-001",
                document_type=DocumentType.CLINICAL_NOTES,
                page=3,
            ),

            # -------------------------------------------------------------
            # C3
            # -------------------------------------------------------------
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
                page=3,
            ),

            # -------------------------------------------------------------
            # C4 - PFT
            # -------------------------------------------------------------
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

            # -------------------------------------------------------------
            # C4 - Coagulation
            # -------------------------------------------------------------
            make_evidence(
                evidence_id="labs.pt",
                field="coagulation.pt_seconds",
                value=12.1,
                document_id="labs-001",
                document_type=DocumentType.LAB_RESULTS,
                page=2,
            ),
            make_evidence(
                evidence_id="labs.inr",
                field="coagulation.inr",
                value=1.0,
                document_id="labs-001",
                document_type=DocumentType.LAB_RESULTS,
                page=2,
            ),
            make_evidence(
                evidence_id="labs.ptt",
                field="coagulation.ptt_seconds",
                value=28.4,
                document_id="labs-001",
                document_type=DocumentType.LAB_RESULTS,
                page=2,
            ),
        ],
    )


@pytest.fixture
def clean_consistency() -> ConsistencyResult:
    """Golden case has no cross-document conflicts."""

    return ConsistencyResult()


# =============================================================================
# T01 - Golden Case
# =============================================================================


def test_t01_golden_case_is_approved(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    T01:

        Golden packet
            -> C1 PASS
            -> C2 PASS
            -> C3 PASS
            -> C4 PASS
            -> no material conflict
            -> APPROVE
    """

    decision = evaluate_approval(
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert decision.status == DecisionStatus.APPROVE

    assert (
        decision.cause
        == DecisionCause.ALL_CRITERIA_PASSED
    )

    assert decision.criteria.c1.state == CriterionState.PASS
    assert decision.criteria.c2.state == CriterionState.PASS
    assert decision.criteria.c3.state == CriterionState.PASS
    assert decision.criteria.c4.state == CriterionState.PASS

    assert decision.criteria.all_passed is True
    assert decision.criteria.has_failure is False
    assert decision.criteria.has_unknown is False

    assert decision.rule_version == rule_config.rule_version


# =============================================================================
# T02 - Missing CT / Missing C1 Evidence
# =============================================================================


def test_t02_missing_c1_evidence_routes_to_manual_review(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    Rule-level equivalent of T02.

    The rule engine does not receive PDFs directly.

    Therefore we simulate the normalized state produced when CT/PET
    evidence cannot establish C1.
    """

    facts = deepcopy(golden_facts)

    facts.nodule.lung_rads = None
    facts.nodule.morphology = []
    facts.pet.suv_max = None
    facts.pet.fdg_avid = None

    decision = evaluate_approval(
        facts=facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert decision.criteria.c1.state == CriterionState.UNKNOWN

    assert (
        decision.status
        == DecisionStatus.MANUAL_REVIEW
    )

    assert (
        decision.cause
        == DecisionCause.INSUFFICIENT_EVIDENCE
    )


# =============================================================================
# T03 - Missing PFT
# =============================================================================


def test_t03_missing_pft_routes_to_manual_review(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    Missing required pulmonary evidence must be UNKNOWN.

    It must NOT silently become FAIL or PASS.
    """

    facts = deepcopy(golden_facts)

    facts.pulmonary_function.fev1_percent_predicted = None
    facts.pulmonary_function.dlco_percent_predicted = None

    decision = evaluate_approval(
        facts=facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert decision.criteria.c4.state == CriterionState.UNKNOWN

    assert (
        decision.status
        == DecisionStatus.MANUAL_REVIEW
    )

    assert (
        decision.cause
        == DecisionCause.INSUFFICIENT_EVIDENCE
    )


# =============================================================================
# T04 - Abnormal Coagulation
# =============================================================================


@pytest.mark.parametrize(
    ("field_name", "abnormal_value"),
    [
        ("pt_seconds", 20.0),
        ("inr", 2.8),
        ("ptt_seconds", 58.0),
    ],
)
def test_t04_abnormal_coagulation_fails_c4(
    field_name: str,
    abnormal_value: float,
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    Any explicit configured coagulation blocker should fail C4.
    """

    facts = deepcopy(golden_facts)

    setattr(
        facts.coagulation,
        field_name,
        abnormal_value,
    )

    decision = evaluate_approval(
        facts=facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert decision.criteria.c4.state == CriterionState.FAIL

    assert (
        decision.status
        == DecisionStatus.MANUAL_REVIEW
    )

    assert (
        decision.cause
        == DecisionCause.CRITERION_FAILED
    )


def test_t04_design_example_inr_and_ptt_are_blockers(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    Exact synthetic mutation from the design:

        INR = 2.8
        PTT = 58 seconds
            -> C4 FAIL
    """

    facts = deepcopy(golden_facts)

    facts.coagulation.inr = 2.8
    facts.coagulation.ptt_seconds = 58.0

    decision = evaluate_approval(
        facts=facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert decision.criteria.c4.state == CriterionState.FAIL
    assert decision.status == DecisionStatus.MANUAL_REVIEW
    assert decision.cause == DecisionCause.CRITERION_FAILED


# =============================================================================
# T05 - Non-Suspicious Nodule
# =============================================================================


def test_t05_lung_rads_2_fails_c1(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    Explicit Lung-RADS 2 must fail C1.

    The explicit structured radiology classification takes precedence over
    fallback morphology/PET signals in the current prototype.
    """

    facts = deepcopy(golden_facts)

    facts.nodule.lung_rads = "2"

    decision = evaluate_approval(
        facts=facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert decision.criteria.c1.state == CriterionState.FAIL

    assert (
        decision.status
        == DecisionStatus.MANUAL_REVIEW
    )

    assert (
        decision.cause
        == DecisionCause.CRITERION_FAILED
    )


# =============================================================================
# T06 - Procedure Mismatch
# =============================================================================


def test_t06_unsupported_procedure_fails_c3(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    Exact design concept:

        requested procedure = unrelated procedure
            -> C3 FAIL
            -> MANUAL_REVIEW
    """

    facts = deepcopy(golden_facts)

    facts.request.procedure_name = "Cardiac Catheterization"

    decision = evaluate_approval(
        facts=facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert decision.criteria.c3.state == CriterionState.FAIL

    assert (
        decision.status
        == DecisionStatus.MANUAL_REVIEW
    )

    assert (
        decision.cause
        == DecisionCause.CRITERION_FAILED
    )


def test_t06_unsupported_cpt_codes_fail_c3(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    The procedure name may be correct while submitted CPT codes contradict
    the configured procedure rule set.
    """

    facts = deepcopy(golden_facts)

    facts.request.cpt_codes = [
        "99999",
    ]

    decision = evaluate_approval(
        facts=facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert decision.criteria.c3.state == CriterionState.FAIL
    assert decision.status == DecisionStatus.MANUAL_REVIEW
    assert decision.cause == DecisionCause.CRITERION_FAILED


# =============================================================================
# T07 - Material Patient Identity Conflict
# =============================================================================


def test_t07_material_mrn_conflict_blocks_approval(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    All clinical criteria may PASS, but a material identity conflict must
    still prevent automatic approval.
    """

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
                    "Patient MRN differs between Prior Authorization "
                    "and laboratory documents."
                ),
            ),
        ],
    )

    decision = evaluate_approval(
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=consistency,
        config=rule_config,
    )

    # Clinical evidence itself remains good.
    assert decision.criteria.all_passed is True

    # Identity safety boundary overrides automatic approval.
    assert decision.status == DecisionStatus.MANUAL_REVIEW

    assert (
        decision.cause
        == DecisionCause.MATERIAL_CONFLICT
    )


# =============================================================================
# T08 - Minor Consistency Warning
# =============================================================================


def test_t08_non_material_warning_does_not_block_approval(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Minor age variance should be visible as a warning but should not
    independently block approval when identity remains consistent.
    """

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
                    "Minor age difference detected while DOB and MRN "
                    "remain consistent."
                ),
            ),
        ],
    )

    decision = evaluate_approval(
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=consistency,
        config=rule_config,
    )

    assert consistency.has_warnings is True
    assert consistency.has_material_conflict is False

    assert decision.criteria.all_passed is True

    assert decision.status == DecisionStatus.APPROVE

    assert (
        decision.cause
        == DecisionCause.ALL_CRITERIA_PASSED
    )


# =============================================================================
# C1 Boundary Tests
# =============================================================================


def test_c1_pet_can_support_suspicion_when_lung_rads_missing(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    If Lung-RADS is unavailable, PET can act as a configured fallback signal.
    """

    facts = deepcopy(golden_facts)

    facts.nodule.lung_rads = None
    facts.nodule.morphology = []

    facts.pet.suv_max = 4.2
    facts.pet.fdg_avid = True

    result = evaluate_c1_suspicious_nodule(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.criterion == CriterionCode.C1
    assert result.state == CriterionState.PASS


def test_c1_suv_exactly_at_threshold_does_not_pass(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Architecture formula is:

        SUVmax > 2.5

    Therefore exactly 2.5 must not satisfy the threshold.
    """

    facts = deepcopy(golden_facts)

    facts.nodule.lung_rads = None
    facts.nodule.morphology = []

    facts.pet.suv_max = 2.5
    facts.pet.fdg_avid = False

    result = evaluate_c1_suspicious_nodule(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == CriterionState.FAIL


# =============================================================================
# C2 Boundary Tests
# =============================================================================


def test_c2_missing_recommendation_is_unknown(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Missing recommendation is different from explicit negative evidence.
    """

    facts = deepcopy(golden_facts)

    facts.recommendation.tissue_sampling_recommended = None
    facts.recommendation.biopsy_recommended = None

    result = evaluate_c2_tissue_sampling(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.criterion == CriterionCode.C2
    assert result.state == CriterionState.UNKNOWN


def test_c2_explicit_negative_recommendation_fails(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Explicit negative evidence should be FAIL rather than UNKNOWN.
    """

    facts = deepcopy(golden_facts)

    facts.recommendation.tissue_sampling_recommended = False
    facts.recommendation.biopsy_recommended = False

    result = evaluate_c2_tissue_sampling(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == CriterionState.FAIL


# =============================================================================
# C3 Boundary Tests
# =============================================================================


def test_c3_missing_procedure_is_unknown(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Missing requested procedure cannot be interpreted as an explicit mismatch.
    """

    facts = deepcopy(golden_facts)

    facts.request.procedure_name = None

    result = evaluate_c3_procedure_alignment(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.criterion == CriterionCode.C3
    assert result.state == CriterionState.UNKNOWN


def test_c3_missing_required_rationale_is_unknown(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Correct procedure without sufficient rationale cannot automatically PASS
    when the configuration requires rationale.
    """

    facts = deepcopy(golden_facts)

    facts.recommendation.robotic_bronchoscopy_rationale = None

    facts.recommendation.lower_pneumothorax_risk_documented = None

    result = evaluate_c3_procedure_alignment(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == CriterionState.UNKNOWN


# =============================================================================
# C4 Boundary Tests
# =============================================================================


def test_c4_fev1_above_60_passes(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Current assignment formula:

        FEV1 > 60%

    60.1 therefore satisfies the FEV1 component.
    """

    facts = deepcopy(golden_facts)

    facts.pulmonary_function.fev1_percent_predicted = 60.1

    result = evaluate_c4_preprocedure_suitability(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == CriterionState.PASS


def test_c4_fev1_exactly_60_fails(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Protect the exact boundary from accidental >= implementation.

        required: FEV1 > 60

    Therefore:

        60.0 -> FAIL
    """

    facts = deepcopy(golden_facts)

    facts.pulmonary_function.fev1_percent_predicted = 60.0

    result = evaluate_c4_preprocedure_suitability(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == CriterionState.FAIL


@pytest.mark.parametrize(
    ("inr", "expected"),
    [
        (0.89, CriterionState.FAIL),
        (0.90, CriterionState.PASS),
        (1.00, CriterionState.PASS),
        (1.10, CriterionState.PASS),
        (1.11, CriterionState.FAIL),
    ],
)
def test_c4_inr_boundaries(
    inr: float,
    expected: CriterionState,
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    INR configured range is inclusive:

        0.9 <= INR <= 1.1
    """

    facts = deepcopy(golden_facts)

    facts.coagulation.inr = inr

    result = evaluate_c4_preprocedure_suitability(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == expected


@pytest.mark.parametrize(
    ("pt", "expected"),
    [
        (10.9, CriterionState.FAIL),
        (11.0, CriterionState.PASS),
        (12.1, CriterionState.PASS),
        (13.5, CriterionState.PASS),
        (13.6, CriterionState.FAIL),
    ],
)
def test_c4_pt_boundaries(
    pt: float,
    expected: CriterionState,
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    PT configured range:

        11.0 <= PT <= 13.5
    """

    facts = deepcopy(golden_facts)
    facts.coagulation.pt_seconds = pt

    result = evaluate_c4_preprocedure_suitability(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == expected


@pytest.mark.parametrize(
    ("ptt", "expected"),
    [
        (24.9, CriterionState.FAIL),
        (25.0, CriterionState.PASS),
        (28.4, CriterionState.PASS),
        (35.0, CriterionState.PASS),
        (35.1, CriterionState.FAIL),
    ],
)
def test_c4_ptt_boundaries(
    ptt: float,
    expected: CriterionState,
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    PTT configured range:

        25.0 <= PTT <= 35.0
    """

    facts = deepcopy(golden_facts)
    facts.coagulation.ptt_seconds = ptt

    result = evaluate_c4_preprocedure_suitability(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == expected


def test_c4_blocker_has_priority_over_missing_evidence(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Important precedence rule:

        known blocker + missing evidence
            -> FAIL

    not:

        -> UNKNOWN

    because an explicit blocker is already known.
    """

    facts = deepcopy(golden_facts)

    facts.coagulation.inr = 2.8
    facts.pulmonary_function.dlco_percent_predicted = None

    result = evaluate_c4_preprocedure_suitability(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert result.state == CriterionState.FAIL


# =============================================================================
# Criteria Composition
# =============================================================================


def test_evaluate_criteria_always_returns_c1_through_c4(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    Protect the contract that all four criteria are always returned.
    """

    criteria = evaluate_criteria(
        facts=golden_facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert criteria.c1.criterion == CriterionCode.C1
    assert criteria.c2.criterion == CriterionCode.C2
    assert criteria.c3.criterion == CriterionCode.C3
    assert criteria.c4.criterion == CriterionCode.C4

    assert len(criteria.all()) == 4


# =============================================================================
# Decision Precedence
# =============================================================================


def test_material_conflict_has_decision_precedence(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    rule_config: RuleConfig,
) -> None:
    """
    When both a clinical rule fails and a material identity conflict exists,
    the decision cause should expose the higher-priority safety conflict.
    """

    facts = deepcopy(golden_facts)

    facts.coagulation.inr = 2.8

    criteria = evaluate_criteria(
        facts=facts,
        evidence=golden_evidence,
        config=rule_config,
    )

    assert criteria.c4.state == CriterionState.FAIL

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
                message="MRN mismatch.",
            ),
        ],
    )

    decision = determine_decision(
        criteria=criteria,
        consistency=consistency,
        config=rule_config,
    )

    assert decision.status == DecisionStatus.MANUAL_REVIEW

    assert (
        decision.cause
        == DecisionCause.MATERIAL_CONFLICT
    )


# =============================================================================
# Determinism
# =============================================================================


def test_same_input_produces_same_decision(
    golden_facts: ClinicalFacts,
    golden_evidence: EvidenceCollection,
    clean_consistency: ConsistencyResult,
    rule_config: RuleConfig,
) -> None:
    """
    Core deterministic guarantee.

    Re-running the same validated input under the same rule version must
    produce exactly the same DecisionResult.
    """

    first = evaluate_approval(
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    second = evaluate_approval(
        facts=golden_facts,
        evidence=golden_evidence,
        consistency=clean_consistency,
        config=rule_config,
    )

    assert first == second

    assert (
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
    )