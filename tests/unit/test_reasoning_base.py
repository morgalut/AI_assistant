"""
Tests for app.reasoning.base.

These tests verify the reason-generation boundary independently from:

- LLM providers;
- templates;
- PDFs;
- rule evaluation;
- FastAPI.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from app.domain.criteria import (
    CriterionCode,
    CriterionState,
)
from app.domain.decisions import (
    DecisionCause,
    DecisionStatus,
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
from app.reasoning.base import (
    ReasonContext,
    ReasonCriterion,
    ReasonGenerator,
    ReasonResult,
)


CASE_ID = "PA-2025-847291"


@pytest.fixture
def facts() -> ClinicalFacts:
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
                "Peripheral lesion with documented rationale "
                "for robotic bronchoscopy."
            ),
            lower_pneumothorax_risk_documented=True,
        ),
        history=RelevantHistoryFacts(
            copd_documented=True,
            smoking_history_documented=True,
        ),
    )


def test_reason_criterion() -> None:
    criterion = ReasonCriterion(
        criterion=CriterionCode.C1,
        state=CriterionState.PASS,
        reason="Suspicious pulmonary lesion documented.",
    )

    assert criterion.criterion == CriterionCode.C1
    assert criterion.state == CriterionState.PASS


def test_reason_context_contains_fixed_decision(
    facts: ClinicalFacts,
) -> None:
    context = ReasonContext(
        case_id=CASE_ID,
        status=DecisionStatus.APPROVE,
        cause=DecisionCause.ALL_CRITERIA_PASSED,
        facts=facts,
        criteria=(
            ReasonCriterion(
                criterion=CriterionCode.C1,
                state=CriterionState.PASS,
                reason="Suspicious lesion documented.",
            ),
        ),
    )

    assert context.case_id == CASE_ID
    assert context.status == DecisionStatus.APPROVE
    assert context.facts.patient.mrn == "847291"


def test_reason_result() -> None:
    result = ReasonResult(
        case_id=CASE_ID,
        status=DecisionStatus.APPROVE,
        reason=(
            "The documented clinical findings support "
            "the requested procedure."
        ),
        generator="template",
    )

    assert result.status == DecisionStatus.APPROVE
    assert result.generator == "template"


def test_empty_reason_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ReasonResult(
            case_id=CASE_ID,
            status=DecisionStatus.APPROVE,
            reason="",
            generator="template",
        )


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ReasonResult(
            case_id=CASE_ID,
            status=DecisionStatus.APPROVE,
            reason="Valid explanation.",
            generator="template",
            invented_medical_field="something",
        )


def test_reason_result_is_immutable() -> None:
    result = ReasonResult(
        case_id=CASE_ID,
        status=DecisionStatus.APPROVE,
        reason="Valid explanation.",
        generator="template",
    )

    with pytest.raises(ValidationError):
        result.status = DecisionStatus.MANUAL_REVIEW


class FakeReasonGenerator:
    async def generate(
        self,
        context: ReasonContext,
    ) -> ReasonResult:
        return ReasonResult(
            case_id=context.case_id,
            status=context.status,
            reason="Generated from validated information.",
            generator="fake",
        )


def test_fake_generator_satisfies_protocol() -> None:
    generator = FakeReasonGenerator()

    assert isinstance(
        generator,
        ReasonGenerator,
    )