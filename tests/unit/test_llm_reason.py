"""
Unit tests for app.reasoning.llm_reason.

These tests verify the boundary between the deterministic medical decision
pipeline and LLM-based explanation generation.

The tests deliberately do NOT call a real LLM provider.

Architecture under test:

    deterministic decision
            │
            ▼
       ReasonContext
            │
            ▼
    LLMReasonGenerator
            │
            ▼
       FakeLLMClient
            │
            ▼
       ReasonResult

The important guarantees are:

1. The LLM receives the already-fixed decision.
2. The LLM receives validated facts only.
3. The LLM receives already-computed criterion results.
4. The LLM does not calculate C1-C4.
5. The authoritative status comes from ReasonContext.
6. The generated structured output contains only the reason.
7. Invalid structured output is rejected.
8. Provider failures are normalized at the reasoning boundary.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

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
    CoagulationStatus,
    PatientIdentity,
    PETFacts,
    ProcedureRequest,
    PulmonaryFunctionFacts,
    PulmonaryNoduleFacts,
    RelevantHistoryFacts,
)
from app.ports.llm import (
    LLMClient,
    LLMMessage,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
)
from app.reasoning.base import (
    ReasonContext,
    ReasonCriterion,
    ReasonGenerator,
)
from app.reasoning.llm_reason import (
    DEFAULT_TEMPERATURE,
    GENERATOR_NAME,
    LLMReasonGenerator,
    LLMReasonOutput,
    SYSTEM_PROMPT,
)


# =============================================================================
# Fake LLM Client
# =============================================================================


class FakeLLMClient:
    """
    Minimal in-memory implementation of LLMClient.

    It records requests so tests can inspect exactly what information crosses
    the LLM boundary.

    No network access occurs.
    """

    def __init__(
        self,
        response: LLMResponse,
    ) -> None:
        self.response = response
        self.requests: list[LLMRequest] = []

    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        self.requests.append(request)

        return self.response


class FailingLLMClient:
    """
    Fake provider used to verify provider-error handling.
    """

    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        raise LLMProviderError(
            "Simulated provider failure."
        )


# =============================================================================
# Fixtures / Factories
# =============================================================================

def make_facts() -> ClinicalFacts:
    """
    Construct the validated canonical facts for the golden case.

    Important:
        ClinicalFacts is an aggregate composed of nested domain models.

    The fixture therefore mirrors the real domain structure rather than
    pretending ClinicalFacts is a flat object.

    These values represent facts that have already passed through the
    extraction and normalization layers.
    """

    return ClinicalFacts(
        patient=PatientIdentity(
            name="Margaret A. Johnson",
            date_of_birth=None,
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
            diagnosis_codes=[],
            requested_date=None,
            requesting_physician=None,
            facility=None,
        ),
        nodule=PulmonaryNoduleFacts(
            location="RUL",
            size_long_axis_mm=18.0,
            size_short_axis_mm=15.0,
            morphology=[
                "part-solid",
                "spiculated",
            ],
            lung_rads="4B",
            interval_growth=None,
        ),
        pet=PETFacts(
            suv_max=4.2,
            fdg_avid=True,
        ),
        pulmonary_function=PulmonaryFunctionFacts(
            fev1_percent_predicted=62.0,
            dlco_percent_predicted=58.0,
            procedure_tolerated=None,
        ),
        coagulation=CoagulationFacts(
            pt_seconds=12.1,
            inr=1.0,
            ptt_seconds=28.4,
            status=CoagulationStatus.NORMAL,
        ),
        recommendation=ClinicalRecommendationFacts(
            tissue_sampling_recommended=True,
            biopsy_recommended=True,
            robotic_bronchoscopy_rationale=(
                "Robotic bronchoscopy recommended for tissue sampling."
            ),
            lower_pneumothorax_risk_documented=True,
        ),
        history=RelevantHistoryFacts(
            copd_documented=True,
            smoking_history_documented=None,
            prior_malignancy_documented=None,
        ),
    )


def make_passing_criteria() -> tuple[ReasonCriterion, ...]:
    """
    Build authoritative PASS results for C1-C4.

    These values represent outputs of the deterministic criterion evaluators.

    The reason generator must not recalculate them.
    """

    return (
        ReasonCriterion(
            criterion=CriterionCode.C1,
            state=CriterionState.PASS,
            reason=(
                "Validated imaging evidence supports a suspicious "
                "pulmonary nodule."
            ),
        ),
        ReasonCriterion(
            criterion=CriterionCode.C2,
            state=CriterionState.PASS,
            reason=(
                "Validated clinical documentation recommends "
                "tissue sampling."
            ),
        ),
        ReasonCriterion(
            criterion=CriterionCode.C3,
            state=CriterionState.PASS,
            reason=(
                "The requested procedure is aligned with the "
                "documented clinical indication."
            ),
        ),
        ReasonCriterion(
            criterion=CriterionCode.C4,
            state=CriterionState.PASS,
            reason=(
                "Available validated pre-procedure evidence "
                "satisfies the configured suitability criterion."
            ),
        ),
    )


def make_context(
    *,
    status: DecisionStatus = DecisionStatus.APPROVE,
    cause: DecisionCause = DecisionCause.ALL_CRITERIA_PASSED,
    criteria: tuple[ReasonCriterion, ...] | None = None,
) -> ReasonContext:
    """
    Construct a complete ReasonContext.

    This represents information that already passed through:

        extraction
            ↓
        validation
            ↓
        consistency
            ↓
        evidence
            ↓
        deterministic rules
    """

    return ReasonContext(
        case_id="PA-2025-847291",
        status=status,
        cause=cause,
        facts=make_facts(),
        criteria=criteria or make_passing_criteria(),
    )


def make_success_response(
    reason: str = (
        "The validated clinical documentation supports tissue sampling "
        "of the suspicious pulmonary lesion, and the available "
        "pre-procedure evaluation supports the requested procedure."
    ),
) -> LLMResponse:
    """
    Return a valid structured LLM response.
    """

    return LLMResponse(
        raw_text=None,
        parsed=LLMReasonOutput(
            reason=reason,
        ),
        model="test-model",
        provider="fake",
        request_id="request-001",
    )


# =============================================================================
# Protocol Tests
# =============================================================================


def test_llm_reason_generator_implements_reason_generator_protocol() -> None:
    """
    LLMReasonGenerator must satisfy the ReasonGenerator application port.
    """

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    assert isinstance(
        generator,
        ReasonGenerator,
    )


def test_fake_client_implements_llm_client_protocol() -> None:
    """
    The fake demonstrates structural typing of the LLMClient protocol.
    """

    client = FakeLLMClient(
        make_success_response()
    )

    assert isinstance(
        client,
        LLMClient,
    )


# =============================================================================
# Constructor Tests
# =============================================================================


def test_generator_rejects_empty_model() -> None:
    """
    A provider request cannot be created without a model identifier.
    """

    client = FakeLLMClient(
        make_success_response()
    )

    with pytest.raises(ValueError):
        LLMReasonGenerator(
            client,
            model="",
        )


def test_generator_rejects_whitespace_model() -> None:
    client = FakeLLMClient(
        make_success_response()
    )

    with pytest.raises(ValueError):
        LLMReasonGenerator(
            client,
            model="   ",
        )


def test_generator_name_is_llm() -> None:
    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    assert generator.name == GENERATOR_NAME
    assert generator.name == "llm"


# =============================================================================
# Successful Generation
# =============================================================================


@pytest.mark.asyncio
async def test_generate_returns_reason_result() -> None:
    context = make_context()

    client = FakeLLMClient(
        make_success_response(
            "Validated evidence supports the requested procedure."
        )
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    result = await generator.generate(
        context
    )

    assert result.case_id == context.case_id
    assert result.status == context.status

    assert (
        result.reason
        == "Validated evidence supports the requested procedure."
    )

    assert result.generator == "llm"


@pytest.mark.asyncio
async def test_status_is_copied_from_context() -> None:
    """
    Critical safety test.

    The final status must come from deterministic ReasonContext.

    It must never be generated by the LLM.
    """

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.INSUFFICIENT_EVIDENCE,
    )

    client = FakeLLMClient(
        make_success_response(
            "Additional validated evidence is required."
        )
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    result = await generator.generate(
        context
    )

    assert result.status == DecisionStatus.MANUAL_REVIEW
    assert result.status == context.status


@pytest.mark.asyncio
async def test_case_id_is_copied_from_context() -> None:
    context = make_context()

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    result = await generator.generate(
        context
    )

    assert result.case_id == context.case_id


# =============================================================================
# Request Construction
# =============================================================================


@pytest.mark.asyncio
async def test_exactly_one_llm_request_is_sent() -> None:
    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        make_context()
    )

    assert len(client.requests) == 1


@pytest.mark.asyncio
async def test_request_uses_configured_model() -> None:
    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="medical-reason-model",
    )

    await generator.generate(
        make_context()
    )

    request = client.requests[0]

    assert request.model == "medical-reason-model"


@pytest.mark.asyncio
async def test_temperature_is_zero() -> None:
    """
    Reason generation should be configured for deterministic wording as much
    as the provider supports.
    """

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        make_context()
    )

    request = client.requests[0]

    assert request.temperature == DEFAULT_TEMPERATURE
    assert request.temperature == 0.0


@pytest.mark.asyncio
async def test_structured_output_schema_is_required() -> None:
    """
    Free-form LLM output should not be the contract for this component.
    """

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        make_context()
    )

    request = client.requests[0]

    assert request.response_schema is LLMReasonOutput


@pytest.mark.asyncio
async def test_request_contains_system_and_user_messages() -> None:
    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        make_context()
    )

    request = client.requests[0]

    assert len(request.messages) == 2

    assert request.messages[0].role == "system"
    assert request.messages[1].role == "user"


@pytest.mark.asyncio
async def test_system_prompt_is_the_constrained_prompt() -> None:
    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        make_context()
    )

    request = client.requests[0]

    assert request.messages[0].content == SYSTEM_PROMPT


# =============================================================================
# Boundary Tests
# =============================================================================


@pytest.mark.asyncio
async def test_prompt_contains_authoritative_decision() -> None:
    context = make_context(
        status=DecisionStatus.APPROVE,
    )

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        context
    )

    prompt = client.requests[0].messages[1].content

    assert "Decision: APPROVE" in prompt


@pytest.mark.asyncio
async def test_prompt_contains_decision_cause() -> None:
    context = make_context(
        cause=DecisionCause.ALL_CRITERIA_PASSED,
    )

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        context
    )

    prompt = client.requests[0].messages[1].content

    assert (
        DecisionCause.ALL_CRITERIA_PASSED.value
        in prompt
    )

@pytest.mark.asyncio
async def test_prompt_contains_validated_facts() -> None:
    """
    The reason generator receives canonical validated facts.

    The prompt must preserve the domain representation rather than
    converting facts into an alternative clinical representation.

    In particular, lesion dimensions remain separate numeric values:

        size_long_axis_mm
        size_short_axis_mm

    rather than being reconstructed as display text such as:

        "18 x 15 mm"
    """

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        make_context()
    )

    prompt = client.requests[0].messages[1].content

    # Pulmonary nodule
    assert '"location": "RUL"' in prompt
    assert '"size_long_axis_mm": 18.0' in prompt
    assert '"size_short_axis_mm": 15.0' in prompt
    assert '"lung_rads": "4B"' in prompt
    assert '"part-solid"' in prompt
    assert '"spiculated"' in prompt

    # PET
    assert '"suv_max": 4.2' in prompt
    assert '"fdg_avid": true' in prompt

    # Pulmonary function
    assert '"fev1_percent_predicted": 62.0' in prompt
    assert '"dlco_percent_predicted": 58.0' in prompt

    # Coagulation
    assert '"pt_seconds": 12.1' in prompt
    assert '"inr": 1.0' in prompt
    assert '"ptt_seconds": 28.4' in prompt
    assert '"status": "NORMAL"' in prompt

    # Recommendation
    assert '"tissue_sampling_recommended": true' in prompt
    assert '"biopsy_recommended": true' in prompt

    # History
    assert '"copd_documented": true' in prompt


@pytest.mark.asyncio
async def test_prompt_contains_authoritative_criteria() -> None:
    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        make_context()
    )

    prompt = client.requests[0].messages[1].content

    assert "C1" in prompt
    assert "C2" in prompt
    assert "C3" in prompt
    assert "C4" in prompt

    assert "state=PASS" in prompt


@pytest.mark.asyncio
async def test_metadata_contains_case_id() -> None:
    context = make_context()

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        context
    )

    request = client.requests[0]

    assert (
        request.metadata["case_id"]
        == context.case_id
    )

    assert (
        request.metadata["operation"]
        == "reason_generation"
    )


# =============================================================================
# UNKNOWN Semantics
# =============================================================================


@pytest.mark.asyncio
async def test_unknown_criterion_is_sent_as_unknown() -> None:
    """
    The reason layer must preserve UNKNOWN semantics.

    It must not silently convert UNKNOWN into FAIL.
    """

    criteria = list(
        make_passing_criteria()
    )

    criteria[3] = ReasonCriterion(
        criterion=CriterionCode.C4,
        state=CriterionState.UNKNOWN,
        reason=(
            "Pre-procedure suitability could not be "
            "established from validated evidence."
        ),
    )

    context = make_context(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.INSUFFICIENT_EVIDENCE,
        criteria=tuple(criteria),
    )

    client = FakeLLMClient(
        make_success_response(
            "Pre-procedure suitability could not be established "
            "from the available validated evidence."
        )
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        context
    )

    prompt = client.requests[0].messages[1].content

    assert "C4" in prompt
    assert "state=UNKNOWN" in prompt


# =============================================================================
# Structured Output Protection
# =============================================================================


class UnexpectedOutput(BaseModel):
    """
    Valid Pydantic model but invalid schema for this component.
    """

    message: str


@pytest.mark.asyncio
async def test_missing_parsed_output_is_rejected() -> None:
    client = FakeLLMClient(
        LLMResponse(
            raw_text="Some uncontrolled free-form response.",
            parsed=None,
            provider="fake",
            model="test-model",
        )
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    with pytest.raises(RuntimeError):
        await generator.generate(
            make_context()
        )


@pytest.mark.asyncio
async def test_wrong_structured_output_type_is_rejected() -> None:
    """
    A provider adapter returning a different Pydantic schema must not be
    trusted simply because it returned some BaseModel.
    """

    client = FakeLLMClient(
        LLMResponse(
            parsed=UnexpectedOutput(
                message="Wrong schema."
            ),
            provider="fake",
            model="test-model",
        )
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    with pytest.raises(RuntimeError):
        await generator.generate(
            make_context()
        )


# =============================================================================
# Provider Failure
# =============================================================================


@pytest.mark.asyncio
async def test_provider_error_is_normalized_at_reason_boundary() -> None:
    generator = LLMReasonGenerator(
        FailingLLMClient(),
        model="test-model",
    )

    with pytest.raises(RuntimeError) as exc_info:
        await generator.generate(
            make_context()
        )

    assert (
        "Unable to generate the clinical reason"
        in str(exc_info.value)
    )

    assert isinstance(
        exc_info.value.__cause__,
        LLMProviderError,
    )


# =============================================================================
# Immutability
# =============================================================================


@pytest.mark.asyncio
async def test_generator_does_not_mutate_context() -> None:
    """
    ReasonContext is frozen, but we also verify semantic preservation.
    """

    context = make_context()

    before = context.model_dump()

    client = FakeLLMClient(
        make_success_response()
    )

    generator = LLMReasonGenerator(
        client,
        model="test-model",
    )

    await generator.generate(
        context
    )

    after = context.model_dump()

    assert before == after