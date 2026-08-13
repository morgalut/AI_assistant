"""
Constrained LLM-based recommendation reason generation.

This module converts an already-computed deterministic medical decision into
a short human-readable clinical explanation.

Architecture:

    Deterministic Pipeline
            │
            ▼
       ReasonContext
       ├── case_id
       ├── status
       ├── cause
       ├── validated facts
       └── C1-C4 results
            │
            ▼
    LLMReasonGenerator
            │
            ▼
        LLMClient
            │
            ▼
    Structured reason only
            │
            ▼
       ReasonResult


CRITICAL DESIGN BOUNDARY
========================

The decision already exists before this component executes.

The LLM may explain the decision.

The LLM must never:

- calculate C1-C4;
- change APPROVE to MANUAL_REVIEW;
- change MANUAL_REVIEW to APPROVE;
- modify criterion states;
- infer missing clinical facts;
- invent clinical information;
- inspect raw PDFs;
- access rule thresholds;
- resolve consistency conflicts;
- modify evidence;
- provide additional medical advice.

The LLM output schema intentionally contains only:

    reason

The model therefore has no output field through which it can modify the
authoritative decision.
"""

from __future__ import annotations

import json
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from app.domain.criteria import CriterionState
from app.ports.llm import (
    LLMClient,
    LLMError,
    LLMMessage,
    LLMRequest,
    LLMStructuredOutputError,
)
from app.reasoning.base import (
    ReasonContext,
    ReasonGenerator,
    ReasonResult,
)


# =============================================================================
# Constants
# =============================================================================


GENERATOR_NAME: Final[str] = "llm"

DEFAULT_TEMPERATURE: Final[float] = 0.0


SYSTEM_PROMPT: Final[str] = """
You are a medical documentation summarizer.

Your only task is to write a short clinical explanation for an authorization
decision that has already been made by deterministic software.

STRICT RULES:

1. The supplied decision is authoritative. Never change it.
2. Use only the validated facts and criterion results supplied to you.
3. Do not infer, assume, or invent missing medical information.
4. Do not recalculate any criterion.
5. PASS, FAIL, and UNKNOWN criterion states are authoritative.
6. UNKNOWN means insufficient validated evidence to establish the criterion.
7. Do not describe UNKNOWN as a confirmed clinical failure.
8. Do not mention Python, prompts, rule-engine implementation, scoring,
   thresholds, hidden reasoning, or internal system architecture.
9. Do not provide additional medical advice.
10. Write professional clinical English.
11. Keep the explanation concise: one or two sentences.
12. Return only the requested structured output.
""".strip()


# =============================================================================
# Structured LLM Output
# =============================================================================


class LLMReasonOutput(BaseModel):
    """
    The only information the LLM is permitted to generate.

    The schema deliberately excludes:

        status
        cause
        criteria
        evidence
        clinical facts

    Those values are authoritative inputs owned by deterministic components.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    reason: str = Field(
        ...,
        min_length=1,
        max_length=1000,
    )


# =============================================================================
# Prompt Serialization
# =============================================================================


def _serialize_facts(
    context: ReasonContext,
) -> str:
    """
    Serialize validated ClinicalFacts for prompt input.

    ClinicalFacts is already a validated domain object.

    exclude_none=True is important because absent information should not be
    represented as though a clinical value exists.

    The function performs serialization only.

    It does not interpret or modify clinical facts.
    """

    facts = context.facts.model_dump(
        mode="json",
        exclude_none=True,
    )

    return json.dumps(
        facts,
        ensure_ascii=False,
        sort_keys=True,
    )


def _format_criterion(
    code: str,
    state: CriterionState,
    reason: str,
) -> str:
    """
    Serialize one authoritative criterion result.

    No criterion evaluation occurs here.
    """

    return (
        f"- {code}: "
        f"state={state.value}; "
        f"validated_summary={reason}"
    )


def _serialize_criteria(
    context: ReasonContext,
) -> str:
    """
    Serialize all already-evaluated C1-C4 results.
    """

    return "\n".join(
        _format_criterion(
            criterion.criterion.value,
            criterion.state,
            criterion.reason,
        )
        for criterion in context.criteria
    )


# =============================================================================
# Prompt Construction
# =============================================================================


def _build_user_prompt(
    context: ReasonContext,
) -> str:
    """
    Build the constrained prompt payload.

    The LLM receives only data already present in ReasonContext:

        case identity
        fixed decision
        fixed decision cause
        validated facts
        fixed criterion results

    It does not receive:

        raw PDFs
        raw extraction output
        evidence documents
        rule configuration
        medical thresholds
        internal decision implementation
    """

    facts = _serialize_facts(context)

    criteria = _serialize_criteria(context)

    return (
        "Generate a short clinical explanation for the following "
        "already-computed authorization result.\n\n"
        f"Case ID: {context.case_id}\n"
        f"Decision: {context.status.value}\n"
        f"Decision cause: {context.cause.value}\n\n"
        "Validated clinical facts:\n"
        f"{facts}\n\n"
        "Authoritative criterion results:\n"
        f"{criteria}\n\n"
        "The decision and criterion states are final. "
        "Do not modify, reinterpret, or recalculate them."
    )


# =============================================================================
# LLM Request
# =============================================================================


def _build_request(
    context: ReasonContext,
    *,
    model: str,
) -> LLMRequest:
    """
    Convert ReasonContext into a provider-independent LLMRequest.

    Structured output is mandatory.

    Temperature is fixed at zero for this use case.
    """

    return LLMRequest(
        messages=(
            LLMMessage(
                role="system",
                content=SYSTEM_PROMPT,
            ),
            LLMMessage(
                role="user",
                content=_build_user_prompt(context),
            ),
        ),
        model=model,
        temperature=DEFAULT_TEMPERATURE,
        response_schema=LLMReasonOutput,
        metadata={
            "case_id": context.case_id,
            "operation": "reason_generation",
        },
    )


# =============================================================================
# Response Validation
# =============================================================================


def _extract_reason(
    parsed: BaseModel | None,
) -> str:
    """
    Extract the generated reason from validated structured output.

    Even though the infrastructure adapter is responsible for structured
    output validation, this layer verifies the expected concrete schema again.

    This protects the application boundary from an incorrectly implemented
    provider adapter.
    """

    if parsed is None:
        raise LLMStructuredOutputError(
            "LLM response did not contain structured reason output."
        )

    if not isinstance(
        parsed,
        LLMReasonOutput,
    ):
        raise LLMStructuredOutputError(
            "LLM response contained an unexpected structured-output type."
        )

    reason = parsed.reason.strip()

    if not reason:
        raise LLMStructuredOutputError(
            "LLM reason was empty after normalization."
        )

    return reason


# =============================================================================
# Generator
# =============================================================================


class LLMReasonGenerator:
    """
    ReasonGenerator implementation backed by an LLMClient.

    Dependency injection is used intentionally:

        LLMReasonGenerator
                │
                ▼
            LLMClient
                ▲
         ┌──────┴──────┐
         │             │
       Fake          OpenAI
       Test          Adapter

    The generator contains no provider-specific SDK code.
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        model: str,
    ) -> None:
        """
        Create an LLM reason generator.

        Args:
            client:
                Provider-independent LLM client.

            model:
                Model identifier supplied to the provider adapter.

        Raises:
            ValueError:
                If model is empty.
        """

        normalized_model = model.strip()

        if not normalized_model:
            raise ValueError(
                "LLM reason model must not be empty."
            )

        self._client = client
        self._model = normalized_model

    @property
    def name(self) -> str:
        """
        Stable generator identifier used by ReasonResult.
        """

        return GENERATOR_NAME

    async def generate(
        self,
        context: ReasonContext,
    ) -> ReasonResult:
        """
        Generate explanatory text for an already-fixed decision.

        Flow:

            ReasonContext
                ↓
            LLMRequest
                ↓
            LLMClient.generate()
                ↓
            LLMReasonOutput
                ↓
            ReasonResult

        The authoritative status is copied directly from ReasonContext.

        It is never obtained from the LLM.
        """

        request = _build_request(
            context,
            model=self._model,
        )

        try:
            response = await self._client.generate(
                request
            )

            reason = _extract_reason(
                response.parsed
            )

        except LLMError as exc:
            raise RuntimeError(
                "Unable to generate the clinical reason using the LLM."
            ) from exc

        return ReasonResult(
            case_id=context.case_id,
            status=context.status,
            reason=reason,
            generator=self.name,
        )


# =============================================================================
# Architectural Type Check
# =============================================================================


def _reason_generator_contract(
    generator: LLMReasonGenerator,
) -> ReasonGenerator:
    """
    Type-checking helper documenting that LLMReasonGenerator satisfies the
    ReasonGenerator protocol.

    No runtime behavior depends on this function.
    """

    return generator