"""
Unit tests for the provider-independent LLM port.

These tests validate only:

    app/ports/llm.py

They do NOT call:

    OpenAI
    Anthropic
    external APIs
    the medical rule engine
    PDF parsing
    FastAPI

The goal is to establish a stable contract before provider-specific
infrastructure is implemented.
"""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel, ValidationError

from app.ports.llm import (
    LLMAuthenticationError,
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMUsage,
)


# =============================================================================
# Test Structured Output
# =============================================================================


class ExampleStructuredOutput(BaseModel):
    """
    Small schema used to verify structured-output behavior.

    This is intentionally unrelated to medical logic because the LLM port
    itself must remain domain-independent.
    """

    value: str


# =============================================================================
# Fake Client
# =============================================================================


class FakeLLMClient:
    """
    Minimal in-memory implementation of LLMClient.

    This proves that consumers can depend on the protocol without knowing
    anything about OpenAI or another provider.
    """

    def __init__(
        self,
        response: LLMResponse,
    ) -> None:
        self._response = response
        self.requests: list[LLMRequest] = []

    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Record the request and return the configured response.
        """

        self.requests.append(request)

        return self._response


# =============================================================================
# Message
# =============================================================================


def test_message_accepts_system_role() -> None:
    message = LLMMessage(
        role="system",
        content="You are a structured extraction system.",
    )

    assert message.role == "system"
    assert message.content


def test_message_accepts_user_role() -> None:
    message = LLMMessage(
        role="user",
        content="Extract the requested information.",
    )

    assert message.role == "user"


def test_message_accepts_assistant_role() -> None:
    message = LLMMessage(
        role="assistant",
        content="Structured response.",
    )

    assert message.role == "assistant"


def test_message_rejects_empty_content() -> None:
    with pytest.raises(ValidationError):
        LLMMessage(
            role="user",
            content="",
        )


def test_message_rejects_invalid_role() -> None:
    """
    This test assumes LLMMessage.role is constrained with Literal.

    Expected port definition:

        role: Literal[
            "system",
            "user",
            "assistant",
        ]
    """

    with pytest.raises(ValidationError):
        LLMMessage(
            role="invalid",
            content="Hello",
        )


# =============================================================================
# Request
# =============================================================================


def test_request_accepts_valid_structured_generation() -> None:
    request = LLMRequest(
        messages=(
            LLMMessage(
                role="system",
                content="Return structured output.",
            ),
            LLMMessage(
                role="user",
                content="Generate the value.",
            ),
        ),
        model="test-model",
        temperature=0.0,
        response_schema=ExampleStructuredOutput,
    )

    assert request.model == "test-model"

    assert request.temperature == 0.0

    assert len(request.messages) == 2

    assert (
        request.response_schema
        is ExampleStructuredOutput
    )


def test_request_defaults_temperature_to_zero() -> None:
    request = LLMRequest(
        messages=(
            LLMMessage(
                role="user",
                content="Hello",
            ),
        ),
        model="test-model",
    )

    assert request.temperature == 0.0


def test_request_rejects_empty_model() -> None:
    with pytest.raises(ValidationError):
        LLMRequest(
            messages=(
                LLMMessage(
                    role="user",
                    content="Hello",
                ),
            ),
            model="",
        )


def test_request_rejects_temperature_below_zero() -> None:
    with pytest.raises(ValidationError):
        LLMRequest(
            messages=(
                LLMMessage(
                    role="user",
                    content="Hello",
                ),
            ),
            model="test-model",
            temperature=-0.1,
        )


def test_request_rejects_temperature_above_two() -> None:
    with pytest.raises(ValidationError):
        LLMRequest(
            messages=(
                LLMMessage(
                    role="user",
                    content="Hello",
                ),
            ),
            model="test-model",
            temperature=2.1,
        )


def test_request_rejects_unknown_fields() -> None:
    """
    extra="forbid" protects the normalized contract from accidental
    provider-specific fields leaking into it.
    """

    with pytest.raises(ValidationError):
        LLMRequest(
            messages=(
                LLMMessage(
                    role="user",
                    content="Hello",
                ),
            ),
            model="test-model",
            provider_specific_option=True,
        )


# =============================================================================
# Immutability
# =============================================================================


def test_request_is_immutable() -> None:
    request = LLMRequest(
        messages=(
            LLMMessage(
                role="user",
                content="Hello",
            ),
        ),
        model="test-model",
    )

    with pytest.raises(ValidationError):
        request.temperature = 1.0


def test_message_is_immutable() -> None:
    message = LLMMessage(
        role="user",
        content="Hello",
    )

    with pytest.raises(ValidationError):
        message.content = "Changed"


# =============================================================================
# Usage
# =============================================================================


def test_usage_accepts_valid_token_counts() -> None:
    usage = LLMUsage(
        input_tokens=100,
        output_tokens=25,
        total_tokens=125,
    )

    assert usage.input_tokens == 100
    assert usage.output_tokens == 25
    assert usage.total_tokens == 125


def test_usage_allows_unknown_values() -> None:
    """
    Some providers may not return token accounting.

    Missing data should remain None rather than being fabricated.
    """

    usage = LLMUsage()

    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.total_tokens is None


def test_usage_rejects_negative_token_count() -> None:
    with pytest.raises(ValidationError):
        LLMUsage(
            input_tokens=-1,
        )


# =============================================================================
# Response
# =============================================================================


def test_response_accepts_structured_output() -> None:
    parsed = ExampleStructuredOutput(
        value="hello",
    )

    response = LLMResponse(
        raw_text='{"value":"hello"}',
        parsed=parsed,
        model="test-model",
        provider="fake",
        request_id="request-123",
        usage=LLMUsage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
        ),
    )

    assert response.provider == "fake"

    assert response.model == "test-model"

    assert response.request_id == "request-123"

    assert isinstance(
        response.parsed,
        ExampleStructuredOutput,
    )

    assert response.parsed.value == "hello"

    assert response.usage.total_tokens == 15


def test_response_allows_missing_raw_text() -> None:
    response = LLMResponse(
        parsed=ExampleStructuredOutput(
            value="hello",
        ),
        provider="fake",
    )

    assert response.raw_text is None


def test_response_requires_provider() -> None:
    with pytest.raises(ValidationError):
        LLMResponse(
            raw_text="hello",
            provider="",
        )


# =============================================================================
# Protocol
# =============================================================================


def test_fake_client_implements_llm_client_protocol() -> None:
    """
    Structural typing is the core reason for using Protocol.

    FakeLLMClient does not inherit from LLMClient.

    It satisfies the contract simply by implementing:

        async generate(LLMRequest) -> LLMResponse
    """

    client = FakeLLMClient(
        response=LLMResponse(
            provider="fake",
            raw_text="hello",
        )
    )

    assert isinstance(
        client,
        LLMClient,
    )


@pytest.mark.asyncio
async def test_fake_client_can_generate_response() -> None:
    response = LLMResponse(
        provider="fake",
        parsed=ExampleStructuredOutput(
            value="generated",
        ),
    )

    client = FakeLLMClient(
        response=response,
    )

    request = LLMRequest(
        messages=(
            LLMMessage(
                role="user",
                content="Generate something.",
            ),
        ),
        model="test-model",
        response_schema=ExampleStructuredOutput,
    )

    result = await client.generate(
        request
    )

    assert result == response

    assert len(client.requests) == 1

    assert client.requests[0] == request


# =============================================================================
# Error Hierarchy
# =============================================================================


@pytest.mark.parametrize(
    "error_type",
    [
        LLMTimeoutError,
        LLMConnectionError,
        LLMAuthenticationError,
        LLMRateLimitError,
        LLMProviderError,
        LLMStructuredOutputError,
    ],
)
def test_provider_errors_inherit_from_llm_error(
    error_type: type[LLMError],
) -> None:
    error = error_type(
        "provider failure"
    )

    assert isinstance(
        error,
        LLMError,
    )

    assert isinstance(
        error,
        RuntimeError,
    )


def test_structured_output_error_can_be_caught_generically() -> None:
    """
    Consumers may handle specific failures or fall back through LLMError.
    """

    try:
        raise LLMStructuredOutputError(
            "invalid structured output"
        )

    except LLMError as exc:
        assert (
            str(exc)
            == "invalid structured output"
        )


# =============================================================================
# Metadata
# =============================================================================


def test_request_supports_provider_independent_metadata() -> None:
    request = LLMRequest(
        messages=(
            LLMMessage(
                role="user",
                content="Hello",
            ),
        ),
        model="test-model",
        metadata={
            "case_id": "PA-2025-847291",
            "operation": "reason_generation",
        },
    )

    assert (
        request.metadata["case_id"]
        == "PA-2025-847291"
    )

    assert (
        request.metadata["operation"]
        == "reason_generation"
    )