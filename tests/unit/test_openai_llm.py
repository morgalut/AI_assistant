"""
Unit tests for app.infrastructure.llm.openai.

These tests verify the OpenAI infrastructure adapter without making any
real network requests.

Test boundary:

    LLMRequest
        ↓
    OpenAILLMClient
        ↓
    Fake OpenAI SDK
        ↓
    Fake provider response
        ↓
    LLMResponse

We test:

- LLMClient protocol compatibility;
- constructor validation;
- request translation;
- model propagation;
- temperature propagation;
- structured output;
- plain-text output;
- token usage normalization;
- request ID normalization;
- provider error normalization;
- malformed structured responses;
- empty provider responses.

These tests deliberately do NOT:

- call OpenAI;
- require OPENAI_API_KEY;
- test medical decision logic;
- test prompts;
- test C1-C4;
- test reason generation.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from app.infrastructure.llm.openai import OpenAILLMClient
from app.ports.llm import (
    LLMAuthenticationError,
    LLMClient,
    LLMConnectionError,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequest,
    LLMStructuredOutputError,
    LLMTimeoutError,
)


# =============================================================================
# Test Structured Schema
# =============================================================================


class StructuredOutputFixture(BaseModel):
    answer: str


# =============================================================================
# Fake OpenAI Response Objects
# =============================================================================


def make_usage(
    *,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    total_tokens: int = 15,
) -> SimpleNamespace:
    """
    Create a minimal OpenAI-like usage object.
    """

    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def make_message(
    *,
    content: str | None = "provider text",
    parsed: BaseModel | None = None,
    refusal: str | None = None,
) -> SimpleNamespace:
    """
    Create a minimal OpenAI-like message object.
    """

    return SimpleNamespace(
        content=content,
        parsed=parsed,
        refusal=refusal,
    )


def make_response(
    *,
    message: SimpleNamespace | None = None,
    model: str = "test-model-actual",
    request_id: str = "req-123",
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    """
    Create a minimal OpenAI-like completion response.
    """

    if message is None:
        message = make_message()

    if usage is None:
        usage = make_usage()

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=message,
            )
        ],
        model=model,
        _request_id=request_id,
        usage=usage,
    )


# =============================================================================
# Fake SDK Methods
# =============================================================================


class FakeCreateMethod:
    """
    Fake implementation of:

        client.chat.completions.create(...)
    """

    def __init__(
        self,
        response: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        **kwargs: Any,
    ) -> Any:
        self.calls.append(kwargs)

        if self.error is not None:
            raise self.error

        return self.response


class FakeParseMethod:
    """
    Fake implementation of:

        client.beta.chat.completions.parse(...)
    """

    def __init__(
        self,
        response: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        **kwargs: Any,
    ) -> Any:
        self.calls.append(kwargs)

        if self.error is not None:
            raise self.error

        return self.response


# =============================================================================
# Client Builder
# =============================================================================


def make_client(
    *,
    text_response: Any = None,
    structured_response: Any = None,
) -> tuple[
    OpenAILLMClient,
    FakeCreateMethod,
    FakeParseMethod,
]:
    """
    Construct OpenAILLMClient while replacing the real SDK client.

    OpenAILLMClient itself is real.

    Only its external OpenAI dependency is replaced.
    """

    client = OpenAILLMClient(
        api_key="unit-test-key",
    )

    create_method = FakeCreateMethod(
        response=text_response,
    )

    parse_method = FakeParseMethod(
        response=structured_response,
    )

    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=create_method,
            ),
        ),
        beta=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    parse=parse_method,
                ),
            ),
        ),
    )

    client._client = fake_sdk

    return (
        client,
        create_method,
        parse_method,
    )


# =============================================================================
# Request Builders
# =============================================================================


def make_text_request() -> LLMRequest:
    """
    Build a provider-independent plain-text request.
    """

    return LLMRequest(
        messages=(
            LLMMessage(
                role="system",
                content="System instruction.",
            ),
            LLMMessage(
                role="user",
                content="User input.",
            ),
        ),
        model="configured-model",
        temperature=0.0,
        metadata={
            "case_id": "case-123",
        },
    )


def make_structured_request() -> LLMRequest:
    """
    Build a provider-independent structured request.
    """

    return LLMRequest(
        messages=(
            LLMMessage(
                role="system",
                content="Return structured output.",
            ),
            LLMMessage(
                role="user",
                content="Generate the result.",
            ),
        ),
        model="configured-model",
        temperature=0.0,
        response_schema=StructuredOutputFixture,
        metadata={
            "case_id": "case-123",
        },
    )


# =============================================================================
# Architecture Tests
# =============================================================================


def test_openai_client_implements_llm_client_protocol() -> None:
    """
    The OpenAI adapter must satisfy the application port through structural
    typing.
    """

    client = OpenAILLMClient(
        api_key="unit-test-key",
    )

    assert isinstance(
        client,
        LLMClient,
    )


def test_provider_name_is_openai() -> None:
    assert OpenAILLMClient.PROVIDER_NAME == "openai"


# =============================================================================
# Constructor Validation
# =============================================================================


@pytest.mark.parametrize(
    "api_key",
    [
        "",
        " ",
        "   ",
        "\n",
    ],
)
def test_empty_api_key_is_rejected(
    api_key: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="API key",
    ):
        OpenAILLMClient(
            api_key=api_key,
        )


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        -10.0,
    ],
)
def test_invalid_timeout_is_rejected(
    timeout: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="timeout_seconds",
    ):
        OpenAILLMClient(
            api_key="test-key",
            timeout_seconds=timeout,
        )


def test_negative_max_retries_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="max_retries",
    ):
        OpenAILLMClient(
            api_key="test-key",
            max_retries=-1,
        )


def test_empty_base_url_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="base_url",
    ):
        OpenAILLMClient(
            api_key="test-key",
            base_url=" ",
        )


# =============================================================================
# Message Translation
# =============================================================================


def test_build_messages_translates_normalized_messages() -> None:
    request = make_text_request()

    messages = OpenAILLMClient._build_messages(
        request
    )

    assert messages == [
        {
            "role": "system",
            "content": "System instruction.",
        },
        {
            "role": "user",
            "content": "User input.",
        },
    ]


# =============================================================================
# Plain Text Generation
# =============================================================================


@pytest.mark.asyncio
async def test_text_generation_returns_normalized_response() -> None:
    provider_response = make_response(
        message=make_message(
            content="Generated response.",
        )
    )

    client, create_method, _ = make_client(
        text_response=provider_response,
    )

    result = await client.generate(
        make_text_request()
    )

    assert result.raw_text == "Generated response."
    assert result.parsed is None
    assert result.provider == "openai"
    assert result.model == "test-model-actual"
    assert result.request_id == "req-123"

    assert len(create_method.calls) == 1


@pytest.mark.asyncio
async def test_text_request_uses_configured_model() -> None:
    client, create_method, _ = make_client(
        text_response=make_response(),
    )

    await client.generate(
        make_text_request()
    )

    assert create_method.calls[0]["model"] == (
        "configured-model"
    )


@pytest.mark.asyncio
async def test_text_request_uses_configured_temperature() -> None:
    client, create_method, _ = make_client(
        text_response=make_response(),
    )

    request = make_text_request().model_copy(
        update={
            "temperature": 0.25,
        }
    )

    await client.generate(request)

    assert create_method.calls[0]["temperature"] == 0.25


@pytest.mark.asyncio
async def test_text_request_sends_normalized_messages() -> None:
    client, create_method, _ = make_client(
        text_response=make_response(),
    )

    await client.generate(
        make_text_request()
    )

    assert create_method.calls[0]["messages"] == [
        {
            "role": "system",
            "content": "System instruction.",
        },
        {
            "role": "user",
            "content": "User input.",
        },
    ]


# =============================================================================
# Structured Generation
# =============================================================================


@pytest.mark.asyncio
async def test_structured_generation_returns_parsed_model() -> None:
    parsed = StructuredOutputFixture(
        answer="Structured result.",
    )

    provider_response = make_response(
        message=make_message(
            content='{"answer":"Structured result."}',
            parsed=parsed,
        )
    )

    client, _, parse_method = make_client(
        structured_response=provider_response,
    )

    result = await client.generate(
        make_structured_request()
    )

    assert isinstance(
        result.parsed,
        StructuredOutputFixture,
    )

    assert result.parsed.answer == (
        "Structured result."
    )

    assert result.provider == "openai"

    assert len(parse_method.calls) == 1


@pytest.mark.asyncio
async def test_structured_request_uses_response_schema() -> None:
    parsed = StructuredOutputFixture(
        answer="OK",
    )

    client, _, parse_method = make_client(
        structured_response=make_response(
            message=make_message(
                parsed=parsed,
            )
        ),
    )

    await client.generate(
        make_structured_request()
    )

    assert (
        parse_method.calls[0]["response_format"]
        is StructuredOutputFixture
    )


@pytest.mark.asyncio
async def test_structured_request_uses_model() -> None:
    parsed = StructuredOutputFixture(
        answer="OK",
    )

    client, _, parse_method = make_client(
        structured_response=make_response(
            message=make_message(
                parsed=parsed,
            )
        ),
    )

    await client.generate(
        make_structured_request()
    )

    assert parse_method.calls[0]["model"] == (
        "configured-model"
    )


@pytest.mark.asyncio
async def test_structured_request_uses_temperature() -> None:
    parsed = StructuredOutputFixture(
        answer="OK",
    )

    client, _, parse_method = make_client(
        structured_response=make_response(
            message=make_message(
                parsed=parsed,
            )
        ),
    )

    await client.generate(
        make_structured_request()
    )

    assert parse_method.calls[0]["temperature"] == 0.0


# =============================================================================
# Structured Output Safety
# =============================================================================


@pytest.mark.asyncio
async def test_missing_parsed_output_is_rejected() -> None:
    response = make_response(
        message=make_message(
            content="not structured",
            parsed=None,
        )
    )

    client, _, _ = make_client(
        structured_response=response,
    )

    with pytest.raises(
        LLMStructuredOutputError,
        match="no parsed structured output",
    ):
        await client.generate(
            make_structured_request()
        )


@pytest.mark.asyncio
async def test_provider_refusal_is_rejected() -> None:
    response = make_response(
        message=make_message(
            content=None,
            parsed=None,
            refusal="Cannot comply.",
        )
    )

    client, _, _ = make_client(
        structured_response=response,
    )

    with pytest.raises(
        LLMStructuredOutputError,
        match="refused",
    ):
        await client.generate(
            make_structured_request()
        )


@pytest.mark.asyncio
async def test_wrong_parsed_type_is_validated() -> None:
    """
    If a provider-like implementation returns a dictionary instead of the
    expected Pydantic model, the adapter should validate it against the
    requested schema.
    """

    response = make_response(
        message=SimpleNamespace(
            content='{"answer":"converted"}',
            parsed={
                "answer": "converted",
            },
            refusal=None,
        )
    )

    client, _, _ = make_client(
        structured_response=response,
    )

    result = await client.generate(
        make_structured_request()
    )

    assert isinstance(
        result.parsed,
        StructuredOutputFixture,
    )

    assert result.parsed.answer == "converted"


@pytest.mark.asyncio
async def test_invalid_structured_data_is_rejected() -> None:
    response = make_response(
        message=SimpleNamespace(
            content='{"wrong":"field"}',
            parsed={
                "wrong": "field",
            },
            refusal=None,
        )
    )

    client, _, _ = make_client(
        structured_response=response,
    )

    with pytest.raises(
        LLMStructuredOutputError,
    ):
        await client.generate(
            make_structured_request()
        )


# =============================================================================
# Usage Normalization
# =============================================================================


@pytest.mark.asyncio
async def test_usage_is_normalized() -> None:
    response = make_response(
        usage=make_usage(
            prompt_tokens=101,
            completion_tokens=22,
            total_tokens=123,
        )
    )

    client, _, _ = make_client(
        text_response=response,
    )

    result = await client.generate(
        make_text_request()
    )

    assert result.usage.input_tokens == 101
    assert result.usage.output_tokens == 22
    assert result.usage.total_tokens == 123


@pytest.mark.asyncio
async def test_missing_usage_remains_unknown() -> None:
    response = make_response()
    response.usage = None

    client, _, _ = make_client(
        text_response=response,
    )

    result = await client.generate(
        make_text_request()
    )

    assert result.usage.input_tokens is None
    assert result.usage.output_tokens is None
    assert result.usage.total_tokens is None


# =============================================================================
# Provider Metadata
# =============================================================================


@pytest.mark.asyncio
async def test_provider_model_is_preserved() -> None:
    response = make_response(
        model="provider-model-version",
    )

    client, _, _ = make_client(
        text_response=response,
    )

    result = await client.generate(
        make_text_request()
    )

    assert result.model == "provider-model-version"


@pytest.mark.asyncio
async def test_request_id_is_preserved() -> None:
    response = make_response(
        request_id="req-test-999",
    )

    client, _, _ = make_client(
        text_response=response,
    )

    result = await client.generate(
        make_text_request()
    )

    assert result.request_id == "req-test-999"


# =============================================================================
# Empty Provider Response
# =============================================================================


@pytest.mark.asyncio
async def test_empty_choices_are_rejected() -> None:
    response = SimpleNamespace(
        choices=[],
        model="test-model",
        usage=None,
    )

    client, _, _ = make_client(
        text_response=response,
    )

    with pytest.raises(
        LLMProviderError,
        match="no choices",
    ):
        await client.generate(
            make_text_request()
        )


# =============================================================================
# Error Normalization
# =============================================================================


@pytest.mark.asyncio
async def test_asyncio_timeout_is_normalized() -> None:
    client, create_method, _ = make_client(
        text_response=None,
    )

    create_method.error = TimeoutError()

    with pytest.raises(
        LLMTimeoutError,
    ):
        await client.generate(
            make_text_request()
        )


@pytest.mark.asyncio
async def test_unexpected_error_is_normalized() -> None:
    client, create_method, _ = make_client(
        text_response=None,
    )

    create_method.error = RuntimeError(
        "provider exploded"
    )

    with pytest.raises(
        LLMProviderError,
        match="Unexpected OpenAI provider failure",
    ):
        await client.generate(
            make_text_request()
        )


# =============================================================================
# Isolation
# =============================================================================


@pytest.mark.asyncio
async def test_metadata_is_not_sent_as_provider_parameter() -> None:
    """
    Internal application metadata is useful for tracing but must not
    accidentally become an unsupported OpenAI request argument.

    Observability integration may consume this metadata separately later.
    """

    client, create_method, _ = make_client(
        text_response=make_response(),
    )

    await client.generate(
        make_text_request()
    )

    provider_call = create_method.calls[0]

    assert "metadata" not in provider_call


@pytest.mark.asyncio
async def test_structured_generation_does_not_call_text_endpoint() -> None:
    parsed = StructuredOutputFixture(
        answer="OK",
    )

    client, create_method, parse_method = make_client(
        structured_response=make_response(
            message=make_message(
                parsed=parsed,
            )
        ),
    )

    await client.generate(
        make_structured_request()
    )

    assert len(parse_method.calls) == 1
    assert len(create_method.calls) == 0


@pytest.mark.asyncio
async def test_text_generation_does_not_call_parse_endpoint() -> None:
    client, create_method, parse_method = make_client(
        text_response=make_response(),
    )

    await client.generate(
        make_text_request()
    )

    assert len(create_method.calls) == 1
    assert len(parse_method.calls) == 0