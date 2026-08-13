"""
Provider-independent LLM port.

This module defines the contract between the application and any external
LLM provider.

The medical-review business logic must not depend directly on OpenAI,
Anthropic, Azure OpenAI, or another provider SDK.

Architecture:

    Reasoning / Extraction
            │
            ▼
        LLMClient
          Protocol
            ▲
            │
    Infrastructure Adapter
            │
            ▼
          OpenAI

Responsibilities:

- define normalized LLM messages;
- define normalized LLM requests;
- define normalized LLM responses;
- define token usage information;
- define provider-independent LLM errors;
- define the LLMClient protocol.

This module does NOT:

- call an LLM provider;
- read environment variables;
- select API keys;
- implement retry logic;
- build medical prompts;
- parse PDFs;
- extract medical facts;
- evaluate C1-C4;
- make authorization decisions.

The purpose of this module is Dependency Inversion:

    application code
          │
          ▼
       LLM port
          ▲
          │
    infrastructure
"""

from __future__ import annotations

from typing import (
    Any,
    Literal,
    Mapping,
    Protocol,
    runtime_checkable,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


# =============================================================================
# Base Model
# =============================================================================


class LLMModel(BaseModel):
    """
    Base model for normalized LLM contracts.

    extra="forbid":
        Reject unexpected/provider-specific fields.

    frozen=True:
        Prevent mutation after validation.

    This is important because LLM request/response objects may be recorded
    in traces and should represent stable execution state.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Message
# =============================================================================


class LLMMessage(LLMModel):
    """
    Provider-independent chat message.

    Example:

        LLMMessage(
            role="system",
            content="Return structured output only.",
        )

    Provider-specific message objects must not leak through this boundary.
    """

    role: Literal[
        "system",
        "user",
        "assistant",
    ]

    content: str = Field(
        min_length=1,
    )


# =============================================================================
# Request
# =============================================================================


class LLMRequest(LLMModel):
    """
    Provider-independent generation request.

    Example:

        request = LLMRequest(
            messages=(
                LLMMessage(
                    role="system",
                    content="Return structured output.",
                ),
                LLMMessage(
                    role="user",
                    content="Generate a clinical explanation.",
                ),
            ),
            model="configured-model",
            temperature=0.0,
            response_schema=ReasonOutput,
        )

    response_schema contains the Pydantic model that the provider adapter
    should request from the LLM when structured output is required.
    """

    messages: tuple[LLMMessage, ...]

    model: str = Field(
        min_length=1,
    )

    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    response_schema: type[BaseModel] | None = None

    metadata: Mapping[str, Any] = Field(
        default_factory=dict,
    )


# =============================================================================
# Usage
# =============================================================================


class LLMUsage(LLMModel):
    """
    Normalized token usage returned by an LLM provider.

    Not every provider guarantees token usage information.

    Therefore:

        None

    means:

        provider did not supply the value

    and must not automatically become zero.
    """

    input_tokens: int | None = Field(
        default=None,
        ge=0,
    )

    output_tokens: int | None = Field(
        default=None,
        ge=0,
    )

    total_tokens: int | None = Field(
        default=None,
        ge=0,
    )


# =============================================================================
# Response
# =============================================================================


class LLMResponse(LLMModel):
    """
    Provider-independent LLM response.

    raw_text:
        Raw textual response when available.

    parsed:
        Pydantic-validated structured output.

    model:
        Actual model reported by the provider.

    provider:
        Provider identifier, for example "openai".

    request_id:
        Provider request identifier used for tracing/debugging.

    usage:
        Normalized token accounting.

    Important:

    `parsed` is the value application components should normally consume
    when structured generation was requested.
    """

    raw_text: str | None = None

    parsed: BaseModel | None = None

    model: str | None = None

    provider: str = Field(
        min_length=1,
    )

    request_id: str | None = None

    usage: LLMUsage = Field(
        default_factory=LLMUsage,
    )


# =============================================================================
# Errors
# =============================================================================


class LLMError(RuntimeError):
    """
    Base error for all provider-independent LLM failures.

    Higher layers may catch this error without knowing which provider
    implementation generated the original failure.
    """


class LLMTimeoutError(LLMError):
    """
    The LLM request exceeded its configured timeout.
    """


class LLMConnectionError(LLMError):
    """
    A connection to the LLM provider could not be established.
    """


class LLMAuthenticationError(LLMError):
    """
    The LLM provider rejected the configured credentials.
    """


class LLMRateLimitError(LLMError):
    """
    The provider rejected the request because of rate limiting.
    """


class LLMProviderError(LLMError):
    """
    Generic provider-side failure.

    Examples:

        HTTP 5xx
        unexpected provider response
        unsupported provider behavior
    """


class LLMStructuredOutputError(LLMError):
    """
    Structured LLM output could not satisfy the requested schema.

    This error is particularly important in the medical-review pipeline.

    Invalid model output must never silently continue into:

        validated facts
            ↓
        evidence
            ↓
        C1-C4
            ↓
        decision
    """


# =============================================================================
# LLM Client Port
# =============================================================================


@runtime_checkable
class LLMClient(Protocol):
    """
    Provider-independent asynchronous LLM client contract.

    Implementations may include:

        OpenAILLMClient
        AnthropicLLMClient
        AzureOpenAILLMClient
        LocalLLMClient
        FakeLLMClient

    Consumers depend on this protocol instead of a concrete provider.

    Example:

        class LLMReasonGenerator:

            def __init__(
                self,
                client: LLMClient,
            ) -> None:
                self._client = client

    This allows the reason generator to operate without knowing whether
    the underlying provider is OpenAI or something else.
    """

    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Execute one LLM generation request.

        Implementations are responsible for:

        1. translating LLMRequest into provider-specific parameters;
        2. calling the external provider;
        3. validating structured output;
        4. normalizing the provider response into LLMResponse;
        5. converting provider exceptions into the normalized LLMError
           hierarchy.

        The implementation must not perform medical decision logic.
        """

        ...