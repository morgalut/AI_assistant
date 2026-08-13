"""
LLM provider factory and construction layer.

This module selects the concrete provider implementation that satisfies
the provider-independent LLMClient contract.

Architecture:

    Application Configuration
              │
              ▼
      LLMProviderConfig
              │
              ▼
      create_llm_client()
              │
        ┌─────┴─────┐
        ▼           ▼
     OpenAI       Future
     Adapter      Adapter
        │
        ▼
     LLMClient


Responsibilities:

- define supported provider identifiers;
- validate provider construction configuration;
- construct the correct LLMClient implementation;
- isolate provider selection from application code.

This module does NOT:

- call the provider API;
- build prompts;
- parse PDFs;
- extract medical facts;
- evaluate C1-C4;
- generate recommendations;
- read .env directly;
- select medical models for specific workflows.

Concrete provider behavior belongs in:

    app.infrastructure.llm.openai

Provider-independent contracts belong in:

    app.ports.llm
"""

from __future__ import annotations

from enum import Enum
from typing import Callable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
)

from app.ports.llm import LLMClient


# =============================================================================
# Provider Identity
# =============================================================================


class LLMProvider(str, Enum):
    """
    Supported LLM infrastructure providers.

    Additional providers can be introduced later without changing
    application or reasoning code.
    """

    OPENAI = "openai"


# =============================================================================
# Provider Configuration
# =============================================================================


class LLMProviderConfig(BaseModel):
    """
    Configuration required to construct an LLM provider client.

    This is infrastructure configuration only.

    It deliberately does NOT include a workflow-specific model.

    Why?

    The current design already supplies model selection through:

        LLMRequest.model

    This allows different consumers to use different models while sharing
    the same provider client.

    Example:

        extraction
            -> model A

        reason generation
            -> model B

    using one OpenAILLMClient instance.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    provider: LLMProvider

    api_key: SecretStr

    timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
    )

    max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
    )

    base_url: str | None = Field(
        default=None,
        min_length=1,
    )


# =============================================================================
# Factory Error
# =============================================================================


class LLMProviderConfigurationError(RuntimeError):
    """
    Raised when the application cannot construct the requested LLM provider.

    This represents startup/configuration failure.

    It is different from:

        LLMProviderError

    which represents failure during an individual provider request.
    """


# =============================================================================
# Builder Type
# =============================================================================


ProviderBuilder = Callable[
    [LLMProviderConfig],
    LLMClient,
]


# =============================================================================
# OpenAI Construction
# =============================================================================


def _build_openai_client(
    config: LLMProviderConfig,
) -> LLMClient:
    """
    Construct the OpenAI adapter from validated provider configuration.

    The concrete adapter remains responsible for OpenAI SDK behavior.

    This factory only wires configuration into the implementation.
    """

    try:
        from app.infrastructure.llm.openai import OpenAILLMClient

    except ImportError as exc:
        raise LLMProviderConfigurationError(
            "OpenAI LLM adapter is unavailable."
        ) from exc

    try:
        client = OpenAILLMClient(
            api_key=config.api_key.get_secret_value(),
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
            base_url=config.base_url,
        )

    except Exception as exc:
        raise LLMProviderConfigurationError(
            "Unable to construct OpenAI LLM client."
        ) from exc

    return client


# =============================================================================
# Provider Registry
# =============================================================================


_PROVIDER_BUILDERS: dict[
    LLMProvider,
    ProviderBuilder,
] = {
    LLMProvider.OPENAI: _build_openai_client,
}


# =============================================================================
# Factory
# =============================================================================


def create_llm_client(
    config: LLMProviderConfig,
) -> LLMClient:
    """
    Construct the configured provider implementation.

    Flow:

        LLMProviderConfig
              │
              ▼
        provider registry
              │
              ▼
        provider builder
              │
              ▼
          LLMClient

    Higher layers should receive the returned client through dependency
    injection rather than calling this factory themselves repeatedly.
    """

    builder = _PROVIDER_BUILDERS.get(
        config.provider
    )

    if builder is None:
        raise LLMProviderConfigurationError(
            "Unsupported LLM provider: "
            f"{config.provider.value}"
        )

    client = builder(
        config
    )

    if not isinstance(
        client,
        LLMClient,
    ):
        raise LLMProviderConfigurationError(
            "Configured provider implementation does not satisfy "
            "the LLMClient protocol."
        )

    return client