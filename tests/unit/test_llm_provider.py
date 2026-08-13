"""
Unit tests for app.infrastructure.llm.provider.

This module tests LLM provider construction and selection.

Boundary under test:

    LLMProviderConfig
            │
            ▼
    create_llm_client()
            │
            ▼
        LLMClient

These tests verify:

- provider configuration validation;
- OpenAI provider selection;
- construction of OpenAILLMClient;
- LLMClient protocol compatibility;
- timeout and retry configuration validation;
- secret handling;
- base URL handling;
- provider-builder failures;
- invalid adapter detection.

These tests do NOT:

- call OpenAI;
- require a real API key;
- test OpenAI request translation;
- test reason generation;
- test extraction;
- test medical rules;
- evaluate C1-C4.

OpenAI adapter behavior is tested separately in:

    tests/unit/test_openai_llm.py
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import (
    SecretStr,
    ValidationError,
)

from app.infrastructure.llm.openai import OpenAILLMClient
from app.infrastructure.llm.provider import (
    LLMProvider,
    LLMProviderConfig,
    LLMProviderConfigurationError,
    create_llm_client,
)
from app.ports.llm import (
    LLMClient,
    LLMRequest,
    LLMResponse,
)


# =============================================================================
# Helpers
# =============================================================================


def make_config(
    **overrides: Any,
) -> LLMProviderConfig:
    """
    Create valid provider configuration for unit tests.

    Individual tests override only the field relevant to the scenario.
    """

    values: dict[str, Any] = {
        "provider": LLMProvider.OPENAI,
        "api_key": SecretStr("unit-test-key"),
        "timeout_seconds": 30.0,
        "max_retries": 2,
        "base_url": None,
    }

    values.update(overrides)

    return LLMProviderConfig(
        **values
    )


# =============================================================================
# Provider Enum
# =============================================================================


def test_openai_provider_value() -> None:
    assert LLMProvider.OPENAI.value == "openai"


def test_provider_can_be_created_from_string() -> None:
    assert LLMProvider("openai") == LLMProvider.OPENAI


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValueError):
        LLMProvider("unknown-provider")


# =============================================================================
# Configuration
# =============================================================================


def test_valid_provider_config() -> None:
    config = make_config()

    assert config.provider == LLMProvider.OPENAI
    assert config.timeout_seconds == 30.0
    assert config.max_retries == 2
    assert config.base_url is None


def test_provider_config_is_frozen() -> None:
    config = make_config()

    with pytest.raises(ValidationError):
        config.timeout_seconds = 60.0


def test_provider_config_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        LLMProviderConfig(
            provider=LLMProvider.OPENAI,
            api_key=SecretStr("test-key"),
            unexpected_field="should-fail",
        )


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        -0.1,
    ],
)
def test_non_positive_timeout_is_rejected(
    timeout: float,
) -> None:
    with pytest.raises(ValidationError):
        make_config(
            timeout_seconds=timeout,
        )


def test_timeout_above_maximum_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_config(
            timeout_seconds=301.0,
        )


@pytest.mark.parametrize(
    "max_retries",
    [
        -1,
        -10,
    ],
)
def test_negative_retry_count_is_rejected(
    max_retries: int,
) -> None:
    with pytest.raises(ValidationError):
        make_config(
            max_retries=max_retries,
        )


def test_retry_count_above_maximum_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_config(
            max_retries=11,
        )


def test_custom_base_url_is_preserved() -> None:
    config = make_config(
        base_url="https://example.test/v1",
    )

    assert config.base_url == "https://example.test/v1"


def test_empty_base_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_config(
            base_url="",
        )


# =============================================================================
# Secret Handling
# =============================================================================


def test_api_key_is_secret_string() -> None:
    config = make_config()

    assert isinstance(
        config.api_key,
        SecretStr,
    )


def test_api_key_can_be_retrieved_explicitly() -> None:
    config = make_config()

    assert (
        config.api_key.get_secret_value()
        == "unit-test-key"
    )


def test_api_key_is_not_exposed_by_string_representation() -> None:
    config = make_config()

    rendered = str(config)

    assert "unit-test-key" not in rendered


def test_api_key_is_not_exposed_by_repr() -> None:
    config = make_config()

    rendered = repr(config)

    assert "unit-test-key" not in rendered


# =============================================================================
# Factory
# =============================================================================


def test_create_openai_client() -> None:
    config = make_config()

    client = create_llm_client(
        config
    )

    assert isinstance(
        client,
        OpenAILLMClient,
    )


def test_created_client_implements_llm_client_protocol() -> None:
    config = make_config()

    client = create_llm_client(
        config
    )

    assert isinstance(
        client,
        LLMClient,
    )


def test_factory_does_not_make_provider_request() -> None:
    """
    Client construction must not contact OpenAI.

    If this test succeeds with a fake API key, construction remains separate
    from provider execution.
    """

    config = make_config(
        api_key=SecretStr(
            "this-is-not-a-real-openai-key"
        )
    )

    client = create_llm_client(
        config
    )

    assert isinstance(
        client,
        OpenAILLMClient,
    )


# =============================================================================
# Configuration Propagation
# =============================================================================


def test_factory_passes_configuration_to_openai_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify that provider.py correctly translates its validated configuration
    into OpenAILLMClient constructor arguments.

    We patch the concrete adapter so no SDK implementation details matter.
    """

    captured: dict[str, Any] = {}

    class FakeOpenAILLMClient:
        async def generate(
            self,
            request: LLMRequest,
        ) -> LLMResponse:
            raise NotImplementedError

    def fake_init(
        self: FakeOpenAILLMClient,
        *,
        api_key: str,
        timeout_seconds: float,
        max_retries: int,
        base_url: str | None,
    ) -> None:
        captured["api_key"] = api_key
        captured["timeout_seconds"] = timeout_seconds
        captured["max_retries"] = max_retries
        captured["base_url"] = base_url

    monkeypatch.setattr(
        FakeOpenAILLMClient,
        "__init__",
        fake_init,
    )

    # provider.py imports OpenAILLMClient inside the builder.
    import app.infrastructure.llm.openai as openai_module

    monkeypatch.setattr(
        openai_module,
        "OpenAILLMClient",
        FakeOpenAILLMClient,
    )

    config = make_config(
        api_key=SecretStr("secret-test-key"),
        timeout_seconds=42.0,
        max_retries=4,
        base_url="https://example.test/v1",
    )

    client = create_llm_client(
        config
    )

    assert isinstance(
        client,
        FakeOpenAILLMClient,
    )

    assert captured == {
        "api_key": "secret-test-key",
        "timeout_seconds": 42.0,
        "max_retries": 4,
        "base_url": "https://example.test/v1",
    }


# =============================================================================
# Builder Failure
# =============================================================================


def test_openai_constructor_failure_is_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A failure while constructing the concrete provider must become a
    configuration/startup error rather than leaking the implementation error.
    """

    class BrokenOpenAILLMClient:
        def __init__(
            self,
            **_: Any,
        ) -> None:
            raise RuntimeError(
                "simulated constructor failure"
            )

    import app.infrastructure.llm.openai as openai_module

    monkeypatch.setattr(
        openai_module,
        "OpenAILLMClient",
        BrokenOpenAILLMClient,
    )

    with pytest.raises(
        LLMProviderConfigurationError,
        match="Unable to construct OpenAI",
    ):
        create_llm_client(
            make_config()
        )


# =============================================================================
# Protocol Protection
# =============================================================================

def test_factory_rejects_adapter_that_does_not_implement_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Provider construction should fail if an adapter does not satisfy
    LLMClient.

    The fake adapter intentionally accepts the normal provider constructor
    arguments but does NOT implement generate().

    This ensures the test reaches the protocol validation step instead of
    failing during object construction.
    """

    class InvalidOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str,
            timeout_seconds: float,
            max_retries: int,
            base_url: str | None,
        ) -> None:
            self.api_key = api_key
            self.timeout_seconds = timeout_seconds
            self.max_retries = max_retries
            self.base_url = base_url

        # Intentionally no generate(...)

    import app.infrastructure.llm.openai as openai_module

    monkeypatch.setattr(
        openai_module,
        "OpenAILLMClient",
        InvalidOpenAIClient,
    )

    with pytest.raises(
        LLMProviderConfigurationError,
        match="does not satisfy",
    ):
        create_llm_client(
            make_config()
        )


# =============================================================================
# Structural Typing
# =============================================================================


def test_structural_fake_can_implement_llm_client() -> None:
    """
    LLMClient uses structural typing.

    Implementations therefore do not need to inherit from the Protocol.
    """

    class FakeClient:
        async def generate(
            self,
            request: LLMRequest,
        ) -> LLMResponse:
            raise NotImplementedError

    fake = FakeClient()

    assert isinstance(
        fake,
        LLMClient,
    )