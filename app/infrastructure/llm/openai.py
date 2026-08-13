"""
OpenAI implementation of the provider-independent LLMClient port.

This module is the infrastructure adapter between:

    app.ports.llm
          │
          ▼
    OpenAI Python SDK
          │
          ▼
      OpenAI API

Architecture:

    Reasoning / Extraction
            │
            ▼
        LLMClient
      app.ports.llm
            ▲
            │
     OpenAILLMClient
            │
            ▼
       AsyncOpenAI

Responsibilities:

- translate LLMRequest into OpenAI SDK parameters;
- execute asynchronous OpenAI requests;
- support schema-constrained structured output;
- normalize OpenAI responses into LLMResponse;
- normalize provider exceptions into the application's LLM error hierarchy.

This module does NOT:

- build medical prompts;
- parse PDFs;
- extract medical facts;
- evaluate C1-C4;
- make authorization decisions;
- generate rule-engine results;
- read environment variables;
- choose which provider should be used.

Provider selection belongs in:

    app.infrastructure.llm.provider

The provider-independent contract belongs in:

    app.ports.llm
"""

from __future__ import annotations

import asyncio
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from app.ports.llm import (
    LLMAuthenticationError,
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMUsage,
)


# =============================================================================
# OpenAI Client
# =============================================================================


class OpenAILLMClient:
    """
    OpenAI implementation of LLMClient.

    The rest of the application should normally depend on:

        LLMClient

    rather than:

        OpenAILLMClient

    Example:

        client: LLMClient = OpenAILLMClient(
            api_key="...",
        )

        response = await client.generate(
            LLMRequest(...)
        )

    The adapter deliberately receives configuration through its constructor.

    It does not read:

        os.environ
        .env
        application settings

    directly.

    That keeps configuration ownership outside infrastructure adapters.
    """

    PROVIDER_NAME = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        base_url: str | None = None,
    ) -> None:
        """
        Create the OpenAI adapter.

        Args:
            api_key:
                OpenAI API credential.

            timeout_seconds:
                Provider request timeout.

            max_retries:
                Retry count delegated to the OpenAI SDK.

            base_url:
                Optional OpenAI-compatible API endpoint.

        Raises:
            ValueError:
                Invalid local configuration.
        """

        if not api_key.strip():
            raise ValueError(
                "OpenAI API key must not be empty."
            )

        if timeout_seconds <= 0:
            raise ValueError(
                "timeout_seconds must be greater than zero."
            )

        if max_retries < 0:
            raise ValueError(
                "max_retries must not be negative."
            )

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout_seconds,
            "max_retries": max_retries,
        }

        if base_url is not None:
            if not base_url.strip():
                raise ValueError(
                    "base_url must not be empty when provided."
                )

            client_kwargs["base_url"] = base_url

        self._client = AsyncOpenAI(
            **client_kwargs
        )


# =============================================================================
# Public Port Implementation
# =============================================================================

    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Execute one provider-independent LLM request.

        Provider SDK exceptions are normalized exactly once.

        Errors already belonging to the application's LLM error hierarchy are
        allowed to propagate unchanged.
        """

        try:
            if request.response_schema is not None:
                return await self._generate_structured(
                    request
                )

            return await self._generate_text(
                request
            )

        # ------------------------------------------------------------------
        # Already normalized by this adapter
        # ------------------------------------------------------------------

        except LLMError:
            raise

        # ------------------------------------------------------------------
        # OpenAI authentication
        # ------------------------------------------------------------------

        except AuthenticationError as exc:
            raise LLMAuthenticationError(
                "OpenAI authentication failed."
            ) from exc

        # ------------------------------------------------------------------
        # OpenAI rate limiting
        # ------------------------------------------------------------------

        except RateLimitError as exc:
            raise LLMRateLimitError(
                "OpenAI rate limit exceeded."
            ) from exc

        # ------------------------------------------------------------------
        # Timeout
        # ------------------------------------------------------------------

        except APITimeoutError as exc:
            raise LLMTimeoutError(
                "OpenAI request timed out."
            ) from exc

        except asyncio.TimeoutError as exc:
            raise LLMTimeoutError(
                "OpenAI request timed out."
            ) from exc

        # ------------------------------------------------------------------
        # Connection
        # ------------------------------------------------------------------

        except APIConnectionError as exc:
            raise LLMConnectionError(
                "Unable to connect to OpenAI."
            ) from exc

        # ------------------------------------------------------------------
        # Provider HTTP failure
        # ------------------------------------------------------------------

        except APIStatusError as exc:
            raise LLMProviderError(
                "OpenAI returned an unsuccessful "
                f"HTTP status: {exc.status_code}."
            ) from exc

        # ------------------------------------------------------------------
        # Unknown provider/adapter failure
        # ------------------------------------------------------------------

        except Exception as exc:
            raise LLMProviderError(
                "Unexpected OpenAI provider failure."
            ) from exc


# =============================================================================
# Structured Generation
# =============================================================================

    async def _generate_structured(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Execute schema-constrained structured generation.

        The caller provides:

            request.response_schema

        which is a Pydantic model class.

        The adapter asks OpenAI to produce output matching that schema.

        Invalid or missing parsed output becomes:

            LLMStructuredOutputError

        and must never silently continue into application logic.
        """

        response_schema = request.response_schema

        if response_schema is None:
            raise LLMStructuredOutputError(
                "Structured generation requires "
                "response_schema."
            )

        response = await self._client.beta.chat.completions.parse(
            model=request.model,
            messages=self._build_messages(request),
            temperature=request.temperature,
            response_format=response_schema,
        )

        choice = self._first_choice(response)

        message = choice.message

        parsed = getattr(
            message,
            "parsed",
            None,
        )

        if parsed is None:
            refusal = getattr(
                message,
                "refusal",
                None,
            )

            if refusal:
                raise LLMStructuredOutputError(
                    "OpenAI refused the structured "
                    "generation request."
                )

            raise LLMStructuredOutputError(
                "OpenAI returned no parsed structured output."
            )

        if not isinstance(
            parsed,
            response_schema,
        ):
            try:
                parsed = response_schema.model_validate(
                    parsed
                )

            except ValidationError as exc:
                raise LLMStructuredOutputError(
                    "OpenAI structured output does not "
                    "satisfy the requested schema."
                ) from exc

            except (TypeError, ValueError) as exc:
                raise LLMStructuredOutputError(
                    "OpenAI structured output could not "
                    "be converted to the requested schema."
                ) from exc

        raw_text = self._extract_message_text(
            message
        )

        return LLMResponse(
            raw_text=raw_text,
            parsed=parsed,
            model=self._extract_model(response),
            provider=self.PROVIDER_NAME,
            request_id=self._extract_request_id(
                response
            ),
            usage=self._extract_usage(response),
        )


# =============================================================================
# Text Generation
# =============================================================================

    async def _generate_text(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Execute ordinary text generation.

        This path exists because LLMClient is generic.

        The medical extraction and reason-generation paths should generally
        prefer structured output whenever a schema is available.
        """

        response = await self._client.chat.completions.create(
            model=request.model,
            messages=self._build_messages(request),
            temperature=request.temperature,
        )

        choice = self._first_choice(response)

        raw_text = self._extract_message_text(
            choice.message
        )

        return LLMResponse(
            raw_text=raw_text,
            parsed=None,
            model=self._extract_model(response),
            provider=self.PROVIDER_NAME,
            request_id=self._extract_request_id(
                response
            ),
            usage=self._extract_usage(response),
        )


# =============================================================================
# Request Translation
# =============================================================================

    @staticmethod
    def _build_messages(
        request: LLMRequest,
    ) -> list[dict[str, str]]:
        """
        Convert normalized messages into OpenAI message dictionaries.

        Input:

            tuple[LLMMessage, ...]

        Output:

            [
                {
                    "role": "system",
                    "content": "...",
                },
                ...
            ]

        No provider-specific message objects are allowed outside this adapter.
        """

        return [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in request.messages
        ]


# =============================================================================
# Response Translation
# =============================================================================

    @staticmethod
    def _first_choice(
        response: Any,
    ) -> Any:
        """
        Return the first OpenAI completion choice.

        The application currently requests one completion.

        An empty choices array is considered a provider failure rather than
        valid empty output.
        """

        choices = getattr(
            response,
            "choices",
            None,
        )

        if not choices:
            raise LLMProviderError(
                "OpenAI response contained no choices."
            )

        return choices[0]


    @staticmethod
    def _extract_message_text(
        message: Any,
    ) -> str | None:
        """
        Extract textual content from an OpenAI message.

        None is preserved when the provider does not return textual content.
        """

        content = getattr(
            message,
            "content",
            None,
        )

        if content is None:
            return None

        if isinstance(content, str):
            return content

        return str(content)


    @staticmethod
    def _extract_model(
        response: Any,
    ) -> str | None:
        """
        Extract the actual provider model identifier when available.
        """

        model = getattr(
            response,
            "model",
            None,
        )

        if model is None:
            return None

        return str(model)


    @staticmethod
    def _extract_request_id(
        response: Any,
    ) -> str | None:
        """
        Extract provider request ID when exposed by the SDK.

        Different SDK response surfaces may expose this metadata differently,
        so absence remains None rather than being fabricated.
        """

        request_id = getattr(
            response,
            "_request_id",
            None,
        )

        if request_id is None:
            request_id = getattr(
                response,
                "request_id",
                None,
            )

        if request_id is None:
            return None

        return str(request_id)


# =============================================================================
# Usage Normalization
# =============================================================================

    @staticmethod
    def _extract_usage(
        response: Any,
    ) -> LLMUsage:
        """
        Convert OpenAI token accounting into normalized LLMUsage.

        OpenAI commonly exposes:

            prompt_tokens
            completion_tokens
            total_tokens

        Our provider-independent contract exposes:

            input_tokens
            output_tokens
            total_tokens

        Missing provider values remain None.
        """

        usage = getattr(
            response,
            "usage",
            None,
        )

        if usage is None:
            return LLMUsage()

        input_tokens = getattr(
            usage,
            "prompt_tokens",
            None,
        )

        output_tokens = getattr(
            usage,
            "completion_tokens",
            None,
        )

        total_tokens = getattr(
            usage,
            "total_tokens",
            None,
        )

        return LLMUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )


# =============================================================================
# Architectural Assertion
# =============================================================================


def _assert_protocol_compatibility() -> None:
    """
    Static/documentational helper showing the intended abstraction.

    OpenAILLMClient uses structural typing and therefore does not inherit from
    LLMClient.

    The required public method is:

        async generate(
            request: LLMRequest,
        ) -> LLMResponse

    Runtime protocol checks can be performed with:

        isinstance(client, LLMClient)

    because LLMClient is decorated with @runtime_checkable.
    """


# Keep the imported protocol intentionally referenced for static tooling and
# architecture readability.
_OPENAI_CLIENT_PORT: type[LLMClient] = LLMClient