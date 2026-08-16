"""
Application runtime configuration.

This module is the single typed boundary between environment configuration
and application composition.

Architecture:

    environment / .env
          ↓
    ApplicationSettings
          ↓
       app/main.py
          ↓
    concrete infrastructure

Responsibilities:

- load runtime configuration;
- validate required configuration;
- provide typed settings to the composition root;
- keep secrets outside source code.

This module does NOT:

- construct OpenAI clients;
- parse PDFs;
- evaluate medical rules;
- review cases;
- expose secrets through APIs;
- log secret values.

Security rule:

    API keys must never be:

    - hardcoded;
    - committed to source control;
    - returned by diagnostics;
    - emitted into logs.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import (
    Field,
    SecretStr,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


# =============================================================================
# Paths
# =============================================================================


PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent


DEFAULT_RULE_CONFIG_PATH = (
    PROJECT_ROOT
    / "config"
    / "rules.yaml"
)


# =============================================================================
# Settings
# =============================================================================


class ApplicationSettings(BaseSettings):
    """
    Complete runtime configuration for the medical-review service.

    Environment variables are intentionally explicit.

    Example:

        OPENAI_API_KEY=...
        OPENAI_MODEL=gpt-4.1-mini
        OPENAI_TIMEOUT_SECONDS=60
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------

    app_name: str = Field(
        default="AI Medical Case Review",
    )

    app_version: str = Field(
        default="0.1.0",
    )

    environment: str = Field(
        default="development",
    )

    log_level: str = Field(
        default="INFO",
    )

    # -------------------------------------------------------------------------
    # OpenAI
    # -------------------------------------------------------------------------

    openai_api_key: SecretStr | None = Field(
        default=None,
    )

    openai_model: str = Field(
        default="gpt-4.1-mini",
        min_length=1,
    )

    openai_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
    )

    openai_max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
    )

    # -------------------------------------------------------------------------
    # LLM behavior
    # -------------------------------------------------------------------------

    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    # -------------------------------------------------------------------------
    # Rules
    # -------------------------------------------------------------------------

    rule_config_path: Path = Field(
        default=DEFAULT_RULE_CONFIG_PATH,
    )

    # -------------------------------------------------------------------------
    # Runtime
    # -------------------------------------------------------------------------

    host: str = Field(
        default="0.0.0.0",
    )

    port: int = Field(
        default=8000,
        ge=1,
        le=65535,
    )

    # -------------------------------------------------------------------------
    # Convenience
    # -------------------------------------------------------------------------

    @property
    def openai_configured(self) -> bool:
        """
        Return whether an OpenAI API credential was supplied.

        This does not validate the credential with OpenAI.
        """

        if self.openai_api_key is None:
            return False

        return bool(
            self.openai_api_key
            .get_secret_value()
            .strip()
        )


# =============================================================================
# Cached Settings
# =============================================================================


@lru_cache(maxsize=1)
def get_settings() -> ApplicationSettings:
    """
    Return the process-wide immutable configuration snapshot.

    Settings are parsed once during normal runtime.

    Tests may clear the cache with:

        get_settings.cache_clear()
    """

    return ApplicationSettings()