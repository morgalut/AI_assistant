"""
Operational health and dependency diagnostics API.

This module exposes infrastructure/runtime status only.

Endpoints:

    GET /health
    GET /api/v1/diagnostics

The two endpoints intentionally answer different questions.

    /health

        "Is this FastAPI process alive and able to serve HTTP?"

    /api/v1/diagnostics

        "Are the dependencies required by the medical-review pipeline ready?"

Architecture:

    Docker / load balancer
            |
            v
        GET /health
            |
            v
        process liveness


    operator / monitoring
            |
            v
    GET /api/v1/diagnostics
            |
            +--> parser
            +--> extraction / LLM
            +--> rule configuration
            +--> reason generation
            +--> run store
            |
            v
        readiness view

Important boundaries
--------------------

This module must NOT:

- review a medical case;
- parse a real patient PDF;
- call the rule engine with patient data;
- generate a medical decision;
- expose API keys;
- expose prompts;
- expose patient information;
- expose raw dependency exceptions;
- expose environment variables.

Diagnostics should be cheap and safe.

A diagnostic check should answer whether a dependency is configured and
operational. It should not execute the complete business workflow.
"""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import (
    Annotated,
    Awaitable,
    Callable,
    Protocol,
    runtime_checkable,
)

from fastapi import (
    APIRouter,
    Depends,
    status,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


# =============================================================================
# Routers
# =============================================================================


health_router = APIRouter(
    tags=["health"],
)


router = APIRouter(
    prefix="/api/v1/diagnostics",
    tags=["diagnostics"],
)


# =============================================================================
# API Base Model
# =============================================================================


class DiagnosticsAPIModel(BaseModel):
    """
    Strict immutable base model for diagnostics responses.

    Diagnostics are public operational contracts.

    Unexpected fields must therefore not silently enter the response.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Status
# =============================================================================


class DependencyStatus(str, Enum):
    """
    State of one runtime dependency.

    HEALTHY:
        Dependency is available for normal operation.

    DEGRADED:
        Dependency is available but operating with reduced capability.

    UNAVAILABLE:
        Dependency cannot currently satisfy its responsibility.
    """

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


class ReadinessStatus(str, Enum):
    """
    Aggregate application readiness.

    READY:
        All required dependencies are healthy.

    DEGRADED:
        No required dependency is unavailable, but at least one dependency
        reports degraded operation.

    NOT_READY:
        At least one required dependency is unavailable.
    """

    READY = "READY"
    DEGRADED = "DEGRADED"
    NOT_READY = "NOT_READY"


# =============================================================================
# Liveness Response
# =============================================================================


class HealthResponse(DiagnosticsAPIModel):
    """
    Minimal process-liveness response.

    This endpoint deliberately does not inspect external dependencies.
    """

    status: str = Field(
        default="ok",
    )


# =============================================================================
# Dependency Result
# =============================================================================


class DependencyDiagnostic(DiagnosticsAPIModel):
    """
    Safe result for one dependency check.

    `detail` must remain operational and sanitized.

    Good examples:

        "PyMuPDF parser configured."
        "Rule configuration loaded."
        "LLM client unavailable."

    Bad examples:

        API keys
        complete exception tracebacks
        prompts
        patient data
        raw provider responses
    """

    name: str = Field(
        ...,
        min_length=1,
        max_length=100,
    )

    status: DependencyStatus

    required: bool = True

    detail: str | None = Field(
        default=None,
        max_length=500,
    )


# =============================================================================
# Diagnostics Response
# =============================================================================


class DiagnosticsResponse(DiagnosticsAPIModel):
    """
    Complete readiness snapshot.
    """

    status: ReadinessStatus

    dependencies: tuple[
        DependencyDiagnostic,
        ...,
    ]


# =============================================================================
# Diagnostic Check Port
# =============================================================================


@runtime_checkable
class DiagnosticCheck(Protocol):
    """
    Port implemented by one dependency health check.

    Examples:

        ParserDiagnosticCheck
        LLMDiagnosticCheck
        RuleConfigDiagnosticCheck
        RunStoreDiagnosticCheck

    A check owns knowledge of its dependency.

    The API layer only knows that it can call:

        await check()

    and receive a safe DependencyDiagnostic.
    """

    async def __call__(
        self,
    ) -> DependencyDiagnostic:
        ...


# =============================================================================
# Diagnostic Registry
# =============================================================================


class DiagnosticRegistry:
    """
    Collection of dependency diagnostic checks.

    The registry is intentionally infrastructure-agnostic.

    app/main.py will construct the concrete checks and inject them here.

    This prevents diagnostics.py from importing:

        OpenAI
        PyMuPDF
        RuleConfig loaders
        database drivers

    directly.
    """

    def __init__(
        self,
        checks: tuple[
            DiagnosticCheck,
            ...,
        ] = (),
    ) -> None:
        self._checks = checks

    @property
    def checks(
        self,
    ) -> tuple[
        DiagnosticCheck,
        ...,
    ]:
        """
        Return configured checks as an immutable collection.
        """

        return self._checks

    async def run(
        self,
    ) -> tuple[
        DependencyDiagnostic,
        ...,
    ]:
        """
        Execute all configured checks.

        Checks are independent, so they may run concurrently.

        One failed check must not prevent the remaining checks from running.

        Unexpected exceptions are converted into sanitized UNAVAILABLE
        diagnostics rather than leaking implementation details.
        """

        if not self._checks:
            return ()

        results = await asyncio.gather(
            *(
                self._run_check(
                    check
                )
                for check in self._checks
            )
        )

        return tuple(
            results
        )

    @staticmethod
    async def _run_check(
        check: DiagnosticCheck,
    ) -> DependencyDiagnostic:
        """
        Execute one check safely.

        A diagnostic implementation should normally catch its own known
        provider-specific errors.

        This outer boundary exists as a final fail-safe.
        """

        try:
            return await check()

        except Exception:
            return DependencyDiagnostic(
                name=_diagnostic_name(
                    check
                ),
                status=DependencyStatus.UNAVAILABLE,
                required=True,
                detail=(
                    "Dependency diagnostic failed."
                ),
            )


# =============================================================================
# Dependency Injection
# =============================================================================


def get_diagnostic_registry() -> DiagnosticRegistry:
    """
    Resolve the configured diagnostic registry.

    app/main.py will override/wire this dependency.

    Keeping construction outside this module preserves dependency inversion.
    """

    return DiagnosticRegistry()


DiagnosticRegistryDependency = Annotated[
    DiagnosticRegistry,
    Depends(
        get_diagnostic_registry
    ),
]


# =============================================================================
# Helpers
# =============================================================================


def _diagnostic_name(
    check: object,
) -> str:
    """
    Return a safe diagnostic name without exposing object representation.

    Concrete diagnostic checks should preferably expose a `name` attribute.

    If they do not, the class name is used.
    """

    name = getattr(
        check,
        "name",
        None,
    )

    if (
        isinstance(name, str)
        and name.strip()
    ):
        return name.strip()

    return type(check).__name__


def determine_readiness(
    dependencies: tuple[
        DependencyDiagnostic,
        ...,
    ],
) -> ReadinessStatus:
    """
    Calculate aggregate readiness deterministically.

    Precedence:

        required UNAVAILABLE
            ↓
        NOT_READY

        otherwise any DEGRADED
            ↓
        DEGRADED

        otherwise
            ↓
        READY

    Optional unavailable dependencies do not make the application NOT_READY.

    Example:

        primary parser       HEALTHY     required
        rule configuration  HEALTHY     required
        optional telemetry  UNAVAILABLE optional

            -> READY

    This distinction lets observability or optional infrastructure fail
    without incorrectly declaring the medical-review service unusable.
    """

    required_unavailable = any(
        dependency.required
        and dependency.status
        is DependencyStatus.UNAVAILABLE
        for dependency in dependencies
    )

    if required_unavailable:
        return ReadinessStatus.NOT_READY

    degraded = any(
        dependency.status
        is DependencyStatus.DEGRADED
        for dependency in dependencies
    )

    if degraded:
        return ReadinessStatus.DEGRADED

    return ReadinessStatus.READY


# =============================================================================
# GET /health
# =============================================================================


@health_router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Application liveness",
)
async def health() -> HealthResponse:
    """
    Return process liveness.

    No external dependency is contacted here.

    This makes the endpoint suitable for:

        Docker HEALTHCHECK
        Kubernetes livenessProbe
        load-balancer process checks
    """

    return HealthResponse()


# =============================================================================
# GET /api/v1/diagnostics
# =============================================================================


@router.get(
    "",
    response_model=DiagnosticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Application dependency diagnostics",
)
async def diagnostics(
    registry: DiagnosticRegistryDependency,
) -> DiagnosticsResponse:
    """
    Return sanitized dependency readiness information.

    HTTP 200 is intentionally returned even for NOT_READY.

    Why?

    The diagnostics endpoint itself worked correctly.

    The readiness state is represented explicitly in the JSON response:

        {
            "status": "NOT_READY",
            ...
        }

    A future dedicated Kubernetes readiness endpoint may choose to translate
    NOT_READY into HTTP 503.
    """

    dependencies = await registry.run()

    readiness = determine_readiness(
        dependencies
    )

    return DiagnosticsResponse(
        status=readiness,
        dependencies=dependencies,
    )