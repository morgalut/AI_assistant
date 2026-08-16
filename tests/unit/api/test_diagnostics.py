"""
Unit tests for app.api.diagnostics.

These tests verify the operational health/readiness boundary.

The diagnostics API deliberately separates:

    /health
        -> process liveness

    /api/v1/diagnostics
        -> dependency readiness

Important invariants:

1. Liveness must not depend on external services.
2. Required UNAVAILABLE dependency -> NOT_READY.
3. Optional UNAVAILABLE dependency does not -> NOT_READY.
4. DEGRADED dependency -> DEGRADED.
5. Diagnostic exceptions must be sanitized.
6. One broken diagnostic must not prevent other diagnostics from running.
7. Diagnostic output must not expose raw exception information.

These tests intentionally do NOT test:

- real OpenAI connectivity;
- real PyMuPDF behavior;
- real rule configuration loading;
- real databases;
- ReviewCase execution;
- medical decisions;
- Docker;
- FastAPI application composition.

Those concerns belong to integration/E2E/runtime tests.
"""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from app.api.diagnostics import (
    DependencyDiagnostic,
    DependencyStatus,
    DiagnosticRegistry,
    DiagnosticsResponse,
    HealthResponse,
    ReadinessStatus,
    determine_readiness,
    diagnostics,
    health,
)


# =============================================================================
# Test Diagnostic Checks
# =============================================================================


class FakeDiagnosticCheck:
    """
    Deterministic diagnostic test double.
    """

    def __init__(
        self,
        *,
        name: str,
        dependency_status: DependencyStatus,
        required: bool = True,
        detail: str | None = None,
    ) -> None:
        self.name = name
        self._status = dependency_status
        self._required = required
        self._detail = detail
        self.calls = 0

    async def __call__(
        self,
    ) -> DependencyDiagnostic:
        self.calls += 1

        return DependencyDiagnostic(
            name=self.name,
            status=self._status,
            required=self._required,
            detail=self._detail,
        )


class ExplodingDiagnosticCheck:
    """
    Diagnostic that raises an unexpected infrastructure exception.

    The exception deliberately contains secret-like information.

    None of it may escape through the public diagnostics API.
    """

    name = "llm"

    async def __call__(
        self,
    ) -> DependencyDiagnostic:
        raise RuntimeError(
            "OpenAI authentication failed "
            "api_key=sk-super-secret-key"
        )


class UnnamedExplodingDiagnosticCheck:
    """
    Failed check without an explicit name.

    The registry should safely fall back to the class name.
    """

    async def __call__(
        self,
    ) -> DependencyDiagnostic:
        raise RuntimeError(
            "database_password=super-secret"
        )


class CoordinatedDiagnosticCheck:
    """
    Test double used to prove checks execute concurrently.

    Each check signals that it started, then waits until all checks have
    reached the synchronization point.

    If DiagnosticRegistry executed checks sequentially, this test would
    deadlock until the timeout.
    """

    def __init__(
        self,
        *,
        name: str,
        started: set[str],
        all_started: asyncio.Event,
        expected_count: int,
    ) -> None:
        self.name = name
        self._started = started
        self._all_started = all_started
        self._expected_count = expected_count

    async def __call__(
        self,
    ) -> DependencyDiagnostic:
        self._started.add(
            self.name
        )

        if len(self._started) == self._expected_count:
            self._all_started.set()

        await asyncio.wait_for(
            self._all_started.wait(),
            timeout=0.5,
        )

        return DependencyDiagnostic(
            name=self.name,
            status=DependencyStatus.HEALTHY,
            required=True,
        )


# =============================================================================
# Model Validation
# =============================================================================


def test_dependency_diagnostic_is_strict() -> None:
    """
    Unexpected public fields must fail validation.
    """

    with pytest.raises(ValidationError):
        DependencyDiagnostic(
            name="parser",
            status=DependencyStatus.HEALTHY,
            required=True,
            secret="should-not-exist",
        )


def test_dependency_diagnostic_is_immutable() -> None:
    dependency = DependencyDiagnostic(
        name="parser",
        status=DependencyStatus.HEALTHY,
    )

    with pytest.raises(ValidationError):
        dependency.status = DependencyStatus.UNAVAILABLE


def test_dependency_name_must_not_be_empty() -> None:
    with pytest.raises(ValidationError):
        DependencyDiagnostic(
            name="",
            status=DependencyStatus.HEALTHY,
        )


def test_dependency_detail_has_bounded_length() -> None:
    """
    Prevent diagnostics from accidentally becoming a large logging channel.
    """

    with pytest.raises(ValidationError):
        DependencyDiagnostic(
            name="llm",
            status=DependencyStatus.UNAVAILABLE,
            detail="x" * 501,
        )


# =============================================================================
# Liveness
# =============================================================================


@pytest.mark.asyncio
async def test_health_returns_ok() -> None:
    result = await health()

    assert isinstance(
        result,
        HealthResponse,
    )

    assert result.status == "ok"


@pytest.mark.asyncio
async def test_health_does_not_run_dependency_checks() -> None:
    """
    /health represents process liveness only.

    External dependency state must not influence it.
    """

    exploding = ExplodingDiagnosticCheck()

    # Deliberately create a broken registry.
    #
    # The important point is that health() neither accepts nor evaluates it.
    registry = DiagnosticRegistry(
        checks=(
            exploding,
        ),
    )

    result = await health()

    assert result.status == "ok"

    # Keep the object alive in the test to make the boundary explicit.
    assert registry.checks == (
        exploding,
    )


def test_health_serializes_minimal_contract() -> None:
    response = HealthResponse()

    assert response.model_dump(
        mode="json"
    ) == {
        "status": "ok",
    }


# =============================================================================
# Readiness — Empty Registry
# =============================================================================


def test_empty_dependency_set_is_ready() -> None:
    """
    With no configured required dependency failures, readiness is READY.

    app/main.py is responsible for registering the actual production checks.
    """

    assert determine_readiness(
        ()
    ) is ReadinessStatus.READY


# =============================================================================
# Readiness — Healthy
# =============================================================================


def test_all_healthy_dependencies_are_ready() -> None:
    dependencies = (
        DependencyDiagnostic(
            name="parser",
            status=DependencyStatus.HEALTHY,
            required=True,
        ),
        DependencyDiagnostic(
            name="rules",
            status=DependencyStatus.HEALTHY,
            required=True,
        ),
        DependencyDiagnostic(
            name="llm",
            status=DependencyStatus.HEALTHY,
            required=True,
        ),
    )

    assert determine_readiness(
        dependencies
    ) is ReadinessStatus.READY


# =============================================================================
# Readiness — Required Failure
# =============================================================================


def test_required_unavailable_dependency_makes_service_not_ready() -> None:
    dependencies = (
        DependencyDiagnostic(
            name="parser",
            status=DependencyStatus.HEALTHY,
            required=True,
        ),
        DependencyDiagnostic(
            name="llm",
            status=DependencyStatus.UNAVAILABLE,
            required=True,
        ),
    )

    assert determine_readiness(
        dependencies
    ) is ReadinessStatus.NOT_READY


def test_required_unavailable_has_priority_over_degraded() -> None:
    """
    NOT_READY is more severe than DEGRADED.
    """

    dependencies = (
        DependencyDiagnostic(
            name="parser",
            status=DependencyStatus.DEGRADED,
            required=True,
        ),
        DependencyDiagnostic(
            name="llm",
            status=DependencyStatus.UNAVAILABLE,
            required=True,
        ),
    )

    assert determine_readiness(
        dependencies
    ) is ReadinessStatus.NOT_READY


# =============================================================================
# Readiness — Optional Failure
# =============================================================================


def test_optional_unavailable_dependency_does_not_make_service_not_ready() -> None:
    """
    Optional infrastructure such as tracing may be unavailable without
    blocking medical-review execution.
    """

    dependencies = (
        DependencyDiagnostic(
            name="parser",
            status=DependencyStatus.HEALTHY,
            required=True,
        ),
        DependencyDiagnostic(
            name="telemetry",
            status=DependencyStatus.UNAVAILABLE,
            required=False,
        ),
    )

    assert determine_readiness(
        dependencies
    ) is ReadinessStatus.READY


# =============================================================================
# Readiness — Degraded
# =============================================================================


def test_degraded_required_dependency_makes_service_degraded() -> None:
    dependencies = (
        DependencyDiagnostic(
            name="parser",
            status=DependencyStatus.DEGRADED,
            required=True,
        ),
        DependencyDiagnostic(
            name="rules",
            status=DependencyStatus.HEALTHY,
            required=True,
        ),
    )

    assert determine_readiness(
        dependencies
    ) is ReadinessStatus.DEGRADED


def test_degraded_optional_dependency_makes_service_degraded() -> None:
    """
    Current diagnostics policy exposes optional degraded capability even
    though the application remains usable.
    """

    dependencies = (
        DependencyDiagnostic(
            name="parser",
            status=DependencyStatus.HEALTHY,
            required=True,
        ),
        DependencyDiagnostic(
            name="telemetry",
            status=DependencyStatus.DEGRADED,
            required=False,
        ),
    )

    assert determine_readiness(
        dependencies
    ) is ReadinessStatus.DEGRADED


# =============================================================================
# Diagnostic Registry
# =============================================================================


@pytest.mark.asyncio
async def test_registry_returns_empty_tuple_when_no_checks_exist() -> None:
    registry = DiagnosticRegistry()

    result = await registry.run()

    assert result == ()


@pytest.mark.asyncio
async def test_registry_runs_all_checks() -> None:
    parser = FakeDiagnosticCheck(
        name="parser",
        dependency_status=DependencyStatus.HEALTHY,
    )

    rules = FakeDiagnosticCheck(
        name="rules",
        dependency_status=DependencyStatus.HEALTHY,
    )

    registry = DiagnosticRegistry(
        checks=(
            parser,
            rules,
        ),
    )

    result = await registry.run()

    assert len(result) == 2

    assert parser.calls == 1
    assert rules.calls == 1

    assert result[0].name == "parser"
    assert result[1].name == "rules"


@pytest.mark.asyncio
async def test_registry_preserves_check_order() -> None:
    """
    asyncio.gather preserves input ordering.

    Stable ordering makes diagnostics easier to inspect and test.
    """

    first = FakeDiagnosticCheck(
        name="parser",
        dependency_status=DependencyStatus.HEALTHY,
    )

    second = FakeDiagnosticCheck(
        name="llm",
        dependency_status=DependencyStatus.HEALTHY,
    )

    third = FakeDiagnosticCheck(
        name="rules",
        dependency_status=DependencyStatus.HEALTHY,
    )

    registry = DiagnosticRegistry(
        checks=(
            first,
            second,
            third,
        ),
    )

    result = await registry.run()

    assert tuple(
        dependency.name
        for dependency in result
    ) == (
        "parser",
        "llm",
        "rules",
    )


# =============================================================================
# Concurrent Execution
# =============================================================================


@pytest.mark.asyncio
async def test_registry_runs_independent_checks_concurrently() -> None:
    """
    Prove concurrency structurally rather than by measuring elapsed time.

    Each check waits until all three checks have started.

    Sequential execution would therefore time out.
    """

    started: set[str] = set()

    all_started = asyncio.Event()

    checks = tuple(
        CoordinatedDiagnosticCheck(
            name=name,
            started=started,
            all_started=all_started,
            expected_count=3,
        )
        for name in (
            "parser",
            "llm",
            "rules",
        )
    )

    registry = DiagnosticRegistry(
        checks=checks,
    )

    result = await registry.run()

    assert started == {
        "parser",
        "llm",
        "rules",
    }

    assert len(result) == 3

    assert all(
        dependency.status
        is DependencyStatus.HEALTHY
        for dependency in result
    )


# =============================================================================
# Failure Isolation
# =============================================================================


@pytest.mark.asyncio
async def test_one_failed_check_does_not_prevent_other_checks() -> None:
    parser = FakeDiagnosticCheck(
        name="parser",
        dependency_status=DependencyStatus.HEALTHY,
    )

    exploding = ExplodingDiagnosticCheck()

    rules = FakeDiagnosticCheck(
        name="rules",
        dependency_status=DependencyStatus.HEALTHY,
    )

    registry = DiagnosticRegistry(
        checks=(
            parser,
            exploding,
            rules,
        ),
    )

    result = await registry.run()

    assert len(result) == 3

    assert result[0].status is DependencyStatus.HEALTHY
    assert result[1].status is DependencyStatus.UNAVAILABLE
    assert result[2].status is DependencyStatus.HEALTHY

    assert parser.calls == 1
    assert rules.calls == 1


# =============================================================================
# Exception Sanitization
# =============================================================================


@pytest.mark.asyncio
async def test_failed_diagnostic_does_not_expose_raw_exception() -> None:
    """
    This is a security boundary.

    Provider exceptions may contain:

        API keys
        URLs
        account IDs
        provider payloads
        internal implementation details

    The public response must contain none of them.
    """

    registry = DiagnosticRegistry(
        checks=(
            ExplodingDiagnosticCheck(),
        ),
    )

    result = await registry.run()

    assert len(result) == 1

    dependency = result[0]

    assert dependency.name == "llm"
    assert dependency.status is DependencyStatus.UNAVAILABLE
    assert dependency.required is True

    assert dependency.detail == (
        "Dependency diagnostic failed."
    )

    serialized = dependency.model_dump_json()

    assert "sk-super-secret-key" not in serialized
    assert "api_key" not in serialized
    assert "authentication failed" not in serialized


@pytest.mark.asyncio
async def test_failed_unnamed_diagnostic_uses_safe_class_name() -> None:
    registry = DiagnosticRegistry(
        checks=(
            UnnamedExplodingDiagnosticCheck(),
        ),
    )

    result = await registry.run()

    dependency = result[0]

    assert dependency.name == (
        "UnnamedExplodingDiagnosticCheck"
    )

    serialized = dependency.model_dump_json()

    assert "database_password" not in serialized
    assert "super-secret" not in serialized


# =============================================================================
# Diagnostics Endpoint
# =============================================================================


@pytest.mark.asyncio
async def test_diagnostics_returns_ready_when_all_checks_healthy() -> None:
    registry = DiagnosticRegistry(
        checks=(
            FakeDiagnosticCheck(
                name="parser",
                dependency_status=DependencyStatus.HEALTHY,
            ),
            FakeDiagnosticCheck(
                name="rules",
                dependency_status=DependencyStatus.HEALTHY,
            ),
        ),
    )

    result = await diagnostics(
        registry=registry,
    )

    assert isinstance(
        result,
        DiagnosticsResponse,
    )

    assert result.status is ReadinessStatus.READY

    assert len(
        result.dependencies
    ) == 2


@pytest.mark.asyncio
async def test_diagnostics_returns_not_ready_for_required_failure() -> None:
    registry = DiagnosticRegistry(
        checks=(
            FakeDiagnosticCheck(
                name="parser",
                dependency_status=DependencyStatus.HEALTHY,
            ),
            FakeDiagnosticCheck(
                name="llm",
                dependency_status=DependencyStatus.UNAVAILABLE,
                required=True,
                detail="LLM client unavailable.",
            ),
        ),
    )

    result = await diagnostics(
        registry=registry,
    )

    assert result.status is ReadinessStatus.NOT_READY

    assert result.dependencies[1].name == "llm"

    assert (
        result.dependencies[1].status
        is DependencyStatus.UNAVAILABLE
    )


@pytest.mark.asyncio
async def test_diagnostics_converts_unexpected_check_failure_to_not_ready() -> None:
    registry = DiagnosticRegistry(
        checks=(
            ExplodingDiagnosticCheck(),
        ),
    )

    result = await diagnostics(
        registry=registry,
    )

    assert result.status is ReadinessStatus.NOT_READY

    assert len(
        result.dependencies
    ) == 1

    assert (
        result.dependencies[0].status
        is DependencyStatus.UNAVAILABLE
    )


# =============================================================================
# Serialization Contract
# =============================================================================


@pytest.mark.asyncio
async def test_diagnostics_serializes_expected_public_shape() -> None:
    registry = DiagnosticRegistry(
        checks=(
            FakeDiagnosticCheck(
                name="parser",
                dependency_status=DependencyStatus.HEALTHY,
                required=True,
                detail="PyMuPDF parser configured.",
            ),
            FakeDiagnosticCheck(
                name="telemetry",
                dependency_status=DependencyStatus.UNAVAILABLE,
                required=False,
                detail="Telemetry unavailable.",
            ),
        ),
    )

    response = await diagnostics(
        registry=registry,
    )

    payload = response.model_dump(
        mode="json"
    )

    assert payload == {
        "status": "READY",
        "dependencies": [
            {
                "name": "parser",
                "status": "HEALTHY",
                "required": True,
                "detail": "PyMuPDF parser configured.",
            },
            {
                "name": "telemetry",
                "status": "UNAVAILABLE",
                "required": False,
                "detail": "Telemetry unavailable.",
            },
        ],
    }