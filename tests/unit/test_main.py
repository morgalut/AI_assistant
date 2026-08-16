"""
Tests for the FastAPI composition root.

These tests verify application assembly only.

They deliberately do not execute medical review cases.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import (
    APP_TITLE,
    APP_VERSION,
    ApplicationContainer,
    app,
    build_container,
    create_app,
)


def test_global_app_exists() -> None:
    assert isinstance(
        app,
        FastAPI,
    )


def test_create_app_returns_fastapi() -> None:
    application = create_app()

    assert isinstance(
        application,
        FastAPI,
    )


def test_application_metadata() -> None:
    application = create_app()

    assert application.title == APP_TITLE
    assert application.version == APP_VERSION


def test_create_app_returns_new_instance() -> None:
    first = create_app()
    second = create_app()

    assert first is not second


def test_container_can_be_built() -> None:
    container = build_container()

    assert isinstance(
        container,
        ApplicationContainer,
    )


def test_container_has_diagnostic_registry() -> None:
    container = build_container()

    assert (
        container.diagnostic_registry
        is not None
    )


def test_expected_routes_are_registered() -> None:
    application = create_app()

    paths = set(
        application.openapi()["paths"]
    )

    assert "/api/v1/cases/{case_id}/review" in paths
    assert "/api/v1/runs/{run_id}" in paths
    assert "/api/v1/runs/{run_id}/events" in paths
    assert "/api/v1/diagnostics" in paths


def test_openapi_is_available() -> None:
    application = create_app()

    schema = application.openapi()

    assert schema["info"]["title"] == APP_TITLE
    assert schema["info"]["version"] == APP_VERSION


def test_lifespan_installs_container() -> None:
    application = create_app()

    with TestClient(
        application
    ) as client:
        assert hasattr(
            client.app.state,
            "container",
        )

        assert isinstance(
            client.app.state.container,
            ApplicationContainer,
        )


def test_health_is_reachable() -> None:
    application = create_app()

    with TestClient(
        application
    ) as client:
        response = client.get(
            "/health"
        )

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
    }


def test_openapi_endpoint_is_reachable() -> None:
    application = create_app()

    with TestClient(
        application
    ) as client:
        response = client.get(
            "/openapi.json"
        )

    assert response.status_code == 200

    payload = response.json()

    assert payload["info"]["title"] == APP_TITLE
    assert payload["info"]["version"] == APP_VERSION

def test_container_has_run_store() -> None:
    container = build_container()

    assert container.run_store is not None


def test_runs_dependency_is_wired_and_unknown_run_returns_404() -> None:
    """The /runs API must not fall through to the placeholder dependency."""

    application = create_app()

    with TestClient(application) as client:
        response = client.get(
            "/api/v1/runs/does-not-exist"
        )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "RUN_NOT_FOUND"
