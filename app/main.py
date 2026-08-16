"""
FastAPI composition root for the AI Medical Case Review service.

This module owns construction of concrete runtime dependencies.

Architecture:

    .env
      │
      ▼
    ApplicationSettings
      │
      ├──────────────────────────────┐
      │                              │
      ▼                              ▼
    LLMProviderConfig             RuleConfig
      │                              │
      ▼                              ▼
    LLMClient                    CaseEvaluator
      │
      ├───────────────┐
      ▼               ▼
    LLMDocument     LLMReason
    Extractor       Generator
      │               │
      │               ▼
      │          ReasonBuilder
      │               │
      └───────┬───────┘
              │
              ▼
          ReviewCase
              │
              ▼
    POST /api/v1/cases/{id}/review


Important architectural rule:

    main.py may compose components.

It must NOT:

- parse PDFs itself;
- call OpenAI directly for business operations;
- evaluate C1-C4;
- create medical thresholds;
- modify decisions;
- perform extraction;
- build API response facts.

The application layer receives already-constructed dependencies.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
from typing import AsyncIterator

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    status,
)

from app.api.cases import (
    get_review_case,
    router as cases_router,
)
from app.api.diagnostics import (
    DependencyDiagnostic,
    DependencyStatus,
    DiagnosticRegistry,
    router as diagnostics_router,
)
from app.api.runs import (
    RunStore,
    get_run_store,
    router as runs_router,
)

from app.application.build_reason import ReasonBuilder
from app.application.evaluate_case import CaseEvaluator
from app.application.review_case import ReviewCase

from app.config import (
    ApplicationSettings,
    get_settings,
)

from app.consistency.checker import ConsistencyChecker

from app.extraction.assembler import ClinicalFactsAssembler
from app.extraction.llm_extractor import LLMDocumentExtractor

from app.infrastructure.llm.provider import (
    LLMProvider,
    LLMProviderConfig,
    create_llm_client,
)
from app.infrastructure.observability.tracing import (
    InMemoryTracer,
    Tracer,
)
from app.infrastructure.runs.memory import InMemoryRunStore
from app.infrastructure.pdf.pymupdf import PyMuPDFParser

from app.parsing.quality import ParsingQualityEvaluator

from app.reasoning.llm_reason import LLMReasonGenerator

from app.rules.config import (
    RuleConfig,
    load_rule_config,
)


# =============================================================================
# Logging
# =============================================================================


logger = logging.getLogger(
    "medical_review"
)


# =============================================================================
# Application Metadata
# =============================================================================


APP_TITLE = "AI Medical Case Review"

APP_DESCRIPTION = (
    "Deterministic Prior Authorization review service with "
    "traceable document extraction, evidence construction, "
    "rule evaluation, and controlled reason generation."
)

APP_VERSION = "0.1.0"


# =============================================================================
# Runtime Container
# =============================================================================


@dataclass(
    frozen=True,
    slots=True,
)
class ApplicationContainer:
    """
    Process-wide runtime dependency container.

    review_case may be None when the LLM provider has not been configured.

    This is intentional.

    It allows:

        GET /health

    and:

        GET /api/v1/diagnostics

    to remain available even when the external LLM configuration is missing.

    A medical review request, however, requires review_case to be available.
    """

    settings: ApplicationSettings

    diagnostic_registry: DiagnosticRegistry

    tracer: Tracer

    rule_config: RuleConfig

    run_store: InMemoryRunStore

    review_case: ReviewCase | None


# =============================================================================
# Diagnostics
# =============================================================================


async def check_application_runtime() -> DependencyDiagnostic:
    """
    Verify that the local Python application process initialized.

    No external dependency is contacted.
    """

    return DependencyDiagnostic(
        name="application",
        status=DependencyStatus.HEALTHY,
        required=True,
        detail="Application runtime initialized.",
    )


async def check_api_routes() -> DependencyDiagnostic:
    """
    Report successful API composition.

    Endpoint behavior remains covered separately by API tests.
    """

    return DependencyDiagnostic(
        name="api",
        status=DependencyStatus.HEALTHY,
        required=True,
        detail="API routers configured.",
    )


def build_diagnostic_registry() -> DiagnosticRegistry:
    """
    Construct the diagnostic registry.

    External-service diagnostics can be added later without moving that logic
    into the health endpoint.
    """

    return DiagnosticRegistry(
        checks=(
            check_application_runtime,
            check_api_routes,
        ),
    )


# =============================================================================
# Review Pipeline Construction
# =============================================================================


def build_review_case(
    *,
    settings: ApplicationSettings,
    rule_config: RuleConfig,
    tracer: Tracer,
    run_store: InMemoryRunStore,
) -> ReviewCase | None:
    """
    Construct the complete Prior Authorization review pipeline.

    Returns None when OpenAI is intentionally not configured.

    Construction flow:

        ApplicationSettings
                │
                ▼
        LLMProviderConfig
                │
                ▼
        create_llm_client()
                │
                ▼
             LLMClient
             /       \\
            /         \\
           ▼           ▼
    LLMDocument    LLMReason
     Extractor     Generator
                       │
                       ▼
                  ReasonBuilder

        PyMuPDFParser
        ParsingQualityEvaluator
        ConsistencyChecker
        ClinicalFactsAssembler
        CaseEvaluator
        InMemoryTracer
                │
                ▼
            ReviewCase

    The LLM client is created ONCE and shared.

    Individual extraction calls still use their own LLMRequest objects.
    """

    # -------------------------------------------------------------------------
    # LLM availability
    # -------------------------------------------------------------------------

    if not settings.openai_configured:
        logger.warning(
            "OPENAI_API_KEY is not configured. "
            "Case-review endpoint will be unavailable."
        )

        return None

    if settings.openai_api_key is None:
        # Defensive guard for static type narrowing.
        return None

    # -------------------------------------------------------------------------
    # Provider-independent LLM client
    # -------------------------------------------------------------------------

    provider_config = LLMProviderConfig(
        provider=LLMProvider.OPENAI,
        api_key=settings.openai_api_key,
        timeout_seconds=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
    )

    llm_client = create_llm_client(
        provider_config
    )

    # -------------------------------------------------------------------------
    # Structured document extraction
    # -------------------------------------------------------------------------

    extractor = LLMDocumentExtractor(
        llm_client,
        model=settings.openai_model,
    )

    # -------------------------------------------------------------------------
    # Controlled reason generation
    # -------------------------------------------------------------------------

    reason_generator = LLMReasonGenerator(
        llm_client,
        model=settings.openai_model,
    )

    reason_builder = ReasonBuilder(
        generator=reason_generator,
    )

    # -------------------------------------------------------------------------
    # Deterministic infrastructure/application services
    # -------------------------------------------------------------------------

    parser = PyMuPDFParser()

    parsing_quality = ParsingQualityEvaluator()

    consistency_checker = ConsistencyChecker(
        config=rule_config.consistency,
    )

    assembler = ClinicalFactsAssembler()

    evaluator = CaseEvaluator(
        rule_config=rule_config,
    )

    # -------------------------------------------------------------------------
    # Application orchestrator
    # -------------------------------------------------------------------------

    return ReviewCase(
        parser=parser,
        parsing_quality=parsing_quality,
        extractor=extractor,
        consistency_checker=consistency_checker,
        assembler=assembler,
        evaluator=evaluator,
        reason_builder=reason_builder,
        tracer=tracer,
        run_recorder=run_store,
    )


# =============================================================================
# Container Factory
# =============================================================================


def build_container() -> ApplicationContainer:
    """
    Construct all process-wide dependencies.

    This is the application's composition root.

    Construction order:

        environment
            ↓
        settings
            ↓
        deterministic rules
            ↓
        tracing
            ↓
        LLM/provider infrastructure
            ↓
        application services
            ↓
        ReviewCase
    """

    settings = get_settings()

    # -------------------------------------------------------------------------
    # Deterministic medical policy
    # -------------------------------------------------------------------------

    rule_config = load_rule_config(
        settings.rule_config_path
    )

    # -------------------------------------------------------------------------
    # Tracing
    # -------------------------------------------------------------------------

    tracer = InMemoryTracer()

    # -------------------------------------------------------------------------
    # Operational run state
    # -------------------------------------------------------------------------

    run_store = InMemoryRunStore()

    # -------------------------------------------------------------------------
    # Main review orchestrator
    # -------------------------------------------------------------------------

    review_case = build_review_case(
        settings=settings,
        rule_config=rule_config,
        tracer=tracer,
        run_store=run_store,
    )

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    diagnostic_registry = (
        build_diagnostic_registry()
    )

    return ApplicationContainer(
        settings=settings,
        diagnostic_registry=diagnostic_registry,
        tracer=tracer,
        rule_config=rule_config,
        run_store=run_store,
        review_case=review_case,
    )


# =============================================================================
# FastAPI Dependency Resolution
# =============================================================================


def resolve_review_case(
    request: Request,
) -> ReviewCase:
    """
    Resolve ReviewCase from the FastAPI application container.

    This function is installed as the implementation for:

        app.api.cases.get_review_case

    API modules therefore remain independent of concrete:

        OpenAI
        PyMuPDF
        rule configuration
        tracing

    If the LLM is not configured, return a service-unavailable response
    instead of crashing FastAPI with an unhandled RuntimeError.
    """

    container = getattr(
        request.app.state,
        "container",
        None,
    )

    if container is None:
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail={
                "code": "APPLICATION_NOT_READY",
                "message": (
                    "Application dependencies have not been initialized."
                ),
            },
        )

    if not isinstance(
        container,
        ApplicationContainer,
    ):
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail={
                "code": "APPLICATION_CONTAINER_INVALID",
                "message": (
                    "Application dependency container is unavailable."
                ),
            },
        )

    if container.review_case is None:
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail={
                "code": "LLM_NOT_CONFIGURED",
                "message": (
                    "Case review is unavailable because the "
                    "LLM provider is not configured."
                ),
            },
        )

    return container.review_case


def resolve_run_store(
    request: Request,
) -> RunStore:
    """Resolve the process-wide operational RunStore.

    The API receives only the read-side RunStore contract. ReviewCase receives
    the same concrete object through its write-side RunRecorder contract.
    """

    container = getattr(
        request.app.state,
        "container",
        None,
    )

    if not isinstance(container, ApplicationContainer):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "APPLICATION_NOT_READY",
                "message": "Application dependencies have not been initialized.",
            },
        )

    return container.run_store


# =============================================================================
# Lifespan
# =============================================================================


@asynccontextmanager
async def lifespan(
    application: FastAPI,
) -> AsyncIterator[None]:
    """
    Initialize process-wide dependencies.

    Important:

    No medical document is processed during startup.
    """

    logger.info(
        "Starting %s version %s",
        APP_TITLE,
        APP_VERSION,
    )

    container = build_container()

    application.state.container = container

    logger.info(
        "Application container initialized. "
        "OpenAI configured=%s",
        container.settings.openai_configured,
    )

    try:
        yield

    finally:
        logger.info(
            "Stopping %s version %s",
            APP_TITLE,
            APP_VERSION,
        )


# =============================================================================
# Liveness
# =============================================================================


def register_liveness_endpoint(
    application: FastAPI,
) -> None:
    """
    Register the lightweight process liveness endpoint.

    /health does not call:

        OpenAI
        PDF parser
        rule engine
        ReviewCase

    External-service failures therefore do not incorrectly mark the HTTP
    process itself as dead.
    """

    @application.get(
        "/health",
        tags=["health"],
        summary="Application liveness check",
        response_model=dict[str, str],
    )
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
        }


# =============================================================================
# Router Registration
# =============================================================================


def register_routers(
    application: FastAPI,
) -> None:
    """
    Register application HTTP routers.
    """

    application.include_router(
        cases_router
    )

    application.include_router(
        runs_router
    )

    application.include_router(
        diagnostics_router
    )


# =============================================================================
# Application Factory
# =============================================================================


def create_app() -> FastAPI:
    """
    Create one isolated FastAPI application.

    Tests may call this repeatedly without sharing FastAPI application state.
    """

    application = FastAPI(
        title=APP_TITLE,
        description=APP_DESCRIPTION,
        version=APP_VERSION,
        lifespan=lifespan,
    )

    # -------------------------------------------------------------------------
    # Liveness
    # -------------------------------------------------------------------------

    register_liveness_endpoint(
        application
    )

    # -------------------------------------------------------------------------
    # API
    # -------------------------------------------------------------------------

    register_routers(
        application
    )

    # -------------------------------------------------------------------------
    # Application dependency injection
    # -------------------------------------------------------------------------

    application.dependency_overrides[
        get_review_case
    ] = resolve_review_case

    application.dependency_overrides[
        get_run_store
    ] = resolve_run_store

    return application


# =============================================================================
# ASGI Application
# =============================================================================


app = create_app()