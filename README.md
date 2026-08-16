# AI Medical Case Review

Production-oriented Prior Authorization review service for processing
medical case packets, extracting structured clinical facts, validating
cross-document consistency, evaluating deterministic authorization
criteria, and producing an auditable recommendation.

> **Decision boundary:** the LLM does not make the authorization
> decision.\
> `APPROVE` / `MANUAL_REVIEW` is produced by deterministic application
> rules.

------------------------------------------------------------------------

## Overview

The service processes a Prior Authorization case containing multiple
medical documents:

``` text
Prior Authorization Request
Clinical Notes / H&P
CT Chest Report
Laboratory Results
Pulmonary Function Tests
```

and transforms them through a controlled pipeline:

``` text
                         Medical Documents
                                │
                                ▼
                        ┌───────────────┐
                        │ PDF Parsing   │
                        └───────┬───────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │ Parsing Quality     │
                     │ Validation          │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ Structured          │
                     │ LLM Extraction      │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ Extraction Schema   │
                     │ Validation          │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ Cross-Document      │
                     │ Consistency         │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ ClinicalFacts       │
                     │ Assembly            │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ Evidence            │
                     │ Construction        │
                     └─────────┬───────────┘
                               │
                               ▼
                  ┌────────────────────────────┐
                  │ Deterministic Rule Engine  │
                  │                            │
                  │ C1  C2  C3  C4             │
                  └────────────┬───────────────┘
                               │
                               ▼
                     APPROVE / MANUAL_REVIEW
                               │
                               ▼
                     ┌─────────────────────┐
                     │ Controlled Reason   │
                     │ Generation          │
                     └─────────┬───────────┘
                               │
                               ▼
                          API Response
```

------------------------------------------------------------------------

## Core Design Principles

### Deterministic authorization

The central system invariant is:

``` text
same validated facts
+ same consistency result
+ same rule configuration
=
same authorization decision
```

LLM output is never authoritative for the final authorization status.

### Separation of responsibilities

Each stage owns one responsibility:

  Layer         Responsibility
  ------------- -------------------------------------------------------
  Parser        Extract text from source documents
  Quality       Determine whether parsed content is usable
  Extraction    Convert document text into typed document-local facts
  Consistency   Detect cross-document conflicts
  Assembly      Produce canonical `ClinicalFacts`
  Evidence      Attach facts to source provenance
  Rules         Evaluate deterministic C1-C4 criteria
  Decision      Produce `APPROVE` or `MANUAL_REVIEW`
  Reasoning     Explain an already-fixed decision
  API           Validate HTTP input and map output
  Composition   Construct concrete runtime dependencies

### Fail-safe behavior

The system must never convert technical uncertainty into an automatic
medical approval.

Examples:

``` text
Parser failure
    → technical/application failure

Invalid extraction
    → technical/application failure

Missing required clinical evidence
    → MANUAL_REVIEW

Material document conflict
    → MANUAL_REVIEW

Failed deterministic criterion
    → MANUAL_REVIEW

All required criteria PASS
    + no material conflict
    → APPROVE
```

There is no automatic `DENY` state in the current workflow.

------------------------------------------------------------------------

# Architecture

## Dependency Direction

``` text
┌───────────────────────────────┐
│             API               │
│ cases / runs / diagnostics    │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│         Application           │
│ ReviewCase / EvaluateCase     │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│            Domain             │
│ facts / evidence / decisions  │
│ criteria / consistency        │
└───────────────────────────────┘

Infrastructure
    │
    └── implements application/domain ports
```

Business logic does not depend on FastAPI or an LLM provider.

------------------------------------------------------------------------

## Review Pipeline

The application orchestration is intentionally linear:

``` text
ReviewCaseRequest
       │
       ▼
_parse_documents()
       │
       ▼
_validate_parsing_quality()
       │
       ▼
_extract_documents()
       │
       ▼
_check_consistency()
       │
       ▼
_assemble_facts()
       │
       ▼
_build_fact_sources()
       │
       ▼
_build_evidence()
       │
       ▼
_evaluate()
       │
       ▼
_build_reason()
       │
       ▼
ReviewCaseResult
```

A critical invariant is:

``` text
EVALUATION
    ↓
REASON GENERATION
```

Never:

``` text
REASON GENERATION
    ↓
DECISION
```

The explanation layer consumes the decision; it does not make it.

------------------------------------------------------------------------

# Deterministic Criteria

The current rule engine evaluates four criteria.

## C1 --- Suspicious Pulmonary Nodule

Uses validated evidence such as:

``` text
Lung-RADS
morphology
SUVmax
FDG avidity
```

Possible result:

``` text
PASS
FAIL
UNKNOWN
```

------------------------------------------------------------------------

## C2 --- Tissue Sampling Recommendation

Checks whether the documentation explicitly supports:

``` text
tissue sampling
or
biopsy
```

Suspicious imaging alone does not automatically satisfy C2.

------------------------------------------------------------------------

## C3 --- Procedure Alignment

Evaluates whether:

``` text
requested procedure
+
CPT codes
+
documented clinical rationale
```

align with the configured procedure policy.

------------------------------------------------------------------------

## C4 --- Pre-Procedure Suitability

Evaluates validated:

``` text
Pulmonary Function
├── FEV1
├── DLCO
└── documented tolerance

Coagulation
├── PT
├── INR
└── PTT
```

Thresholds belong to deterministic configuration, not prompts or API
response mappers.

------------------------------------------------------------------------

# Decision Policy

Final decision precedence:

``` text
1. Material consistency conflict
       → MANUAL_REVIEW

2. Any criterion FAIL
       → MANUAL_REVIEW

3. Any criterion UNKNOWN
       → MANUAL_REVIEW

4. C1-C4 all PASS
   + no material conflict
       → APPROVE
```

This logic is contained in the deterministic rule layer.

------------------------------------------------------------------------

# LLM Boundary

The LLM is intended for constrained tasks such as:

``` text
document text
      ↓
structured extraction
      ↓
Pydantic validation
```

and, where configured:

``` text
authoritative deterministic decision
      ↓
controlled explanation generation
```

The LLM must not:

``` text
change APPROVE → MANUAL_REVIEW
change MANUAL_REVIEW → APPROVE

invent missing evidence

create undocumented clinical facts

replace deterministic C1-C4 evaluation

silently resolve material identity conflicts
```

Provider-specific code must remain behind an abstraction rather than
being embedded in API endpoints or domain rules.

------------------------------------------------------------------------

# Repository Structure

High-level structure:

``` text
medical-review/
│
├── app/
│   ├── api/
│   │   ├── cases.py
│   │   ├── runs.py
│   │   └── diagnostics.py
│   │
│   ├── application/
│   │   ├── review_case.py
│   │   ├── evaluate_case.py
│   │   └── build_evidence.py
│   │
│   ├── domain/
│   │   ├── case.py
│   │   ├── criteria.py
│   │   ├── decisions.py
│   │   ├── evidence.py
│   │   └── facts.py
│   │
│   ├── extraction/
│   │   ├── base.py
│   │   ├── assembler.py
│   │   ├── llm_extractor.py
│   │   ├── prompts/
│   │   └── schemas/
│   │
│   ├── reasoning/
│   │   └── base.py
│   │
│   ├── rules/
│   │   ├── approval.py
│   │   ├── coagulation.py
│   │   └── config.py
│   │
│   ├── config.py
│   └── main.py
│
├── config/
│   └── rules.yaml
│
├── tests/
│   ├── unit/
│   │   ├── api/
│   │   └── application/
│   │
│   └── e2e/
│       └── test_golden_case.py
│
├── .env.example
├── Dockerfile
├── pyproject.toml
└── README.md
```

The exact tree may evolve as runtime integrations are completed.

------------------------------------------------------------------------

# Requirements

Recommended development environment:

``` text
Python 3.12+
uv
```

Verify:

``` bash
python3 --version
uv --version
```

------------------------------------------------------------------------

# Installation

## 1. Enter the repository

``` bash
cd medical-review
```

## 2. Create the project environment

``` bash
uv venv
```

## 3. Install dependencies

``` bash
uv sync --extra dev
```

If the project uses the editable extras workflow:

``` bash
uv pip install -e ".[dev]"
```

Use `uv run` for project commands to ensure execution happens inside the
project environment.

------------------------------------------------------------------------

# Environment Configuration

Create the local environment file:

``` bash
cp .env.example .env
```

Then edit:

``` bash
nano .env
```

Example configuration:

``` env
ENVIRONMENT=development

OPENAI_API_KEY=
OPENAI_MODEL=

OPENAI_TIMEOUT_SECONDS=60

RULE_CONFIG_PATH=config/rules.yaml
```

## Secrets

Never commit:

``` text
.env
API keys
tokens
credentials
medical production data
```

`.env.example` must contain configuration names and safe example values
only.

------------------------------------------------------------------------

# Configuration Verification

Verify settings independently before starting the API:

``` bash
uv run python - <<'PY'
from app.config import get_settings

settings = get_settings()

print("Environment:", settings.environment)
print("OpenAI configured:", settings.openai_configured)
print("Model:", settings.openai_model)
print("Timeout:", settings.openai_timeout_seconds)
print("Rules:", settings.rule_config_path)
PY
```

A configured runtime should report:

``` text
OpenAI configured: True
```

when the LLM integration requires OpenAI and a valid key has been
supplied.

------------------------------------------------------------------------

# Development Environment

Avoid mixing unrelated virtual environments with the project `.venv`.

If the terminal shows an older environment:

``` text
(env)
```

deactivate it:

``` bash
deactivate
```

Then use:

``` bash
uv run python --version
```

Check which interpreter `uv` is using:

``` bash
uv run which python
```

The expected interpreter should belong to:

``` text
medical-review/.venv/
```

------------------------------------------------------------------------

# Static Compilation Check

Compile the application:

``` bash
uv run python -m compileall app
```

Check only the composition root:

``` bash
uv run python -m py_compile app/main.py
```

No output indicates successful compilation.

------------------------------------------------------------------------

# Running the Service

## Development

``` bash
uv run uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --reload
```

## Standard runtime

``` bash
uv run uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8000
```

The API listens on:

``` text
http://localhost:8000
```

------------------------------------------------------------------------

# Health and Diagnostics

## Liveness

``` http
GET /health
```

Test:

``` bash
curl -s http://localhost:8000/health
```

Expected:

``` json
{
  "status": "ok"
}
```

`/health` is deliberately lightweight.

It verifies that the HTTP process can respond. It must not process PDFs,
evaluate medical criteria, or depend on external LLM availability.

------------------------------------------------------------------------

## Dependency Diagnostics

``` http
GET /api/v1/diagnostics
```

Test:

``` bash
curl -s http://localhost:8000/api/v1/diagnostics
```

Diagnostics and liveness are deliberately separate:

``` text
GET /health
    │
    └── Is this process alive?


GET /api/v1/diagnostics
    │
    └── What is the state of configured runtime dependencies?
```

------------------------------------------------------------------------

# API

Base API namespace:

``` text
/api/v1
```

## Endpoints

  Method   Endpoint                           Purpose
  -------- ---------------------------------- ---------------------
  `GET`    `/health`                          Process liveness
  `POST`   `/api/v1/cases/{case_id}/review`   Execute case review
  `GET`    `/api/v1/runs/{run_id}`            Inspect a run
  `GET`    `/api/v1/runs/{run_id}/events`     Inspect run events
  `GET`    `/api/v1/diagnostics`              Runtime diagnostics

------------------------------------------------------------------------

# API Documentation

Swagger UI:

``` text
http://localhost:8000/docs
```

ReDoc:

``` text
http://localhost:8000/redoc
```

OpenAPI schema:

``` text
http://localhost:8000/openapi.json
```

Verify OpenAPI from the command line:

``` bash
curl -s http://localhost:8000/openapi.json
```

------------------------------------------------------------------------

# Review API

Primary endpoint:

``` http
POST /api/v1/cases/{case_id}/review
```

Conceptual execution:

``` text
HTTP Request
      │
      ▼
app/api/cases.py
      │
      ▼
ReviewCase
      │
      ├── Parse
      ├── Quality
      ├── Extract
      ├── Consistency
      ├── Assemble
      ├── Evidence
      ├── Evaluate
      └── Reason
      │
      ▼
CaseReviewResponseMapper
      │
      ▼
HTTP Response
```

The API layer maps domain/application results. It must not create new
clinical facts or medical thresholds.

------------------------------------------------------------------------

## Golden Case API Request

With the API running on port `8000`, execute the complete five-document
golden case:

``` sh
curl -sS -X POST \
  http://127.0.0.1:8000/api/v1/cases/PA-2025-847291/review \
  -H 'Content-Type: application/json' \
  -d '{
    "documents": [
      {
        "document_id": "01_Prior_Auth_Request_Form",
        "document_type": "PRIOR_AUTH",
        "path": "data/input/golden_case/01_Prior_Auth_Request_Form.pdf"
      },
      {
        "document_id": "02_Clinical_Notes_H_and_P",
        "document_type": "CLINICAL_NOTES",
        "path": "data/input/golden_case/02_Clinical_Notes_H_and_P.pdf"
      },
      {
        "document_id": "03_CT_Chest_Report",
        "document_type": "CT_CHEST",
        "path": "data/input/golden_case/03_CT_Chest_Report.pdf"
      },
      {
        "document_id": "04_Laboratory_Results",
        "document_type": "LAB_RESULTS",
        "path": "data/input/golden_case/04_Laboratory_Results.pdf"
      },
      {
        "document_id": "05_Pulmonary_Function_Tests",
        "document_type": "PFT",
        "path": "data/input/golden_case/05_Pulmonary_Function_Tests.pdf"
      }
    ]
  }' | python -m json.tool
```

This sends the five golden-case PDFs through the real review endpoint
and pretty-prints the JSON response.

------------------------------------------------------------------------

# Public Response Contract

Target response structure:

``` json
{
  "case_id": "PA-2025-847291",
  "patient": {
    "name": "Margaret A. Johnson",
    "date_of_birth": "1952-03-15",
    "mrn": "847291"
  },
  "request": {
    "procedure": "Robotic-Assisted Transbronchial Lung Biopsy",
    "cpt_codes": [
      "31629",
      "31632",
      "77012"
    ],
    "requested_date": "2025-12-10"
  },
  "clinical_summary": {
    "finding": "Suspicious right upper lobe pulmonary nodule",
    "nodule_size": "18 x 15 mm",
    "lung_rads": "4B",
    "suv_max": 4.2,
    "fev1_percent": 62,
    "dlco_percent": 58,
    "coagulation_status": "Normal"
  },
  "recommendation": {
    "status": "APPROVE",
    "reason": "The clinical findings support tissue diagnosis, and the requested procedure is appropriate based on the lesion location and the patient's pulmonary condition."
  }
}
```

The final shape is produced at the API boundary from validated internal
application results.

------------------------------------------------------------------------

# How to Receive the Recommendation

The recommendation is returned by the main review endpoint after the
complete case packet has passed through parsing, structured extraction,
cross-document consistency checks, evidence construction, and
deterministic C1-C4 evaluation.

Start the API and submit the case using:

``` bash
curl -sS -X POST \
  http://127.0.0.1:8000/api/v1/cases/PA-2025-847291/review \
  -H 'Content-Type: application/json' \
  -d '{
    "documents": [
      {
        "document_id": "01_Prior_Auth_Request_Form",
        "document_type": "PRIOR_AUTH",
        "path": "data/input/golden_case/01_Prior_Auth_Request_Form.pdf"
      },
      {
        "document_id": "02_Clinical_Notes_H_and_P",
        "document_type": "CLINICAL_NOTES",
        "path": "data/input/golden_case/02_Clinical_Notes_H_and_P.pdf"
      },
      {
        "document_id": "03_CT_Chest_Report",
        "document_type": "CT_CHEST",
        "path": "data/input/golden_case/03_CT_Chest_Report.pdf"
      },
      {
        "document_id": "04_Laboratory_Results",
        "document_type": "LAB_RESULTS",
        "path": "data/input/golden_case/04_Laboratory_Results.pdf"
      },
      {
        "document_id": "05_Pulmonary_Function_Tests",
        "document_type": "PFT",
        "path": "data/input/golden_case/05_Pulmonary_Function_Tests.pdf"
      }
    ]
  }' | python -m json.tool
```

The result is available in the `recommendation` object:

``` json
{
  "recommendation": {
    "status": "APPROVE",
    "reason": "The clinical findings support tissue diagnosis, and the requested procedure is appropriate based on the lesion location and the patient's pulmonary condition."
  }
}
```

`status` is produced by deterministic application rules and is currently
either `APPROVE` or `MANUAL_REVIEW`. The LLM may extract structured
facts and generate the controlled explanation, but it cannot change the
final recommendation. A material cross-document conflict, failed
criterion, or unresolved required criterion results in `MANUAL_REVIEW`;
all C1-C4 criteria must pass with no material conflict for `APPROVE`.

------------------------------------------------------------------------

# Known Limitations and Future Improvements

This implementation is intentionally scoped as a focused Prior
Authorization review system rather than a complete production clinical
platform.

-   **PDF extraction is primarily text-based.** The current parser is
    best suited to digitally generated PDFs. Scanned documents,
    handwriting, complex tables, unusual layouts, or low-quality images
    may require OCR or vision-based extraction. With more time, a
    fallback OCR/vision pipeline with extraction-quality scoring would
    improve document coverage.
-   **Structured extraction still depends partly on an LLM.** Critical
    fields such as an explicitly labeled DOB now have deterministic
    reconciliation, but other clinical fields may still be missed or
    interpreted incorrectly. More deterministic validators, field-level
    confidence, provenance, and document-specific extraction rules could
    reduce this risk.
-   **The supported document set is limited.** The current workflow is
    designed around Prior Authorization, Clinical Notes/H&P, CT Chest,
    Laboratory Results, and PFT documents. A production system should
    support additional document types through versioned extraction
    schemas and document-specific adapters.
-   **Clinical policy is intentionally narrow.** The deterministic
    engine evaluates the configured C1-C4 criteria for the current use
    case. It is not a general medical decision engine. Additional
    procedures and policies would require separately validated and
    versioned rule configurations.
-   **The decision space contains only `APPROVE` and `MANUAL_REVIEW`.**
    The system intentionally does not automatically deny a case. Cases
    with missing evidence, failed criteria, unknown criteria, or
    material conflicts are routed to manual review.
-   **Cross-document identity handling is conservative.** Material
    patient-identity disagreements prevent automatic approval. More time
    could be used to add richer identity provenance, confidence scoring,
    and an auditable reconciliation workflow without weakening this
    safety boundary.
-   **Real-provider behavior requires broader E2E validation.** Unit and
    component tests protect individual layers, but production readiness
    requires repeated golden-case and adversarial E2E testing with real
    PDFs and the configured LLM provider.
-   **Observability can be expanded.** The system already distinguishes
    `case_id`, `run_id`, and `trace_id`, but production deployment would
    benefit from distributed tracing, latency/token metrics, structured
    stage-level error analytics, and privacy-aware dashboards.
-   **Security and compliance require deployment-specific work.** A real
    PHI environment would require organization-approved authentication
    and authorization, encryption, secret management, audit retention,
    PHI-safe logging, access controls, and the applicable compliance
    review.
-   **Performance has not been the primary optimization target.** PDF
    parsing and LLM extraction can be parallelized or cached more
    aggressively. Production work could add bounded concurrency,
    retries, provider fallbacks, request-level timeouts, and
    cost/latency monitoring while preserving deterministic decision
    behavior.

The most valuable next improvement would be to extend the current
provenance model so every decision-relevant extracted field can be
traced directly to its document, page, source excerpt, extraction
method, and validation status. This would improve debugging, reviewer
trust, and auditability without changing the deterministic authorization
boundary.

------------------------------------------------------------------------

# Testing

The project separates tests by architectural responsibility.

## Complete test suite

``` bash
uv run python -m pytest -v
```

Fail immediately on the first error:

``` bash
uv run python -m pytest -x -v
```

Show stdout and logging:

``` bash
uv run python -m pytest -s -v
```

Show local variables on failure:

``` bash
uv run python -m pytest -l -v
```

------------------------------------------------------------------------

## Unit Tests

Run all unit tests:

``` bash
uv run python -m pytest \
    tests/unit \
    -v
```

------------------------------------------------------------------------

## ReviewCase Orchestration

``` bash
uv run python -m pytest \
    tests/unit/application/test_review_case.py \
    -v
```

These tests validate application orchestration and boundaries such as:

``` text
document identity preservation
parsing quality behavior
extraction validation
provenance validation
consistency input
evidence construction
evaluation ordering
reason-generation ordering
```

A particularly important invariant is:

``` text
deterministic evaluation
        ↓
reason generation
```

------------------------------------------------------------------------

## Cases API

``` bash
uv run python -m pytest \
    tests/unit/api/test_cases.py \
    -v
```

This validates:

``` text
request validation
request → application mapping
application → response mapping
error translation
public response contract
```

------------------------------------------------------------------------

## Runs API

``` bash
uv run python -m pytest \
    tests/unit/api/test_runs.py \
    -v
```

------------------------------------------------------------------------

## Diagnostics API

``` bash
uv run python -m pytest \
    tests/unit/api/test_diagnostics.py \
    -v
```

------------------------------------------------------------------------

## Application Composition

``` bash
uv run python -m pytest \
    tests/unit/test_main.py \
    -v
```

This verifies:

``` text
application factory
application metadata
dependency container
lifespan
router registration
/health
OpenAPI
```

------------------------------------------------------------------------

## API Test Group

``` bash
uv run python -m pytest \
    tests/unit/api/test_cases.py \
    tests/unit/api/test_runs.py \
    tests/unit/api/test_diagnostics.py \
    tests/unit/test_main.py \
    -v
```

------------------------------------------------------------------------

# Golden-Case E2E Test

The E2E test is intended to process the five supplied source documents
through the real runtime:

``` text
01_Prior_Auth_Request_Form.pdf
02_Clinical_Notes_H_and_P.pdf
03_CT_Chest_Report.pdf
04_Laboratory_Results.pdf
05_Pulmonary_Function_Tests.pdf
```

Run:

``` bash
uv run python -m pytest \
    tests/e2e/test_golden_case.py \
    -v
```

The golden test should eventually verify:

``` text
real PDFs
   ↓
real parser
   ↓
real extraction implementation
   ↓
validated extraction schemas
   ↓
real consistency logic
   ↓
real ClinicalFacts assembler
   ↓
real evidence construction
   ↓
real deterministic C1-C4 rules
   ↓
real reason layer
   ↓
public API contract
```

It should not replace core pipeline stages with fakes.

------------------------------------------------------------------------

# Docker

Build:

``` bash
docker build -t medical-review:local .


    .
```

Run:

``` bash
docker run --rm \
  --env-file .env \
  -p 8000:8000 \
  medical-review:local
```

Verify:

``` bash
curl -s http://localhost:8000/health
```

Expected:

``` json
{
  "status": "ok"
}
```

Do not bake `.env` or API credentials into the image.

------------------------------------------------------------------------

# Rule Configuration

Medical thresholds and authorization policy belong in deterministic
configuration.

Example location:

``` text
config/rules.yaml
```

Configuration is loaded into typed rule models and consumed by the rule
engine.

The following must not be duplicated in:

``` text
FastAPI handlers
LLM prompts
response mappers
PDF parsers
reason generators
```

The rule version should remain traceable so a decision can be associated
with the exact deterministic policy used to produce it.

------------------------------------------------------------------------

# Provenance and Evidence

Extracted information must retain document provenance.

Conceptually:

``` text
PDF
 │
 └── document_id
       document_type
       extracted field
       source location
              │
              ▼
         EvidenceFact
              │
              ▼
        CriterionResult
              │
              ▼
          Decision
```

The application must not silently infer provenance for an unknown field.

Document identity mismatches are validation failures rather than facts
that should be silently corrected.

------------------------------------------------------------------------

# Observability

The runtime model distinguishes:

``` text
case_id
run_id
trace_id
```

These identifiers serve different purposes:

``` text
case_id
    business/medical case identity

run_id
    one execution of the pipeline

trace_id
    correlation across execution stages
```

Run inspection is exposed through:

``` text
GET /api/v1/runs/{run_id}

GET /api/v1/runs/{run_id}/events
```

Logs must not expose:

``` text
API keys
credentials
authorization headers
unnecessary medical payloads
```

------------------------------------------------------------------------

# Error Handling

The API must distinguish technical failures from clinical decisions.

Incorrect:

``` text
PDF parsing failed
      ↓
MANUAL_REVIEW
```

Correct:

``` text
PDF parsing failed
      ↓
technical/application error
```

Whereas:

``` text
PDF parsed successfully
      ↓
clinical evidence genuinely insufficient
      ↓
C* = UNKNOWN
      ↓
MANUAL_REVIEW
```

Similarly, invalid provenance or invalid extraction output must not be
converted into a medical recommendation.

------------------------------------------------------------------------

# Security Considerations

The service processes sensitive medical information.

Production deployments should enforce, at minimum:

``` text
TLS
authentication
authorization
secret management
request-size limits
structured audit logging
log redaction
least-privilege infrastructure
restricted network access
dependency scanning
container hardening
retention controls
```

Production PHI should not be written to application logs unless
explicitly required and protected by the deployment's security and
compliance controls.

------------------------------------------------------------------------

# Production Readiness

Before production deployment, verify:

-   [ ] All runtime dependencies are wired through `main.py`
-   [ ] LLM credentials are loaded from secure configuration
-   [ ] No credentials are committed to Git
-   [ ] Rule configuration is versioned
-   [ ] `/health` is lightweight and reliable
-   [ ] Dependency diagnostics reflect real dependency state
-   [ ] All unit tests pass
-   [ ] Golden E2E test passes
-   [ ] API contract tests pass
-   [ ] Parser failures fail safely
-   [ ] LLM failures fail safely
-   [ ] Extraction schema validation is enforced
-   [ ] Provenance validation is enforced
-   [ ] Material conflicts prevent automatic approval
-   [ ] Missing evidence cannot become fabricated facts
-   [ ] Reason generation cannot modify the decision
-   [ ] Logs do not expose secrets
-   [ ] PHI logging policy is defined
-   [ ] Container runs as a non-root user
-   [ ] Dependency versions are reproducible
-   [ ] Deployment health checks are configured

------------------------------------------------------------------------

# Current Runtime Status

The codebase contains the major architectural layers for:

``` text
API
application orchestration
domain models
document extraction schemas
consistency
ClinicalFacts assembly
evidence
deterministic rules
reasoning interfaces
diagnostics
run inspection
```

The production composition root must only claim integrations that are
actually wired.

In particular, the full external LLM and real five-PDF E2E path should
be considered production-ready only after the concrete runtime
dependencies are constructed in `app/main.py`, exposed to the case
endpoint, and validated by the golden-case E2E test.

This distinction is intentional:

``` text
implemented component
        ≠
production-wired component
        ≠
E2E-verified component
```

------------------------------------------------------------------------

# Quick Start

``` bash
# Enter repository
cd medical-review

# Create environment
uv venv

# Install
uv sync --extra dev

# Configure
cp .env.example .env

# Edit configuration
nano .env

# Compile
uv run python -m compileall app

# Test
uv run python -m pytest -v

# Start API
uv run uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --reload
```

Verify from another terminal:

``` bash
curl -s http://localhost:8000/health
```

Then open:

``` text
http://localhost:8000/docs
```

------------------------------------------------------------------------

# License

Internal assignment / evaluation project.

Add the appropriate organizational license before external distribution.
