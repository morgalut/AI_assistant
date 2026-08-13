# AI Medical Case Review System
## Technical Design Document

**Status:** Proposed  
**Version:** 1.2  
**Scope:** Prior Authorization review for the supplied medical-case workflow  
**Primary Decision:** `APPROVE | MANUAL_REVIEW`  
**Architecture Style:** Modular Monolith / Pipeline Architecture

---

# 1. Purpose

The system reviews a Prior Authorization (PA) medical packet containing heterogeneous clinical documents and produces a structured, traceable recommendation.

The system must:

1. Accept all documents belonging to one authorization case.
2. Identify and parse the supported document types.
3. Extract decision-relevant clinical and administrative information.
4. Normalize extracted information into strongly typed domain models.
5. Preserve provenance for decision-critical facts.
6. Verify that documents belong to the same patient and case.
7. Detect missing, contradictory, or unsupported information.
8. Evaluate the four approval criteria defined by the assignment.
9. Produce a deterministic `APPROVE` or `MANUAL_REVIEW` decision.
10. Produce a concise natural-language explanation without allowing the language model to modify the decision.
11. Expose sufficient execution information to identify exactly where processing failed.

The central architectural rule is:

> **AI interprets unstructured documents. Deterministic software validates evidence and makes the authorization decision.**

---

# 2. Scope and System Boundary

## 2.1 Supported Input

The MVP processes one case packet containing:

```text
Medical Case
│
├── Prior Authorization Request
├── Clinical Notes / H&P
├── CT Chest Report
├── Laboratory Results
└── Pulmonary Function Tests
```

Each document has a specific responsibility.

| Document | Decision-Relevant Information |
|---|---|
| Prior Authorization | Patient identity, requesting physician, procedure, CPT codes, diagnoses, requested date, facility |
| Clinical Notes / H&P | Medical history, PET findings, COPD, malignancy risk, clinical rationale, tissue-sampling recommendation |
| CT Chest | Nodule location, dimensions, morphology, Lung-RADS, imaging recommendation |
| Laboratory Results | PT, INR, PTT and evidence of coagulation abnormalities |
| PFT | FEV1, DLCO and documented pulmonary tolerance |

---

## 2.2 Decision Boundary

The MVP answers one question:

> **Does the supplied evidence satisfy the configured conditions for automatic approval of this Prior Authorization request?**

Supported outcomes:

```text
APPROVE
MANUAL_REVIEW
```

The MVP deliberately does not implement automatic denial.

The following conditions therefore route to `MANUAL_REVIEW`:

```text
missing decision-critical evidence
unknown criterion
material cross-document conflict
unsupported procedure relationship
failed critical extraction
invalid structured output after retry
insufficient evidence
```

This is a fail-safe design:

```text
UNCERTAINTY ≠ DENIAL
UNCERTAINTY → MANUAL_REVIEW
```

---

# 3. Explicit Non-Goals

The system is not intended to be:

- a general medical diagnostic engine;
- a replacement for a clinician;
- a complete payer policy engine;
- a surgical-risk calculator;
- a medical-guideline search system;
- a RAG platform;
- a multi-agent system.

The previous architecture included:

```text
ppoFEV1
ppoDLCO
CPET
VO2 max
lung-segment calculations
surgical resection risk
```

Those concepts may be relevant to a future surgical-risk workflow, but they are not required to determine the supplied robotic-assisted transbronchial biopsy authorization.

They are therefore explicitly outside the MVP.

---

# 4. Architectural Drivers

The design is driven by six requirements.

## 4.1 Correctness

The final decision must be reproducible from validated facts and explicit rules.

## 4.2 Traceability

Every decision-critical fact must be traceable to its originating document and location.

## 4.3 Failure Visibility

A final result alone is insufficient.

The system must expose whether failure occurred during:

```text
parsing
extraction
validation
consistency checking
evidence construction
rule evaluation
reason generation
```

## 4.4 Controlled Use of AI

LLMs are appropriate for semantic interpretation of unstructured clinical language.

They are not appropriate as the authoritative implementation of deterministic authorization rules.

## 4.5 Replaceability

The architecture should not depend directly on one:

```text
LLM provider
PDF library
observability vendor
storage technology
```

## 4.6 Simplicity

The MVP should contain only infrastructure required by the assignment.

---

# 5. High-Level Architecture

```text
┌───────────────────────────────────────────────────────┐
│                MEDICAL CASE PACKET                    │
│      PA + Notes + CT + Labs + PFT                     │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 1. INGESTION                                          │
│                                                       │
│ file validation / hashing / classification            │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 2. DOCUMENT PARSING                                   │
│                                                       │
│ PyMuPDF + pdfplumber                                  │
│ PDF → text / tables / page metadata                   │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 3. STRUCTURED LLM EXTRACTION                          │
│                                                       │
│ ParsedDocument → ExtractedDocument                    │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 4. SCHEMA VALIDATION & NORMALIZATION                  │
│                                                       │
│ Pydantic v2                                           │
│ types / nullability / formats / schema                │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 5. CONSISTENCY ENGINE                                 │
│                                                       │
│ MRN / DOB / identity / clinical conflicts             │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 6. EVIDENCE BUILDER                                   │
│                                                       │
│ validated facts + provenance → C1 / C2 / C3 / C4      │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 7. DETERMINISTIC RULE ENGINE                          │
│                                                       │
│ Python                                                │
│ C1 ∧ C2 ∧ C3 ∧ C4 + consistency                      │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
                  AUTHORITATIVE DECISION
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 8. REASON BUILDER                                     │
│                                                       │
│ constrained LLM formatter                             │
│ deterministic template fallback                      │
└──────────────────────────┬────────────────────────────┘
                           │
                           ▼
┌───────────────────────────────────────────────────────┐
│ 9. RESPONSE BUILDER                                   │
│                                                       │
│ JSON + evidence + warnings + trace_id                 │
└───────────────────────────────────────────────────────┘
```

---

# 6. Architectural Separation of Responsibilities

The pipeline contains two fundamentally different computational domains.

## 6.1 Probabilistic Domain

Used where semantic interpretation is necessary.

```text
PDF text
   ↓
LLM Extraction
   ↓
candidate structured facts
```

The LLM may:

- interpret clinical language;
- identify requested procedures;
- identify clinical recommendations;
- extract imaging findings;
- extract clinical rationale;
- normalize semantic descriptions;
- generate a final human-readable explanation.

---

## 6.2 Deterministic Domain

Used where correctness must be reproducible.

```text
validated facts
      ↓
consistency
      ↓
evidence
      ↓
C1-C4
      ↓
decision
```

Python owns:

- schema validation;
- normalization rules;
- identity comparison;
- conflict classification;
- evidence completeness;
- criteria states;
- threshold evaluation;
- final authorization status.

Therefore:

> **The LLM may propose facts. The validation layer accepts or rejects their structure. The evidence layer determines whether they are usable. The rule engine owns the decision.**

---

# 7. Technology Stack

The MVP uses a deliberately small technology stack.

| Layer | Technology | Reason |
|---|---|---|
| Language | Python 3.11+ | Strong typing ecosystem, AI libraries, async support |
| API | FastAPI | Typed REST API, OpenAPI generation, async endpoints |
| Validation | Pydantic v2 | Domain validation and JSON Schema |
| PDF extraction | PyMuPDF | Fast page-aware text extraction |
| Table extraction | pdfplumber | Useful fallback for structured tables |
| LLM integration | Provider Adapter | Prevent direct provider dependency in domain/application layers |
| HTTP | httpx | Async external API communication |
| Tests | pytest | Unit, integration, mutation and E2E testing |
| Logging | Structured Python logging | Machine-readable stage events |
| Tracing | OpenTelemetry-compatible abstraction | Correlated execution tracing |
| Packaging | Docker | Reproducible execution environment |

---

# 8. Technology Decisions

## 8.1 Why Python?

The workflow contains:

```text
PDF processing
schema validation
LLM APIs
clinical rules
FastAPI
testing
```

Python provides mature support for all of them while keeping the prototype small.

---

## 8.2 Why FastAPI?

FastAPI provides:

- Pydantic integration;
- generated OpenAPI contracts;
- multipart upload support;
- async endpoints;
- dependency injection;
- streaming/event capabilities if later required.

More importantly, API concerns remain outside the clinical domain layer.

---

## 8.3 Why Pydantic?

Raw LLM output must never become application truth.

The boundary is:

```text
LLM
 ↓
untrusted structured output
 ↓
Pydantic
 ↓
validated application object
```

Pydantic provides a single contract for:

```text
LLM output
internal application data
API response validation
tests
```

---

## 8.4 Why PyMuPDF First?

For digitally generated PDFs:

```text
PDF
 ↓
PyMuPDF
 ↓
text + page metadata
 ↓
LLM
```

is preferred over immediately sending page images to a multimodal model.

Benefits:

- lower cost;
- lower latency;
- easier deterministic testing;
- easier provenance;
- simpler debugging;
- less unnecessary model input.

`pdfplumber` is used when table/layout handling requires more control.

---

## 8.5 Why Not RAG?

The current system receives the complete case packet.

There is no search problem.

```text
Known Documents
      ↓
Extraction
      ↓
Evaluation
```

RAG becomes useful only when the system must dynamically retrieve information from:

```text
payer policies
medical guidelines
historical decisions
large clinical repositories
```

Adding a vector database now would solve a problem that the MVP does not have.

---

## 8.6 Why Not LangGraph or Multi-Agent Orchestration?

The workflow is deterministic and sequential.

```text
parse
→ extract
→ validate
→ compare
→ evaluate
→ format
```

A normal application pipeline is easier to:

```text
understand
test
debug
trace
operate
```

A workflow framework should only be introduced if future requirements require branching, long-running workflows, human-in-the-loop state, resumability, or complex retry orchestration.

---

# 9. Document Processing

Each uploaded file becomes a `DocumentEnvelope`.

```python
class DocumentEnvelope(BaseModel):
    document_id: str
    case_id: str
    filename: str
    sha256: str
    document_type: str | None
    parse_status: str
```

Hashing supports:

- duplicate detection;
- idempotency;
- reproducibility.

---

# 10. Parsing Contract

The parser produces a provider-independent representation.

```python
class ParsedPage(BaseModel):
    page_number: int
    text: str


class ParsedDocument(BaseModel):
    document_id: str
    document_type: str
    pages: list[ParsedPage]
    parser_name: str
    parse_quality: str
    warnings: list[str]
```

Application code therefore depends on:

```python
class DocumentParser(Protocol):
    def parse(self, document: DocumentEnvelope) -> ParsedDocument:
        ...
```

not directly on PyMuPDF.

---

# 11. Parser Quality Gate

Successful library execution does not necessarily mean successful document extraction.

The parser should detect suspicious output such as:

```text
zero text
very low character count
empty expected pages
unreadable encoding
missing tables
```

Example result:

```json
{
  "document_id": "ct-001",
  "parser": "pymupdf",
  "pages": 3,
  "characters_extracted": 4120,
  "quality": "GOOD",
  "requires_fallback": false
}
```

Future fallback:

```text
PDF
 │
 ├── readable ───────────────► normal pipeline
 │
 └── insufficient extraction
          ↓
       OCR/Vision
          ↓
     ParsedDocument
```

---

# 12. Extraction Architecture

Different document types contain different schemas.

Avoid forcing every PDF through one oversized extraction model.

```text
                    ParsedDocument
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
        CT Extractor   PFT Extractor  Lab Extractor
             │            │            │
             └────────────┼────────────┘
                          ▼
                   Extracted Facts
```

The implementation may share one LLM provider while using document-specific schemas and prompts.

---

# 13. Domain Model

Missing information is represented explicitly.

```python
from enum import Enum
from pydantic import BaseModel


class EvidenceState(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class DecisionStatus(str, Enum):
    APPROVE = "APPROVE"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class PatientIdentity(BaseModel):
    name: str | None = None
    date_of_birth: str | None = None
    mrn: str | None = None


class ProcedureRequest(BaseModel):
    procedure: str | None = None
    cpt_codes: list[str] = []
    requested_date: str | None = None


class ClinicalFacts(BaseModel):
    nodule_location: str | None = None
    nodule_size: str | None = None
    nodule_characteristics: list[str] = []
    lung_rads: str | None = None
    suv_max: float | None = None

    fev1_percent: float | None = None
    dlco_percent: float | None = None

    pt_seconds: float | None = None
    inr: float | None = None
    ptt_seconds: float | None = None

    tissue_sampling_recommended: bool | None = None
    procedure_rationale: str | None = None
```

A missing value remains:

```text
None / UNKNOWN
```

It must not silently become:

```text
False
0
Normal
```

---

# 14. Provenance

Every decision-critical fact should have a source.

```python
class SourceReference(BaseModel):
    document_id: str
    document_type: str
    page: int
    section: str | None = None


class EvidenceFact(BaseModel):
    evidence_id: str
    field: str
    value: object
    source: SourceReference
```

Example:

```json
{
  "evidence_id": "pft.fev1",
  "field": "fev1_percent",
  "value": 62,
  "source": {
    "document_id": "pft-001",
    "document_type": "PFT",
    "page": 1
  }
}
```

The required lineage becomes:

```text
Decision
   ↓
Criterion
   ↓
EvidenceFact
   ↓
SourceReference
   ↓
Document + Page
```

---

# 15. Structured LLM Extraction

The LLM extraction contract is:

```text
ParsedDocument
       +
Document-specific schema
       +
Extraction instructions
       ↓
      LLM
       ↓
Structured response
       ↓
Pydantic validation
```

The LLM must never be instructed to approve or reject the case during this stage.

Its responsibility ends at structured extraction.

---

# 16. LLM Provider Boundary

Application code depends on an abstraction.

```python
class DocumentExtractor(Protocol):
    async def extract(
        self,
        document: ParsedDocument,
    ) -> ExtractedDocument:
        ...
```

Infrastructure provides implementations such as:

```text
OpenAIExtractor
AnthropicExtractor
FakeExtractor
```

`FakeExtractor` is particularly important because the rule engine and most pipeline tests should not require a real model call.

---

# 17. Extraction Failure Policy

Model output is untrusted until validated.

```text
LLM
 ↓
response
 ↓
schema validation
 │
 ├── valid ───────────────► continue
 │
 └── invalid
       ↓
   bounded retry
       │
       ├── valid ─────────► continue
       │
       └── invalid ───────► extraction failure
```

A critical extraction failure must not silently produce an approval.

Depending on where the failure occurs:

```text
case can be evaluated safely
        → MANUAL_REVIEW

pipeline cannot construct valid state
        → FAILED
```

---

# 18. Cross-Document Consistency Engine

The consistency layer compares independently extracted information.

## 18.1 Identity

```text
PA MRN ──────┐
Notes MRN ───┤
CT MRN ──────┼──► Patient Identity Check
Labs MRN ────┤
PFT MRN ─────┘
```

Compare at minimum:

```text
MRN
DOB
patient name
```

MRN and DOB should carry greater significance than free-text age descriptions.

---

## 18.2 Conflict Classification

### NONE

Facts agree.

### WARNING

Difference exists but does not indicate a different patient or materially change the decision.

Example:

```text
Age text: 72
Age text: 73

DOB: same
MRN: same
```

### MATERIAL

Difference may indicate:

```text
wrong patient
wrong case
contradictory decision-critical evidence
```

Example:

```text
PA MRN  = 847291
Lab MRN = 123456
```

A material conflict prevents automatic approval.

---

# 19. Evidence Builder

The evidence builder converts validated clinical facts into criterion-specific evidence.

This layer is important because:

```text
FACT
```

and:

```text
DECISION CRITERION
```

are different concepts.

Example:

```text
Fact:
Lung-RADS = 4B

Evidence interpretation:
supports C1
```

The rule engine should receive explicit evidence state rather than raw LLM output.

---

# 20. Criteria Model

```python
class CriterionResult(BaseModel):
    criterion_id: str
    state: EvidenceState
    evidence_ids: list[str]
    explanation: str
```

Each criterion is therefore independently inspectable.

Example:

```json
{
  "criterion_id": "C1",
  "state": "PASS",
  "evidence_ids": [
    "ct.lung_rads",
    "ct.nodule_size",
    "ct.morphology"
  ],
  "explanation": "The supplied imaging evidence supports a suspicious pulmonary nodule."
}
```

The `explanation` here should be deterministic or template-based diagnostic text used for engineering visibility. It is different from the patient/case-level final `reason`.

---

# 21. Approval Criteria

The assignment defines four conceptual conditions.

```text
C1
Suspicious nodule requiring further workup

C2
Medical recommendation for tissue sampling

C3
Requested procedure is consistent with the documented
findings and patient condition

C4
Available pre-procedure testing does not identify
a clear blocker
```

Each criterion has three states:

```text
PASS
FAIL
UNKNOWN
```

This is preferable to booleans because:

```text
missing evidence ≠ negative evidence
```

---

# 22. Deterministic Decision Engine

The authorization decision is:

\[
APPROVE =
(C_1 = PASS)
\land
(C_2 = PASS)
\land
(C_3 = PASS)
\land
(C_4 = PASS)
\land
\neg MaterialConflict
\]

Everything else becomes:

\[
MANUAL\_REVIEW
\]

Implementation:

```python
def determine_status(
    criteria: list[CriterionResult],
    consistency: ConsistencyResult,
) -> DecisionStatus:

    if consistency.has_material_conflict:
        return DecisionStatus.MANUAL_REVIEW

    if all(item.state == EvidenceState.PASS for item in criteria):
        return DecisionStatus.APPROVE

    return DecisionStatus.MANUAL_REVIEW
```

No LLM call exists inside this function.

---

# 23. Rule Configuration

Prototype thresholds should not be scattered throughout application code.

Example:

```yaml
rules:
  suspicious_nodule:
    accepted_lung_rads:
      - "4A"
      - "4B"
      - "4X"

  preprocedure:
    fev1_min_percent: 60

    coagulation:
      pt_min_seconds: 11.0
      pt_max_seconds: 13.5
      inr_min: 0.9
      inr_max: 1.1
      ptt_min_seconds: 25.0
      ptt_max_seconds: 35.0
```

However, these values must be treated as **prototype configuration derived from the assignment/design**, not automatically as authoritative production medical policy.

Every result should eventually identify the rule version:

```json
{
  "rule_set": "pa-robotic-biopsy",
  "rule_version": "1.0"
}
```

---

# 24. Golden Case

The supplied packet is the baseline fixture.

Expected evidence includes:

```text
Nodule
  location: RUL
  size: 18 x 15 mm
  characteristics:
      part-solid
      spiculated
  Lung-RADS: 4B

PET
  SUVmax: 4.2

Pulmonary
  FEV1: 62%
  DLCO: 58%

Coagulation
  PT: 12.1
  INR: 1.0
  PTT: 28.4

Requested Procedure
  Robotic-Assisted Transbronchial Lung Biopsy
```

Expected criteria:

```text
C1 = PASS
C2 = PASS
C3 = PASS
C4 = PASS

MaterialConflict = false
```

Expected decision:

```text
APPROVE
```

---

# 25. Reason Generation

The final `reason` is human-readable presentation.

It is not part of the decision authority.

```text
Validated Facts
      +
Criterion Results
      +
Fixed Decision
      ↓
Reason Builder
      ↓
reason
```

The final output must remain valid even if the LLM reason formatter is unavailable.

---

# 26. Reason Builder Architecture

Define a provider-independent contract:

```python
class ReasonBuilder(Protocol):
    async def build(
        self,
        decision: DecisionStatus,
        criteria: list[CriterionResult],
        facts: list[EvidenceFact],
    ) -> str:
        ...
```

Implementations:

```text
ConstrainedLLMReasonBuilder
TemplateReasonBuilder
```

Runtime strategy:

```text
Decision already exists
       ↓
Constrained LLM Formatter
       │
       ├── valid reason ─────► use reason
       │
       └── failure ──────────► TemplateReasonBuilder
```

A formatting failure must not change:

```text
status
criteria
evidence
```

---

# 27. LLM Reason Input

The formatter receives only an allow-listed projection.

Example:

```json
{
  "status": "APPROVE",
  "facts": {
    "lung_rads": "4B",
    "nodule_size": "18 x 15 mm",
    "tissue_sampling_recommended": true,
    "fev1_percent": 62,
    "coagulation_status": "NORMAL"
  }
}
```

It should not require:

```text
raw PDFs
full clinical notes
hidden rule implementation
provider tools
external search
```

This reduces the surface area for unsupported generation.

---

# 28. Reason Prompt

Conceptual system instruction:

```text
You generate a short clinical explanation for a decision
that has already been made by a deterministic system.

The supplied decision is authoritative.

Use only the supplied validated facts.

Do not:
- change or reinterpret the decision;
- introduce facts not contained in the input;
- provide new medical recommendations;
- mention internal scoring or implementation details.

Return only the requested structured output.
```

The output should itself be schema validated.

Example:

```python
class ReasonOutput(BaseModel):
    reason: str
```

---

# 29. Important Limitation of LLM Constraints

The architecture must not claim that:

```text
temperature = 0
structured output
prompt constraints
```

guarantee the absence of hallucinations.

They reduce variability and constrain output shape.

They do not mathematically guarantee factual faithfulness.

Therefore the actual controls are layered:

```text
allow-listed input
        +
fixed decision
        +
structured output
        +
bounded output length
        +
no tools
        +
output validation
        +
deterministic fallback
```

The authoritative decision remains safe because reason generation occurs **after** the decision.

---

# 30. Final Response Contract

Example:

```json
{
  "case_id": "PA-2025-847291",
  "status": "APPROVE",
  "reason": "The documented pulmonary nodule requires tissue sampling, the requested procedure is consistent with the supplied clinical evidence, and the available pre-procedure testing does not identify a clear blocker.",
  "criteria": {
    "C1": "PASS",
    "C2": "PASS",
    "C3": "PASS",
    "C4": "PASS"
  },
  "warnings": [],
  "evidence": [
    {
      "evidence_id": "ct.lung_rads",
      "value": "4B",
      "document_id": "ct-001",
      "page": 1
    }
  ],
  "rule_version": "1.0",
  "trace_id": "trace-..."
}
```

---

# 31. API Architecture

A single end-to-end endpoint is necessary but insufficient for development and validation.

Two API surfaces are proposed.

## 31.1 Workflow API

```http
POST /api/v1/cases
POST /api/v1/cases/{case_id}/documents
POST /api/v1/cases/{case_id}/runs

GET  /api/v1/runs/{run_id}
GET  /api/v1/runs/{run_id}/result
GET  /api/v1/runs/{run_id}/events
```

The main execution endpoint runs the complete pipeline.

---

## 31.2 Diagnostic API

```http
POST /api/v1/test/parse
POST /api/v1/test/extract
POST /api/v1/test/normalize
POST /api/v1/test/consistency
POST /api/v1/test/evidence
POST /api/v1/test/evaluate
POST /api/v1/test/reason
POST /api/v1/test/output
```

These endpoints allow engineers to isolate failures.

```text
                   COMPLETE RUN
                       │
                       ▼
             ┌─────────────────────┐
             │ Application Pipeline│
             └─────────────────────┘
                       ▲
        ┌──────────────┼──────────────┐
        │              │              │
      parse          extract       evaluate
       API             API            API
```

Critically, diagnostic endpoints call the same application services used by production.

They do not contain duplicate business logic.

---

# 32. Runtime State Machine

Each run receives:

```text
case_id
run_id
correlation_id
```

Lifecycle:

```text
RECEIVED
   ↓
CLASSIFYING
   ↓
PARSING
   ↓
EXTRACTING
   ↓
NORMALIZING
   ↓
CONSISTENCY_CHECK
   ↓
EVIDENCE_BUILDING
   ↓
EVALUATING
   ↓
GENERATING_REASON
   ↓
COMPLETED
```

Possible terminal outcomes:

```text
COMPLETED
FAILED
```

`APPROVE` and `MANUAL_REVIEW` are decision outcomes, not necessarily execution states.

This distinction avoids confusing:

```text
pipeline health
```

with:

```text
business decision
```

---

# 33. Observability

Every stage produces structured telemetry.

Example:

```json
{
  "trace_id": "trace-123",
  "run_id": "run-123",
  "case_id": "PA-2025-847291",
  "stage": "EXTRACTION",
  "document_id": "ct-001",
  "status": "COMPLETED",
  "duration_ms": 821,
  "schema_valid": true,
  "retry_count": 0
}
```

For LLM operations, capture where permitted:

```text
provider
model
prompt/template version
latency
retry count
input/output token count
schema validation result
```

For rule evaluation:

```text
rule_set
rule_version
criterion
state
evidence IDs
```

Do not place unnecessary raw clinical content in operational logs.

---

# 34. Error Model

Failures should be typed.

Example:

```json
{
  "error": {
    "code": "EXTRACTION_SCHEMA_INVALID",
    "stage": "EXTRACTION",
    "document_id": "ct-001",
    "retryable": true,
    "trace_id": "trace-123"
  }
}
```

Suggested categories:

```text
INVALID_DOCUMENT
UNSUPPORTED_DOCUMENT
PARSE_FAILED
PARSE_QUALITY_LOW
LLM_TIMEOUT
LLM_PROVIDER_ERROR
EXTRACTION_SCHEMA_INVALID
IDENTITY_CONFLICT
INSUFFICIENT_EVIDENCE
REASON_GENERATION_FAILED
INTERNAL_ERROR
```

This is substantially more useful than generic HTTP 500 responses.

---

# 35. Testing Strategy

Testing follows the pipeline boundaries.

```text
                    TEST HARNESS
                         │
   ┌──────────┬──────────┼──────────┬──────────┐
   ▼          ▼          ▼          ▼          ▼
Parser    Extraction Consistency Evidence    Rules
   │          │          │          │          │
   └──────────┴──────────┴──────────┴──────────┘
                         │
                         ▼
                       E2E
```

The Gate A-H terminology can remain:

```text
Gate A — Ingestion
Gate B — Extraction
Gate C — Normalization
Gate D — Consistency
Gate E — Evidence
Gate F — Rule Engine
Gate G — Output Contract
Gate H — Runtime / Observability
```

These are **verification boundaries**, not separate microservices.

---

# 36. Test Pyramid

## Unit Tests

Test without PDFs or external models:

```text
normalization
consistency comparison
criterion evaluation
decision logic
reason fallback
```

## Component Tests

Test individual adapters:

```text
PyMuPDF parser
LLM extraction adapter
reason builder
```

## Integration Tests

Test:

```text
parser → extractor
extractor → Pydantic
facts → consistency
evidence → rules
```

## End-to-End Tests

Test:

```text
five PDFs
   ↓
complete pipeline
   ↓
expected JSON
```

---

# 37. Required Test Cases

| ID | Mutation | Expected Result | Purpose |
|---|---|---|---|
| T01 | Golden packet | `APPROVE` | Baseline |
| T02 | Remove CT | `MANUAL_REVIEW` | Missing critical imaging |
| T03 | Remove PFT | `MANUAL_REVIEW` | Missing suitability evidence |
| T04 | Abnormal coagulation | `MANUAL_REVIEW` | Blocker detection |
| T05 | Non-suspicious nodule | `MANUAL_REVIEW` | C1 isolation |
| T06 | Procedure mismatch | `MANUAL_REVIEW` | C3 isolation |
| T07 | Different MRN | `MANUAL_REVIEW` | Cross-patient protection |
| T08 | Minor age discrepancy | Continue + warning | Materiality |
| T09 | Low-quality PDF | Fallback or controlled failure | Parser robustness |
| T10 | Duplicate PDF | Same result | Idempotency |
| T11 | Malformed LLM output | Retry / controlled failure | Schema guard |
| T12 | LLM extraction outage | No silent approval | Provider failure |
| T13 | Reason LLM outage | Same decision + template reason | Non-authoritative formatter |
| T14 | Unsupported fact in reason | Reject/fallback | Reason grounding |
| T15 | Concurrent cases | No cross-case leakage | Isolation |

---

# 38. Most Important Invariant Test

One of the most valuable tests is:

```text
Rule Engine Result
       =
APPROVE
```

then deliberately fail the reason LLM.

Expected:

```text
status = APPROVE
criteria = unchanged
evidence = unchanged
reason = deterministic fallback
```

The presentation layer must never change business truth.

---

# 39. Proposed Code Architecture

Use a modular monolith.

```text
medical-review/
│
├── app/
│   ├── api/
│   │   ├── cases.py
│   │   ├── runs.py
│   │   └── diagnostics.py
│   │
│   ├── domain/
│   │   ├── case.py
│   │   ├── documents.py
│   │   ├── facts.py
│   │   ├── evidence.py
│   │   ├── criteria.py
│   │   └── decisions.py
│   │
│   ├── application/
│   │   ├── review_case.py
│   │   ├── build_evidence.py
│   │   ├── evaluate_case.py
│   │   └── build_reason.py
│   │
│   ├── parsing/
│   │   ├── base.py
│   │   └── quality.py
│   │
│   ├── extraction/
│   │   ├── base.py
│   │   ├── schemas/
│   │   │   ├── prior_auth.py
│   │   │   ├── clinical_notes.py
│   │   │   ├── ct.py
│   │   │   ├── labs.py
│   │   │   └── pft.py
│   │   └── prompts/
│   │
│   ├── consistency/
│   │   └── checker.py
│   │
│   ├── rules/
│   │   ├── approval.py
│   │   └── config.py
│   │
│   ├── reasoning/
│   │   ├── base.py
│   │   ├── llm_reason.py
│   │   └── template_reason.py
│   │
│   ├── infrastructure/
│   │   ├── pdf/
│   │   │   ├── pymupdf.py
│   │   │   └── pdfplumber.py
│   │   ├── llm/
│   │   │   ├── client.py
│   │   │   └── provider.py
│   │   └── observability/
│   │       ├── logging.py
│   │       └── tracing.py
│   │
│   ├── config.py
│   └── main.py
│
├── config/
│   └── rules.yaml
│
├── tests/
│   ├── fixtures/
│   │   └── golden_case/
│   ├── unit/
│   ├── component/
│   ├── integration/
│   └── e2e/
│
├── Dockerfile
├── pyproject.toml
└── README.md
```

---

# 40. Design Patterns

The design uses patterns only where they solve a concrete problem.

## Strategy

```text
DocumentParser
 ├── PyMuPDFParser
 └── OCRParser
```

and:

```text
ReasonBuilder
 ├── LLMReasonBuilder
 └── TemplateReasonBuilder
```

## Adapter

External LLM SDKs are wrapped behind application-owned interfaces.

## Pipeline

Each processing stage consumes one well-defined model and returns another.

## Dependency Inversion

Core business logic depends on abstractions rather than vendors.

## Fail-Safe Default

Unknown or insufficient evidence routes to manual review rather than automatic approval.

---

# 41. Implementation Order

Do not begin with FastAPI or the LLM.

## Phase 1 — Domain Contract

Implement:

```text
PatientIdentity
ProcedureRequest
ClinicalFacts
EvidenceFact
CriterionResult
ConsistencyResult
Decision
Recommendation
```

Define the expected golden-case objects.

---

## Phase 2 — Rule Engine

Construct domain objects manually.

Implement and test:

```text
C1
C2
C3
C4
Decision()
```

At this stage:

```text
No PDF
No LLM
No FastAPI
```

This proves the most important part independently.

---

## Phase 3 — Consistency and Evidence

Implement:

```text
Facts
 ↓
Consistency
 ↓
Evidence
 ↓
Criteria
```

Test missing and contradictory evidence.

---

## Phase 4 — PDF Parser

Run each supplied PDF through the parser.

Validate:

```text
text
tables
page numbers
quality
```

---

## Phase 5 — Structured LLM Extraction

Implement each document-specific extraction schema.

Validate each supplied document independently.

---

## Phase 6 — Complete Pipeline

Connect:

```text
Documents
 ↓
Parse
 ↓
Extract
 ↓
Validate
 ↓
Consistency
 ↓
Evidence
 ↓
Rules
 ↓
Decision
```

The system should already produce a complete deterministic result here.

---

## Phase 7 — Reason Builder

Add:

```text
Constrained LLM
      +
Template fallback
```

Prove that formatter failures cannot alter the decision.

---

## Phase 8 — API

Expose the tested application services through FastAPI.

---

## Phase 9 — Observability

Add correlation IDs, events, timing and trace information.

---

# 42. What Should Not Be Built Now?

Do not initially introduce:

```text
Kubernetes
Kafka
Celery
Redis
vector database
RAG
LangGraph
multi-agent architecture
microservices
complex workflow engine
surgical-risk engine
dynamic policy management platform
```

The current workload does not justify them.

---

# 43. Known Gaps

## 43.1 Production Clinical Policy

The supplied assignment defines conceptual criteria but does not provide a complete production payer policy.

Therefore:

```text
current rules = assignment rules
```

not:

```text
current rules = certified production medical policy
```

---

## 43.2 Threshold Ownership

Values such as:

```text
FEV1 threshold
PT range
INR range
PTT range
```

require an authoritative source and policy owner before production use.

They should not become permanent clinical policy merely because they appear in prototype code.

---

## 43.3 OCR

The current parser design primarily targets digitally readable PDFs.

Scanned/image-only documents require a fallback path.

---

## 43.4 Persistence

The assignment does not define:

```text
database
retention
audit retention
PHI lifecycle
backup requirements
```

A persistence technology should therefore not be selected without those requirements.

---

## 43.5 Manual Review Workflow

The system can produce:

```text
MANUAL_REVIEW
```

but the assignment does not define:

```text
reviewer assignment
review UI
reviewer actions
SLA
override process
```

Those belong to a future workflow design.

---

## 43.6 LLM Evaluation

Structured output validation verifies shape, not semantic correctness.

A production implementation will require an extraction evaluation dataset containing:

```text
gold facts
expected provenance
missing-field cases
ambiguous language
layout variations
adversarial/distractor text
```

---

# 44. Future Architecture

The architecture leaves explicit extension points.

## 44.1 OCR / Vision

```text
                  PDF
                   │
          ┌────────┴────────┐
          ▼                 ▼
    Text-readable       Image-only
          │                 │
      PyMuPDF          OCR / Vision
          │                 │
          └────────┬────────┘
                   ▼
             ParsedDocument
```

---

## 44.2 Versioned Policy Engine

```text
Policy Repository
       ↓
Policy Version
       ↓
Rule Configuration
       ↓
Rule Engine
       ↓
Decision
```

Future results should preserve:

```text
policy_id
policy_version
effective_date
```

---

## 44.3 Policy RAG

If policy documents become too large or dynamic:

```text
Case Facts
    +
Policy Retrieval
    ↓
Applicable Policy Evidence
    ↓
Deterministic Evaluation
```

Retrieval supplies policy evidence.

It should not independently make the authorization decision.

---

## 44.4 Human Review

```text
MANUAL_REVIEW
      ↓
Failed / Unknown Criteria
      ↓
Evidence References
      ↓
Original Document Page
      ↓
Human Reviewer
```

---

## 44.5 Asynchronous Processing

If processing volume or latency requires it:

```text
API
 ↓
Queue
 ↓
Worker
 ↓
Pipeline
 ↓
Result Store
```

Queue technology should be selected from measured requirements rather than added preemptively.

---

## 44.6 Security and Compliance

A production healthcare deployment requires a separate security design covering at least:

```text
authentication
authorization
encryption in transit
encryption at rest
secret management
PHI-safe telemetry
audit access
data retention
deletion
network controls
provider data handling
```

The MVP should avoid making compliance claims that have not been designed and verified.

---

# 45. Acceptance Criteria

The MVP is considered successful when:

1. All supplied case documents can be ingested.
2. Required decision-critical fields are extracted.
3. Missing values remain explicitly unknown.
4. Every decision-critical fact has provenance.
5. Material patient identity conflicts are detected.
6. C1-C4 are independently observable.
7. Decision execution is deterministic.
8. The supplied golden case produces `APPROVE`.
9. Removing required evidence produces `MANUAL_REVIEW`.
10. Invalid LLM extraction cannot enter the rule engine.
11. Reason-generation failure cannot alter the decision.
12. Duplicate documents do not duplicate evidence.
13. Every pipeline stage can be tested independently.
14. Every failed stage is visible in the execution trace.
15. Reprocessing the same validated facts under the same rule version produces the same decision.

---

# 46. Core System Invariants

The following invariants should hold regardless of implementation technology:

```text
I1.
No decision-critical value without provenance.

I2.
Missing evidence never becomes fabricated evidence.

I3.
UNKNOWN never silently becomes PASS.

I4.
Material identity conflict prevents automatic approval.

I5.
Only deterministic rule code determines status.

I6.
LLM reason generation occurs after status determination.

I7.
Reason-generation failure cannot change status.

I8.
Invalid structured extraction cannot enter evaluation.

I9.
Diagnostic APIs use the same application services
as the end-to-end pipeline.

I10.
The same validated facts + same rule version
must produce the same authorization decision.
```

These invariants are more important than the specific framework choices.

---

# 47. Final Engineering Architecture

```text
                         UNTRUSTED / PROBABILISTIC
                                  │
                                  ▼
                           Medical PDFs
                                  │
                                  ▼
                             PDF Parser
                                  │
                                  ▼
                         Structured LLM
                            Extraction
                                  │
                                  ▼
                         Schema Validation
                                  │
                                  │
                   TRUST BOUNDARY ▼
                 ─────────────────────────────
                                  │
                           Validated Facts
                                  │
                                  ▼
                            Consistency
                                  │
                                  ▼
                              Evidence
                                  │
                                  ▼
                         C1 / C2 / C3 / C4
                                  │
                                  ▼
                       Deterministic Rule Engine
                                  │
                                  ▼
                    ┌──────────────────────────┐
                    │ AUTHORITATIVE DECISION   │
                    │                         │
                    │ APPROVE / MANUAL_REVIEW │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                       Constrained Reason LLM
                                 │
                        failure  │ success
                          ┌──────┴──────┐
                          ▼             ▼
                    Template Reason   LLM Reason
                          │             │
                          └──────┬──────┘
                                 ▼
                       Final JSON + Trace
```

The final architectural principle is:

> **Use AI where semantic interpretation provides value. Use deterministic software wherever the system establishes business truth.**

For this assignment, that means:

```text
LLM       → understands the documents
Pydantic  → validates the structure
Python    → checks consistency
Python    → evaluates evidence
Python    → makes the decision
LLM       → explains the already-made decision
Fallback  → preserves availability if explanation generation fails
Tracing   → proves how the result was produced
```

This architecture is intentionally small enough to implement and test for the supplied assignment, while preserving clean extension points for OCR, versioned policies, policy retrieval, human review, additional clinical workflows and production-scale execution.