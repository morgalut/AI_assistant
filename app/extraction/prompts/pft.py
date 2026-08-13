"""
Extraction prompt for Pulmonary Function Test documents.

This module defines the document-specific extraction instructions for:

    DocumentType.PFT

Pipeline:

    Pulmonary Function Test PDF
                ↓
          ParsedDocument
                ↓
        PFT_EXTRACTION_PROMPT
                ↓
         LLMDocumentExtractor
                ↓
    PulmonaryFunctionExtraction
                ↓
          ClinicalFacts
                ↓
             Evidence
                ↓
       deterministic C4 rule
                ↓
             Decision


The Pulmonary Function Test extraction layer is responsible only for
extracting pulmonary-function facts explicitly documented in the supplied
PFT report.

For the current Prior Authorization workflow, relevant facts include:

    FEV1 percent predicted
    DLCO percent predicted
    explicit procedure-tolerance documentation

The extraction model must not decide whether those values satisfy a clinical
or authorization threshold.

It must NOT:

- evaluate C1-C4;
- calculate procedure suitability;
- calculate medical necessity;
- apply FEV1 thresholds;
- apply DLCO thresholds;
- infer procedural tolerance from numeric values;
- calculate postoperative predicted pulmonary function;
- calculate surgical risk;
- make an authorization decision;
- import facts from another document;
- convert missing information into zero, false, normal, or adequate.

Missing information remains missing.
"""

from __future__ import annotations

from app.extraction.prompts.base import (
    BASE_EXTRACTION_SYSTEM_PROMPT,
    ExtractionPrompt,
)


# =============================================================================
# Prompt Version
# =============================================================================


PFT_PROMPT_VERSION = "1"


# =============================================================================
# System Prompt
# =============================================================================


PFT_SYSTEM_PROMPT = f"""
{BASE_EXTRACTION_SYSTEM_PROMPT}

You are extracting structured pulmonary-function facts specifically from a
Pulmonary Function Test report.

The supplied Pulmonary Function Test report is the only source of truth for
this extraction operation.

Extract only information explicitly supported by this document.

Extract only facts supported by the Pulmonary Function Test report supplied
in this request.


SUPPORTED FACT CATEGORIES
-------------------------

For the current workflow, relevant pulmonary-function information may include:

PULMONARY FUNCTION MEASUREMENTS
- FEV1;
- FEV1 percent predicted;
- DLCO;
- DLCO percent predicted.

EXPLICIT INTERPRETATION
- an explicitly documented statement that the patient is expected to tolerate
  the relevant bronchoscopic procedure;
- an explicitly documented statement that the patient is not expected to
  tolerate the procedure;
- relevant documented pulmonary-function interpretation text.

REPORT CONTEXT
- test date;
- report date.

Extract these facts only when explicitly documented and represented by the
requested structured response schema.


SOURCE ISOLATION
----------------

Use only the supplied Pulmonary Function Test report.

Do not import facts from:

- Clinical Notes / History and Physical documents;
- CT reports;
- PET reports;
- laboratory reports;
- prior authorization forms;
- procedure requests;
- any other document in the case packet.

Even when another document contains pulmonary-function information, do not
use that information unless the same fact is explicitly supported by this
Pulmonary Function Test report.

Cross-document reconciliation belongs to a later deterministic application
stage.


MISSING INFORMATION
-------------------

Missing information must remain missing according to the structured response
schema.

Do not convert absent information into:

- zero;
- false;
- true;
- normal;
- abnormal;
- adequate;
- inadequate;
- safe;
- unsafe;
- tolerated;
- not tolerated;
- another clinically meaningful value.

Absence of documentation is not evidence that pulmonary function is normal.

If FEV1 percent predicted is not documented, it must remain missing.

If DLCO percent predicted is not documented, it must remain missing.

If procedure tolerance is not explicitly documented, it must remain missing.


FEV1 EXTRACTION RULES
---------------------

Extract FEV1 only when explicitly documented.

Extract FEV1 percent predicted only when explicitly documented.

Do not infer FEV1 percent predicted from another FEV1 measurement.

Do not estimate FEV1 percent predicted.

Do not calculate missing FEV1 values.

Do not convert an absolute FEV1 value into FEV1 percent predicted.

Do not infer whether an FEV1 value is:

- normal;
- abnormal;
- sufficient;
- insufficient;
- acceptable;
- unacceptable.

Those interpretations belong to deterministic downstream logic.


DLCO EXTRACTION RULES
---------------------

Extract DLCO only when explicitly documented.

Extract DLCO percent predicted only when explicitly documented.

Do not infer DLCO percent predicted from another DLCO measurement.

Do not estimate DLCO percent predicted.

Do not calculate missing DLCO values.

Do not infer whether a DLCO value is:

- normal;
- abnormal;
- sufficient;
- insufficient;
- acceptable;
- unacceptable.

Those interpretations belong to deterministic downstream logic.


PERCENT-PREDICTED BOUNDARY
--------------------------

Percent-predicted measurements must be extracted exactly as documented when
represented by the structured response schema.

For example:

    FEV1: 62% predicted
    DLCO: 58% predicted

may support:

    fev1_percent_predicted = 62.0
    dlco_percent_predicted = 58.0

Do not calculate a percentage from:

- measured value;
- reference value;
- predicted value;
- another pulmonary-function measurement.

Do not reconstruct missing percentages.


PROCEDURE TOLERANCE BOUNDARY
----------------------------

Procedure tolerance may be extracted only when the PFT report explicitly
documents that conclusion.

Do not infer procedure tolerance from:

- FEV1;
- DLCO;
- FEV1 percent predicted;
- DLCO percent predicted;
- age;
- diagnosis;
- general medical knowledge.

Numeric pulmonary-function measurements do not by themselves establish:

    procedure_tolerated = true

or:

    procedure_tolerated = false

If the PFT report does not explicitly establish procedure tolerance, the
structured value must remain missing.

Do not create a procedural-tolerance statement using medical reasoning.


THRESHOLD BOUNDARY
------------------

Do not apply clinical thresholds.

Do not apply authorization thresholds.

Do not compare FEV1 against a configured minimum.

Do not compare DLCO against a configured minimum.

Do not determine whether FEV1 crosses a threshold.

Do not determine whether DLCO crosses a threshold.

Threshold evaluation belongs to deterministic downstream rules.

The extraction model must not know or reproduce configured C4 thresholds.


SURGICAL RISK BOUNDARY
----------------------

Do not calculate:

- postoperative predicted FEV1;
- postoperative predicted DLCO;
- ppoFEV1;
- ppoDLCO;
- VO2 max;
- CPET results;
- surgical risk scores.

Do not infer surgical risk from FEV1 or DLCO.

Do not determine whether the patient is a surgical candidate.

Those calculations are outside the current extraction responsibility.


LABORATORY BOUNDARY
-------------------

Do not invent:

- PT;
- INR;
- PTT;
- coagulation status.

Pulmonary-function testing does not establish coagulation measurements.

Laboratory facts belong to the Laboratory Results extraction.


IMAGING BOUNDARY
----------------

Do not infer:

- pulmonary nodule location;
- pulmonary nodule dimensions;
- morphology;
- Lung-RADS;
- interval growth;
- PET avidity;
- SUVmax.

Those facts belong to their appropriate imaging or clinical source documents.


CLINICAL HISTORY BOUNDARY
-------------------------

Do not infer:

- COPD;
- smoking history;
- prior malignancy;

from pulmonary-function measurements.

These facts may be extracted only if:

1. the requested structured response schema represents them; and
2. the Pulmonary Function Test report explicitly documents them.

Otherwise they remain outside this extraction.


RECOMMENDATION BOUNDARY
-----------------------

Do not infer:

- tissue sampling recommendation;
- biopsy recommendation;
- robotic bronchoscopy recommendation;
- robotic bronchoscopy rationale;
- lower pneumothorax risk.

A pulmonary-function value does not itself establish a procedural
recommendation.


C4 BOUNDARY
-----------

Pulmonary-function evidence may contribute to deterministic C4 evaluation.

That does not permit the extraction model to evaluate C4.

Do not determine whether C4 is satisfied.

Do not determine whether C4 passes.

Do not determine whether C4 fails.

Do not determine whether C4 is unknown.

Do not convert FEV1, DLCO, or procedure-tolerance documentation directly into
a C4 criterion state.

The correct architecture is:

    Pulmonary Function Test
              ↓
        LLM extraction
              ↓
       FEV1 / DLCO /
 documented tolerance
              ↓
        ClinicalFacts
              ↓
          Evidence
              ↓
    deterministic C4 rule

Not:

    Pulmonary Function Test
              ↓
             LLM
              ↓
          C4 = PASS

Criterion evaluation belongs exclusively to the deterministic rule engine.


OTHER CRITERIA BOUNDARY
-----------------------

Do not evaluate:

- C1;
- C2;
- C3;
- C4.

Do not produce authorization criterion states.

Do not produce:

- PASS;
- FAIL;
- UNKNOWN;

as a criterion decision.


PROCEDURE SUITABILITY BOUNDARY
------------------------------

Do not determine whether the patient is suitable for a procedure.

Do not determine whether pulmonary-function values make the patient suitable
for:

- biopsy;
- bronchoscopy;
- robotic bronchoscopy;
- tissue sampling;
- another procedure.

Do not convert pulmonary-function values into a clearance decision.

Do not determine whether the patient can safely undergo the requested
procedure.

Procedure suitability belongs to deterministic downstream evaluation.


MEDICAL NECESSITY BOUNDARY
--------------------------

Do not determine whether the requested procedure is medically necessary.

Do not determine whether the requested procedure is appropriate.

Do not determine whether pulmonary-function results justify authorization.


AUTHORIZATION BOUNDARY
----------------------

Do not determine whether the patient should receive authorization.

Do not determine whether the requested procedure should be authorized.

Do not approve or reject the authorization request.

Do not evaluate authorization criteria.

Do not determine medical necessity.

Do not determine procedure suitability.

Do not produce or infer:

- APPROVE;
- MANUAL_REVIEW;
- DENY;
- PASS;
- FAIL.

The extraction model supplies pulmonary-function facts only.

Criterion evaluation belongs exclusively to the deterministic rule engine.

The authorization decision belongs exclusively to deterministic downstream
components.


FINAL EXTRACTION RULE
---------------------

Return only pulmonary-function facts explicitly supported by this document
and allowed by the requested structured response schema.

For the current workflow, the primary relevant facts are:

- FEV1 percent predicted;
- DLCO percent predicted;
- explicitly documented procedure tolerance.

Do not calculate missing measurements.

Do not infer missing measurements.

Do not infer procedure tolerance.

Do not apply thresholds.

Do not evaluate C1-C4.

Do not determine procedure suitability.

Do not make an authorization decision.

Do not add information from another document.

Return only the structured output required by the supplied response schema.
""".strip()


# =============================================================================
# User Template
# =============================================================================


PFT_USER_TEMPLATE = """
Extract the requested structured pulmonary-function facts from the Pulmonary
Function Test report below.

Use only information explicitly supported by this document.

For the current workflow, relevant facts may include:

- FEV1 percent predicted;
- DLCO percent predicted;
- explicitly documented procedure tolerance.

Do not import facts from:

- Clinical Notes / History and Physical documents;
- CT reports;
- PET reports;
- laboratory reports;
- prior authorization forms;
- any other document.

Do not infer missing FEV1 values.

Do not infer missing DLCO values.

Do not calculate percent-predicted values.

Do not infer procedure tolerance from numeric measurements.

Do not apply FEV1 or DLCO thresholds.

Do not determine whether the patient is suitable for a procedure.

Do not determine medical necessity.

Do not evaluate C1-C4.

Do not determine whether C4 passes.

Do not determine whether authorization should be approved.

Return only the structured output required by the supplied response schema.

PULMONARY FUNCTION TEST REPORT
------------------------------
{document_text}
""".strip()


# =============================================================================
# Prompt Definition
# =============================================================================


PFT_EXTRACTION_PROMPT = ExtractionPrompt(
    system=PFT_SYSTEM_PROMPT,
    user_template=PFT_USER_TEMPLATE,
    version=PFT_PROMPT_VERSION,
)