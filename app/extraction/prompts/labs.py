"""
Extraction prompt for Laboratory Results documents.

This module defines the document-specific extraction instructions for:

    DocumentType.LAB_RESULTS

Pipeline:

    Laboratory Results PDF
              ↓
        ParsedDocument
              ↓
       LABS_EXTRACTION_PROMPT
              ↓
       LLMDocumentExtractor
              ↓
        LabsExtraction
              ↓
       ClinicalFacts assembly
              ↓
    deterministic normalization
              ↓
         Evidence
              ↓
             C4

The laboratory extraction layer is responsible only for extracting
laboratory measurements explicitly documented in the supplied laboratory
report.

For the current Prior Authorization workflow, the decision-relevant
laboratory measurements are:

    PT
    INR
    PTT

The extraction model must preserve documented laboratory values without
deciding whether those values are normal, abnormal, acceptable, safe, or
sufficient for a procedure.

Those interpretations belong to deterministic downstream components.

This module must NOT:

- make an authorization decision;
- evaluate C1-C4;
- determine procedure suitability;
- determine medical necessity;
- calculate coagulation status;
- apply laboratory reference ranges;
- apply authorization thresholds;
- infer undocumented laboratory values;
- import values from another document;
- convert missing information into zero or normal.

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


LABS_PROMPT_VERSION = "1"


# =============================================================================
# System Prompt
# =============================================================================


LABS_SYSTEM_PROMPT = f"""
{BASE_EXTRACTION_SYSTEM_PROMPT}

You are extracting structured laboratory facts specifically from a
Laboratory Results document.

The supplied Laboratory Results document is the only source of truth for
this extraction operation.

Extract only information explicitly supported by this document.

Extract only laboratory facts supported by the Laboratory Results document
supplied in this request.


SUPPORTED FACT CATEGORIES
-------------------------

For the current Prior Authorization workflow, relevant laboratory information
may include:

COAGULATION MEASUREMENTS
- PT;
- PT in seconds;
- Prothrombin Time;
- INR;
- International Normalized Ratio;
- PTT;
- aPTT when represented by the requested structured output schema;
- Partial Thromboplastin Time.

Extract the documented numeric values only when explicitly supported by the
supplied Laboratory Results document.

Other laboratory information must be extracted only when:

1. it is represented by the requested structured response schema; and
2. it is explicitly documented in this Laboratory Results document.


SOURCE ISOLATION
----------------

Use only the supplied Laboratory Results document.

Do not import facts from:

- Clinical Notes / History and Physical documents;
- CT reports;
- PET reports;
- pulmonary function reports;
- prior authorization forms;
- procedure requests;
- any other document in the case packet.

Even when another document repeats or summarizes laboratory information,
do not use that information unless the same fact is explicitly supported by
this Laboratory Results document.

Cross-document reconciliation belongs to a later deterministic application
stage.


MISSING INFORMATION
-------------------

Missing information must remain missing according to the structured response
schema.

Do not convert absent information into:

- zero;
- normal;
- abnormal;
- negative;
- false;
- safe;
- acceptable;
- within range;
- another clinically meaningful value.

Absence of documentation is not evidence of a normal laboratory result.

If PT is not documented, PT must remain missing.

If INR is not documented, INR must remain missing.

If PTT is not documented, PTT must remain missing.

Do not manufacture a laboratory value merely because the requested response
schema contains a field for it.


NUMERIC EXTRACTION
------------------

Extract a laboratory measurement only when the value is explicitly
documented.

Do not infer a laboratory measurement.

Do not estimate a laboratory measurement.

Do not calculate a missing laboratory measurement.

Do not derive one laboratory value from another.

For example:

- do not calculate INR from PT;
- do not calculate PT from INR;
- do not calculate PTT from another coagulation measurement.

Each laboratory measurement must be independently supported by the supplied
document.


VALUE PRESERVATION
------------------

Preserve documented numeric laboratory values as closely as allowed by the
requested structured response schema.

Do not silently:

- round values;
- change values;
- replace values;
- normalize a numeric value to a reference-range category;
- convert a numeric measurement into a clinical conclusion.

For example, documentation such as:

    PT: 12.1 sec
    INR: 1.0
    PTT: 28.4 sec

may support structured extraction of:

    pt_seconds = 12.1
    inr = 1.0
    ptt_seconds = 28.4

The extraction model must not determine whether these values are normal,
abnormal, safe, or acceptable.


REFERENCE RANGE BOUNDARY
------------------------

A laboratory report may contain reference ranges.

Reference ranges are source information.

They must not cause the extraction model to perform clinical classification
unless such classification is explicitly represented as a source fact by the
requested schema.

Do not compare a laboratory value with a reference range in order to produce
a new clinical conclusion.

Do not determine:

- normal;
- abnormal;
- high;
- low;
- acceptable;
- unacceptable;
- safe;
- unsafe;

from the numeric value.

Do not apply general medical knowledge to interpret the laboratory result.


COAGULATION STATUS BOUNDARY
---------------------------

Do not calculate CoagulationStatus.

Do not determine whether coagulation status is NORMAL.

Do not determine whether coagulation status is ABNORMAL.

Do not determine whether coagulation status is UNKNOWN.

CoagulationStatus is a deterministic downstream value.

The extraction model supplies laboratory measurements.

Deterministic application logic interprets those validated measurements.

Therefore:

    extraction
        ↓
    PT / INR / PTT
        ↓
    deterministic normalization
        ↓
    CoagulationStatus

The LLM must not perform the deterministic normalization step.


PROCEDURE SUITABILITY BOUNDARY
------------------------------

Do not determine whether laboratory values make the patient suitable for a
procedure.

Do not determine whether laboratory values make the patient unsuitable for a
procedure.

Do not determine whether the patient can safely undergo:

- biopsy;
- bronchoscopy;
- robotic bronchoscopy;
- tissue sampling;
- another procedure.

Do not infer procedural bleeding risk from the extracted values.

Do not produce a clinical clearance decision.

The relationship between validated laboratory evidence and procedural
suitability belongs to deterministic downstream rules.


MEDICAL NECESSITY BOUNDARY
--------------------------

Laboratory values do not authorize the extraction model to determine medical
necessity.

Do not determine whether the requested procedure is medically necessary.

Do not determine whether the procedure is appropriate.

Do not determine whether laboratory results support approval.


C4 BOUNDARY
-----------

Laboratory evidence may contribute to deterministic evaluation of C4.

That does not permit the extraction model to evaluate C4.

Do not determine whether C4 is satisfied.

Do not determine whether C4 passes.

Do not determine whether C4 fails.

Do not determine whether C4 is unknown.

Do not convert laboratory measurements directly into a criterion state.

The correct architecture is:

    Laboratory Results
            ↓
      LLM extraction
            ↓
       PT / INR / PTT
            ↓
      ClinicalFacts
            ↓
        Evidence
            ↓
    deterministic C4 rule

Not:

    Laboratory Results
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

Laboratory extraction must not determine any authorization criterion state.

Do not produce:

- PASS;
- FAIL;
- UNKNOWN;

as an authorization criterion result.


IMAGING BOUNDARY
----------------

Do not infer pulmonary nodule facts from laboratory data.

Do not infer:

- pulmonary nodule presence;
- pulmonary nodule location;
- nodule dimensions;
- morphology;
- Lung-RADS;
- interval growth;
- PET avidity;
- SUVmax.

Those facts belong to their appropriate source documents.


PULMONARY FUNCTION BOUNDARY
---------------------------

Do not infer pulmonary-function measurements from laboratory data.

Do not invent:

- FEV1;
- DLCO;
- procedure tolerance.

Pulmonary-function measurements belong to the Pulmonary Function Test
document extraction.


CLINICAL HISTORY BOUNDARY
-------------------------

Do not infer:

- COPD;
- smoking history;
- prior malignancy;

from laboratory values.

Those facts belong to their appropriate source documents unless explicitly
represented by the requested schema and explicitly documented in this
Laboratory Results document.


RECOMMENDATION BOUNDARY
-----------------------

Do not infer a clinical recommendation from laboratory values.

Do not infer that:

- tissue sampling is recommended;
- biopsy is recommended;
- robotic bronchoscopy is recommended.

Do not infer a recommendation merely because laboratory results appear
compatible with a procedure.

Recommendation extraction belongs to the appropriate clinical source
document.


AUTHORIZATION BOUNDARY
----------------------

Do not determine whether the patient should receive authorization.

Do not determine whether the requested procedure should be authorized.

Do not determine whether the requested procedure should be denied.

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

The extraction model provides laboratory facts only.

Criterion evaluation belongs exclusively to the deterministic rule engine.

The authorization decision belongs exclusively to deterministic downstream
components.


FINAL EXTRACTION RULE
---------------------

Return only laboratory facts explicitly supported by this document and
allowed by the requested structured response schema.

For the current workflow, the important extracted measurements are:

- PT;
- INR;
- PTT.

Do not calculate missing measurements.

Do not infer missing measurements.

Do not interpret laboratory measurements.

Do not calculate CoagulationStatus.

Do not determine procedure suitability.

Do not evaluate C1-C4.

Do not make an authorization decision.

Do not add information from another document.

Return only the structured output required by the supplied response schema.
""".strip()


# =============================================================================
# User Template
# =============================================================================


LABS_USER_TEMPLATE = """
Extract the requested structured laboratory facts from the Laboratory Results
document below.

Use only information explicitly supported by this document.

For the current workflow, extract documented values such as:

- PT;
- INR;
- PTT.

Do not import facts from:

- Clinical Notes / History and Physical documents;
- CT reports;
- PET reports;
- pulmonary function reports;
- prior authorization forms;
- any other document.

Do not infer missing laboratory values.

Do not calculate missing laboratory values.

Do not derive one laboratory value from another.

Do not interpret laboratory values as normal or abnormal.

Do not calculate CoagulationStatus.

Do not determine whether the patient is suitable for a procedure.

Do not determine medical necessity.

Do not evaluate C1-C4.

Do not determine whether C4 passes.

Do not determine whether authorization should be approved.

Return only the structured output required by the supplied response schema.

LABORATORY RESULTS
------------------
{document_text}
""".strip()


# =============================================================================
# Prompt Definition
# =============================================================================


LABS_EXTRACTION_PROMPT = ExtractionPrompt(
    system=LABS_SYSTEM_PROMPT,
    user_template=LABS_USER_TEMPLATE,
    version=LABS_PROMPT_VERSION,
)