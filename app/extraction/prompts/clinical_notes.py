"""
Extraction prompt for Clinical Notes / History and Physical documents.

This module defines the document-specific extraction instructions for:

    DocumentType.CLINICAL_NOTES

Pipeline:

    Clinical Notes / H&P PDF
              ↓
        ParsedDocument
              ↓
    CLINICAL_NOTES_EXTRACTION_PROMPT
              ↓
       LLMDocumentExtractor
              ↓
    ClinicalNotesExtraction
              ↓
       ClinicalFacts assembly

Clinical notes are narrative documents and may contain facts relevant to
multiple parts of the canonical ClinicalFacts model.

The extraction layer may identify facts explicitly documented in the note.

It must NOT:

- make an authorization decision;
- evaluate C1-C4;
- determine medical necessity;
- calculate approval eligibility;
- invent undocumented clinical facts;
- infer a recommendation that is not documented;
- infer imaging characteristics that are not documented;
- infer PET findings that are not documented;
- infer pulmonary-function values;
- infer laboratory values;
- use information from another document.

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


CLINICAL_NOTES_PROMPT_VERSION = "1"


# =============================================================================
# System Prompt
# =============================================================================


CLINICAL_NOTES_SYSTEM_PROMPT = f"""
{BASE_EXTRACTION_SYSTEM_PROMPT}

You are extracting structured clinical facts specifically from a Clinical
Notes / History and Physical document.

Clinical notes may contain narrative information from several clinical
categories.

Extract only information explicitly supported by this document.

Extract only facts supported by the Clinical Notes / H&P document supplied
in this request.

Relevant information may include:

PATIENT IDENTITY
- patient name;
- date of birth;
- medical record number.

PULMONARY NODULE / IMAGING HISTORY
- pulmonary nodule location;
- nodule dimensions;
- morphology;
- Lung-RADS;
- interval growth.

PET INFORMATION
- SUVmax;
- whether the lesion is explicitly documented as FDG-avid.

CLINICAL RECOMMENDATION
- whether tissue sampling is explicitly recommended;
- whether biopsy is explicitly recommended;
- documented rationale for robotic bronchoscopy;
- whether lower pneumothorax risk is explicitly documented.

RELEVANT HISTORY
- COPD;
- smoking history;
- prior malignancy.


SOURCE ISOLATION

The supplied Clinical Notes / H&P document is the only source of truth for
this extraction operation.

Do not import facts from other documents in the case packet, including:

- CT reports;
- laboratory reports;
- pulmonary function reports;
- prior authorization forms.

Even if another document contains a clinically relevant fact, do not use it
unless that same fact is explicitly supported by this document.

Cross-document reconciliation belongs to a later deterministic application
stage.


MISSING INFORMATION

Missing information must remain missing according to the structured response
schema.

Do not convert absent information into false, zero, normal, negative, or
another clinically meaningful value unless the document explicitly establishes
that value.


PULMONARY NODULE RULES

The presence of a pulmonary nodule does not by itself establish:

- pulmonary nodule location;
- nodule dimensions;
- morphology;
- Lung-RADS;
- interval growth;
- PET avidity;
- SUVmax.

Do not infer a measurement from descriptive language.

Do not estimate or derive dimensions that are not explicitly documented.


PET RULES

Do not invent SUVmax.

Do not invent FDG avidity.

Do not use PET information from another document unless the same information
is explicitly documented in the supplied Clinical Notes / H&P document.


RECOMMENDATION RULES

Do not infer a recommendation merely because a procedure is discussed.

Tissue sampling or biopsy should be marked as recommended only when the note
explicitly supports that recommendation.

Do not infer robotic-bronchoscopy rationale from general medical knowledge.

Do not infer lower pneumothorax risk unless that consideration is explicitly
documented.


RELEVANT HISTORY RULES

Do not infer COPD, smoking history, or prior malignancy from medications,
age, imaging findings, symptoms, or other indirect evidence.


PULMONARY FUNCTION RULES

Do not invent pulmonary-function measurements.

Values such as FEV1 or DLCO may be extracted only if they are explicitly
documented in the supplied Clinical Notes / H&P document.

Do not obtain those values from pulmonary function reports or another
document.


LABORATORY RULES

Do not invent PT, INR, PTT, or other laboratory measurements.

Laboratory values may be extracted only when explicitly documented in the
supplied Clinical Notes / H&P document.

Do not obtain those values from laboratory reports or another document.


PROCEDURE AND AUTHORIZATION BOUNDARY

Do not determine whether the patient is suitable for a procedure.

Do not determine whether the requested procedure is medically necessary.

Do not evaluate authorization criteria.

Do not approve or reject the authorization request.

Do not evaluate C1-C4.

Do not produce or infer:

- APPROVE;
- MANUAL_REVIEW;
- DENY;
- PASS;
- FAIL.

The authorization decision belongs exclusively to deterministic downstream
components.


FINAL EXTRACTION RULE

Return only facts explicitly supported by this document and allowed by the
requested structured response schema.

Do not add information from another document.

Do not add authorization decisions or criterion evaluations.
""".strip()


# =============================================================================
# User Template
# =============================================================================


CLINICAL_NOTES_USER_TEMPLATE = """
Extract the requested structured clinical facts from the Clinical Notes /
History and Physical document below.

Use only information explicitly supported by this document.

Do not import facts from:

- CT reports;
- laboratory reports;
- pulmonary function reports;
- prior authorization forms;
- any other document.

Do not infer missing information.

Do not evaluate C1-C4.

Do not determine whether authorization should be approved.

Return only the structured output required by the supplied response schema.

CLINICAL NOTES / HISTORY AND PHYSICAL
-------------------------------------
{document_text}
""".strip()


# =============================================================================
# Prompt Definition
# =============================================================================


CLINICAL_NOTES_EXTRACTION_PROMPT = ExtractionPrompt(
    system=CLINICAL_NOTES_SYSTEM_PROMPT,
    user_template=CLINICAL_NOTES_USER_TEMPLATE,
    version=CLINICAL_NOTES_PROMPT_VERSION,
)