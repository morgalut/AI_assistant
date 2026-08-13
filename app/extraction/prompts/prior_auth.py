"""
Extraction prompt for Prior Authorization request forms.

This module defines the document-specific extraction instructions for:

    DocumentType.PRIOR_AUTH_REQUEST

Pipeline:

    Prior Authorization PDF
            ↓
        ParsedDocument
            ↓
    PRIOR_AUTH_EXTRACTION_PROMPT
            ↓
      LLMDocumentExtractor
            ↓
    PriorAuthExtraction
            ↓
    ClinicalFacts assembly

The prompt is intentionally document-specific.

Its responsibility is to extract request and patient facts explicitly
documented in the Prior Authorization request form.

It must NOT:

- approve the authorization request;
- reject the authorization request;
- evaluate C1-C4;
- decide whether the procedure is medically necessary;
- interpret CT findings;
- infer pulmonary-function suitability;
- evaluate coagulation values;
- invent missing CPT or diagnosis codes;
- infer undocumented patient information.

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


PRIOR_AUTH_PROMPT_VERSION = "1"


# =============================================================================
# System Prompt
# =============================================================================


PRIOR_AUTH_SYSTEM_PROMPT = f"""
{BASE_EXTRACTION_SYSTEM_PROMPT}

You are extracting facts specifically from a Prior Authorization request form.

Extract only information explicitly documented in this request form.

Relevant information may include:

- patient name;
- date of birth;
- medical record number;
- requested procedure name;
- CPT codes;
- diagnosis codes;
- requested procedure date;
- requesting physician;
- requested facility.

Important extraction rules:

1. Preserve identifiers and medical codes exactly as documented when possible.

2. Do not infer a CPT code from a procedure description.

3. Do not infer a diagnosis code from clinical narrative.

4. Do not infer a procedure name from a CPT code unless the document itself
   provides that relationship.

5. Do not decide whether the requested procedure is appropriate.

6. Do not determine whether authorization criteria are satisfied.

7. Do not use facts from other medical documents.

8. If a requested field is absent, use the missing-value representation
   allowed by the structured response schema.

9. Do not convert missing information into false, zero, normal, or another
   clinically meaningful value.

The structured response must describe only what the Prior Authorization
request form establishes.
""".strip()


# =============================================================================
# User Template
# =============================================================================


PRIOR_AUTH_USER_TEMPLATE = """
Extract the structured Prior Authorization request information from the
document below.

The document may contain patient identifiers, procedure information,
medical codes, provider information, dates, and facility information.

Extract only values explicitly supported by this document.

Do not determine whether the authorization should be approved.

PRIOR AUTHORIZATION REQUEST FORM
--------------------------------
{document_text}
""".strip()


# =============================================================================
# Prompt Definition
# =============================================================================


PRIOR_AUTH_EXTRACTION_PROMPT = ExtractionPrompt(
    system=PRIOR_AUTH_SYSTEM_PROMPT,
    user_template=PRIOR_AUTH_USER_TEMPLATE,
    version=PRIOR_AUTH_PROMPT_VERSION,
)