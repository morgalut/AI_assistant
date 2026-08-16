"""
Structured extraction schema for a Prior Authorization request form.

This module defines the validated output expected when extracting information
from a document classified as:

    DocumentType.PRIOR_AUTH

Pipeline:

    01_Prior_Auth_Request_Form.pdf
                ↓
          DocumentParser
                ↓
         ParsedDocument
                ↓
        DocumentExtractor
                ↓
      PriorAuthExtraction
                ↓
        case normalization
                ↓
         ClinicalFacts


This schema represents facts explicitly available from the prior
authorization request document.

It does NOT:

- evaluate medical necessity;
- evaluate C1-C4;
- approve or deny authorization;
- infer information missing from the document;
- combine information from other documents;
- call an LLM;
- define provider-specific behavior.

Important:

    Missing information remains None.

An extraction implementation must not convert an absent value into:

    False
    0
    "NORMAL"
    "not present"

unless that value is explicitly established by the source document.
"""

from __future__ import annotations

from datetime import date

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


# =============================================================================
# Shared Base Model
# =============================================================================


class PriorAuthModel(BaseModel):
    """
    Strict immutable base model for prior-authorization extraction.

    extra="forbid":
        prevents unexpected LLM-generated fields from entering the pipeline.

    frozen=True:
        preserves extraction output as an immutable execution artifact.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Patient
# =============================================================================


class PriorAuthPatient(PriorAuthModel):
    """
    Patient identity as explicitly documented on the authorization request.

    These values are document-local.

    They are NOT yet the canonical patient identity because another document
    may contain a conflicting value.

    Cross-document identity comparison occurs later.
    """

    name: str | None = Field(
        default=None,
        description=(
            "Patient full name exactly as established by the "
            "prior-authorization request."
        ),
    )

    date_of_birth: date | None = Field(
        default=None,
        description=(
            "Patient date of birth only when explicitly documented as DOB/date "
            "of birth. Never derive it from age or another date."
        ),
    )

    mrn: str | None = Field(
        default=None,
        description=(
            "Medical Record Number only when explicitly identified as MRN or "
            "Medical Record Number. Never place Medicare ID/MBI, insurance "
            "member ID, beneficiary ID, policy number, authorization/tracking "
            "number, accession number, or document ID in this field."
        ),
    )

    member_id: str | None = Field(
        default=None,
        description=(
            "Insurance/member identifier when explicitly documented, including "
            "Medicare ID / Medicare Beneficiary Identifier (MBI). This value "
            "must remain separate from mrn."
        ),
    )


# =============================================================================
# Requesting Provider
# =============================================================================


class PriorAuthRequestingProvider(PriorAuthModel):
    """
    Information about the provider requesting authorization.

    This information is descriptive only.

    It does not determine whether authorization criteria are satisfied.
    """

    name: str | None = Field(
        default=None,
        description="Requesting provider name.",
    )

    npi: str | None = Field(
        default=None,
        description="National Provider Identifier when documented.",
    )

    specialty: str | None = Field(
        default=None,
        description="Requesting provider specialty when documented.",
    )

    phone: str | None = Field(
        default=None,
        description="Provider contact phone when documented.",
    )

    fax: str | None = Field(
        default=None,
        description="Provider fax number when documented.",
    )


# =============================================================================
# Facility
# =============================================================================


class PriorAuthFacility(PriorAuthModel):
    """
    Requested facility information.

    The facility is preserved separately from the requesting provider because
    they are conceptually different entities.
    """

    name: str | None = Field(
        default=None,
        description="Requested facility name.",
    )

    location: str | None = Field(
        default=None,
        description="Facility location/address when documented.",
    )


# =============================================================================
# Requested Procedure
# =============================================================================


class PriorAuthProcedure(PriorAuthModel):
    """
    Procedure requested by the authorization form.

    This is a description of the request.

    It does NOT determine whether the procedure is clinically appropriate.
    """

    procedure_name: str | None = Field(
        default=None,
        description="Requested procedure name.",
    )

    cpt_codes: tuple[str, ...] = Field(
        default_factory=tuple,
        description="CPT procedure codes explicitly listed on the request.",
    )

    diagnosis_codes: tuple[str, ...] = Field(
        default_factory=tuple,
        description=(
            "Diagnosis/ICD codes explicitly listed on the request."
        ),
    )

    requested_date: date | None = Field(
        default=None,
        description="Requested procedure/service date when documented.",
    )

    @field_validator(
        "cpt_codes",
        "diagnosis_codes",
        mode="before",
    )
    @classmethod
    def normalize_code_collections(
        cls,
        value: object,
    ) -> object:
        """
        Normalize list-based structured LLM output into immutable tuples.

        This is representation normalization only.

        The validator deliberately does not:

        - validate clinical meaning;
        - infer missing codes;
        - rewrite one code into another.
        """

        if value is None:
            return ()

        if isinstance(
            value,
            list,
        ):
            return tuple(value)

        return value


# =============================================================================
# Authorization Information
# =============================================================================


class PriorAuthRequestDetails(PriorAuthModel):
    """
    Administrative information describing the authorization request.

    These fields may be useful for case identity, audit, and API responses but
    must not themselves become medical approval criteria unless explicitly
    introduced into the deterministic policy.
    """

    authorization_number: str | None = Field(
        default=None,
        description=(
            "Authorization/request identifier when present on the form."
        ),
    )

    request_type: str | None = Field(
        default=None,
        description=(
            "Request type, for example prior authorization, when documented."
        ),
    )

    urgency: str | None = Field(
        default=None,
        description=(
            "Administrative urgency designation exactly as documented."
        ),
    )

    submission_date: date | None = Field(
        default=None,
        description="Request submission date when documented.",
    )


# =============================================================================
# Root Extraction Schema
# =============================================================================


class PriorAuthExtraction(PriorAuthModel):
    """
    Complete structured representation of one Prior Authorization request.

    This is the response schema supplied to DocumentExtractor for a document
    classified as PRIOR_AUTH.

    Example:

        PriorAuthExtraction(
            patient=PriorAuthPatient(...),
            procedure=PriorAuthProcedure(...),
            requesting_provider=PriorAuthRequestingProvider(...),
            facility=PriorAuthFacility(...),
            request=PriorAuthRequestDetails(...),
        )

    Important architectural distinction:

        PriorAuthExtraction
            !=
        ClinicalFacts

    PriorAuthExtraction represents what this one document says.

    ClinicalFacts represents canonical case-level information assembled after
    all relevant documents have been extracted and consistency checked.
    """

    patient: PriorAuthPatient = Field(
        default_factory=PriorAuthPatient,
    )

    procedure: PriorAuthProcedure = Field(
        default_factory=PriorAuthProcedure,
    )

    requesting_provider: PriorAuthRequestingProvider = Field(
        default_factory=PriorAuthRequestingProvider,
    )

    facility: PriorAuthFacility = Field(
        default_factory=PriorAuthFacility,
    )

    request: PriorAuthRequestDetails = Field(
        default_factory=PriorAuthRequestDetails,
    )