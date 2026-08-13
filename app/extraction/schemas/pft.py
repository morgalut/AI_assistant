"""
Structured extraction schema for pulmonary-function-test reports.

This module defines the structured output expected when extracting information
from a pulmonary function test (PFT) document.

Pipeline:

    05_Pulmonary_Function_Tests.pdf
                ↓
          DocumentParser
                ↓
         ParsedDocument
                ↓
        DocumentExtractor
                ↓
    PulmonaryFunctionExtraction
                ↓
      normalization / validation
                ↓
          ClinicalFacts
                ↓
             Evidence
                ↓
               C4


Architectural responsibility
----------------------------

This schema represents facts explicitly documented by one PFT report.

Decision-relevant values currently include:

    FEV1 percent predicted
    DLCO percent predicted

The report may also explicitly contain a statement concerning expected
tolerance of a bronchoscopic procedure. Such a statement may be extracted
when it is genuinely present in the document.

The extraction layer does NOT:

- determine whether FEV1 is sufficient;
- determine whether DLCO is sufficient;
- compare measurements against C4 thresholds;
- calculate surgical risk;
- calculate postoperative predicted FEV1;
- calculate postoperative predicted DLCO;
- infer procedure tolerance from numeric values;
- evaluate C4;
- make an authorization decision.

Important invariant:

    Missing information remains None.

For example:

    fev1_percent_predicted = None

means the source document did not establish that value.

It must never silently become:

    0.0

Likewise:

    procedure_tolerated = None

means that no explicit conclusion was established.

It must not be inferred from apparently favorable numeric measurements.
"""

from __future__ import annotations

from datetime import date

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


# =============================================================================
# Shared Base Model
# =============================================================================


class PulmonaryFunctionModel(BaseModel):
    """
    Strict immutable base model for PFT extraction data.

    extra="forbid":
        Provider-specific or unexpected fields cannot silently enter the
        extraction contract.

    frozen=True:
        Extraction output represents a stable snapshot of the source
        document.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# =============================================================================
# Patient Identity
# =============================================================================


class PulmonaryFunctionPatient(PulmonaryFunctionModel):
    """
    Patient identity explicitly documented in the PFT report.

    Identity is still document-local here.

    Agreement between this identity and identities found in the PA request,
    clinical notes, CT, and laboratory report is evaluated later by the
    consistency layer.
    """

    name: str | None = Field(
        default=None,
        description=(
            "Patient full name when explicitly documented in the PFT report."
        ),
    )

    date_of_birth: date | None = Field(
        default=None,
        description=(
            "Patient date of birth when explicitly documented."
        ),
    )

    mrn: str | None = Field(
        default=None,
        description=(
            "Medical Record Number when explicitly documented."
        ),
    )


# =============================================================================
# Pulmonary Measurements
# =============================================================================


class PulmonaryFunctionMeasurements(PulmonaryFunctionModel):
    """
    Decision-relevant measurements explicitly established by the PFT report.

    Values are represented numerically so deterministic downstream logic can
    compare them against configured criteria.

    Example:

        FEV1 = 62% predicted
        DLCO = 58% predicted

    becomes:

        fev1_percent_predicted = 62.0
        dlco_percent_predicted = 58.0

    No PASS / FAIL interpretation occurs here.
    """

    fev1_percent_predicted: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Documented FEV1 percentage of predicted value."
        ),
    )

    dlco_percent_predicted: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Documented DLCO percentage of predicted value."
        ),
    )


# =============================================================================
# Explicit Clinical Interpretation
# =============================================================================


class PulmonaryFunctionInterpretation(PulmonaryFunctionModel):
    """
    Explicit interpretation statements documented in the PFT report.

    `procedure_tolerated` is deliberately optional.

    True:
        the source explicitly documents that the relevant bronchoscopic
        procedure is expected to be tolerated.

    False:
        the source explicitly documents that it is not expected to be
        tolerated.

    None:
        the source does not establish either conclusion.

    This value must NOT be inferred by the extractor from FEV1 or DLCO.
    """

    procedure_tolerated: bool | None = Field(
        default=None,
        description=(
            "Explicitly documented procedural-tolerance conclusion. "
            "Must remain None when the report does not establish one."
        ),
    )

    interpretation_text: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Relevant source-supported PFT interpretation text when present. "
            "This field records the documented interpretation; it must not "
            "contain a new medical conclusion generated by the extractor."
        ),
    )


# =============================================================================
# Report Context
# =============================================================================


class PulmonaryFunctionReportContext(PulmonaryFunctionModel):
    """
    Metadata explicitly documented by the PFT report.

    These values may support provenance and consistency checking but do not
    themselves determine C4.
    """

    test_date: date | None = Field(
        default=None,
        description=(
            "Date on which pulmonary function testing was performed when "
            "explicitly documented."
        ),
    )

    report_date: date | None = Field(
        default=None,
        description=(
            "PFT report date when explicitly documented."
        ),
    )


# =============================================================================
# Root Extraction Schema
# =============================================================================


class PulmonaryFunctionExtraction(PulmonaryFunctionModel):
    """
    Complete structured extraction from one pulmonary-function-test report.

    Example:

        PulmonaryFunctionExtraction(
            patient=PulmonaryFunctionPatient(
                name="Margaret A. Johnson",
                mrn="847291",
            ),
            measurements=PulmonaryFunctionMeasurements(
                fev1_percent_predicted=62.0,
                dlco_percent_predicted=58.0,
            ),
        )

    Important architectural distinction:

        PulmonaryFunctionExtraction

    represents:

        facts observed in one PFT document

    whereas:

        ClinicalFacts.pulmonary_function

    represents:

        canonical case-level pulmonary facts accepted by the application
        pipeline.

    And:

        CriterionResult(C4)

    represents:

        the deterministic evaluation of those facts against configured
        policy.

    These three concepts must remain separate.
    """

    patient: PulmonaryFunctionPatient = Field(
        default_factory=PulmonaryFunctionPatient,
    )

    measurements: PulmonaryFunctionMeasurements = Field(
        default_factory=PulmonaryFunctionMeasurements,
    )

    interpretation: PulmonaryFunctionInterpretation = Field(
        default_factory=PulmonaryFunctionInterpretation,
    )

    report: PulmonaryFunctionReportContext = Field(
        default_factory=PulmonaryFunctionReportContext,
    )