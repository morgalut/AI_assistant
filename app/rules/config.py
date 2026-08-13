"""
Typed configuration models for the Prior Authorization rule engine.

This module converts:

    config/rules.yaml
            ↓
        YAML dictionary
            ↓
    Pydantic validation
            ↓
        RuleConfig

The rule engine must depend on RuleConfig rather than directly accessing
unvalidated YAML dictionaries.

This module does NOT:

- evaluate C1-C4;
- inspect ClinicalFacts;
- make authorization decisions;
- call an LLM;
- parse medical documents.

Its only responsibility is rule configuration loading and validation.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Shared configuration
# ---------------------------------------------------------------------------


class StrictConfigModel(BaseModel):
    """
    Base model for rule configuration.

    extra="forbid" is intentional.

    A misspelled configuration key should fail application startup instead
    of being silently ignored.

    frozen=True prevents business logic from mutating policy configuration
    during execution.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


# ---------------------------------------------------------------------------
# Rule-set metadata
# ---------------------------------------------------------------------------


class DecisionStatesConfig(StrictConfigModel):
    """External names of the supported decision states."""

    approve: str
    manual_review: str


class RuleSetMetadata(StrictConfigModel):
    """Metadata identifying the active rule set."""

    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    decision_states: DecisionStatesConfig


# ---------------------------------------------------------------------------
# C1 - Suspicious nodule
# ---------------------------------------------------------------------------


class PETRuleConfig(StrictConfigModel):
    """PET threshold used as one possible suspicious-lesion signal."""

    suv_max_suspicious_threshold: float = Field(
        ge=0,
    )


class SuspiciousNoduleRuleConfig(StrictConfigModel):
    """Configuration for criterion C1."""

    enabled: bool = True

    accepted_lung_rads: tuple[str, ...] = ()

    suspicious_morphology: tuple[str, ...] = ()

    pet: PETRuleConfig

    require_any_supporting_signal: bool = True


# ---------------------------------------------------------------------------
# C2 - Tissue sampling
# ---------------------------------------------------------------------------


class TissueSamplingRuleConfig(StrictConfigModel):
    """Configuration for criterion C2."""

    enabled: bool = True

    require_explicit_recommendation: bool = True

    accepted_recommendation_fields: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# C3 - Procedure alignment
# ---------------------------------------------------------------------------


class ProcedureAlignmentRuleConfig(StrictConfigModel):
    """Configuration for criterion C3."""

    enabled: bool = True

    supported_procedures: tuple[str, ...] = ()

    supported_cpt_codes: tuple[str, ...] = ()

    require_procedure_rationale: bool = True

    accepted_rationale_signals: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# C4 - Pulmonary function
# ---------------------------------------------------------------------------


class PulmonaryFunctionRuleConfig(StrictConfigModel):
    """Pulmonary-function configuration used by criterion C4."""

    require_fev1: bool = True

    fev1_min_percent_predicted: float = Field(
        ge=0,
    )

    require_documented_tolerance: bool = False

    require_dlco: bool = True

    dlco_min_percent_predicted: float | None = Field(
        default=None,
        ge=0,
    )


# ---------------------------------------------------------------------------
# C4 - Coagulation
# ---------------------------------------------------------------------------


class NumericRangeConfig(StrictConfigModel):
    """
    Inclusive numeric range.

    Used for PT, INR and PTT prototype thresholds.
    """

    min: float = Field(ge=0)
    max: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_range(self) -> "NumericRangeConfig":
        """
        Reject invalid configuration such as:

            min: 13.5
            max: 11.0
        """

        if self.min > self.max:
            raise ValueError(
                f"Invalid numeric range: min={self.min} > max={self.max}"
            )

        return self

    def contains(self, value: float) -> bool:
        """Return True when value is inside the inclusive range."""

        return self.min <= value <= self.max


class CoagulationRuleConfig(StrictConfigModel):
    """Coagulation configuration used by criterion C4."""

    require_pt: bool = True
    require_inr: bool = True
    require_ptt: bool = True

    pt_seconds: NumericRangeConfig
    inr: NumericRangeConfig
    ptt_seconds: NumericRangeConfig


class PreprocedureSuitabilityRuleConfig(StrictConfigModel):
    """Complete configuration for criterion C4."""

    enabled: bool = True

    pulmonary_function: PulmonaryFunctionRuleConfig

    coagulation: CoagulationRuleConfig


# ---------------------------------------------------------------------------
# Criteria configuration
# ---------------------------------------------------------------------------


class CriteriaConfig(StrictConfigModel):
    """
    Complete configuration for C1-C4.

    Names intentionally match config/rules.yaml.
    """

    c1_suspicious_nodule: SuspiciousNoduleRuleConfig

    c2_tissue_sampling: TissueSamplingRuleConfig

    c3_procedure_alignment: ProcedureAlignmentRuleConfig

    c4_preprocedure_suitability: PreprocedureSuitabilityRuleConfig


# ---------------------------------------------------------------------------
# Consistency configuration
# ---------------------------------------------------------------------------


class IdentityConsistencyConfig(StrictConfigModel):
    """Fields used for cross-document identity checking."""

    material_fields: tuple[str, ...] = ()
    warning_fields: tuple[str, ...] = ()


class ConsistencyConfig(StrictConfigModel):
    """Cross-document consistency policy."""

    identity: IdentityConsistencyConfig

    material_conflict_blocks_approval: bool = True


# ---------------------------------------------------------------------------
# Missing evidence
# ---------------------------------------------------------------------------


class MissingEvidenceConfig(StrictConfigModel):
    """
    Behavior when required evidence cannot be established.

    criterion_state should currently be UNKNOWN.

    We preserve it in configuration because it makes the prototype policy
    explicit and inspectable.
    """

    criterion_state: str = "UNKNOWN"

    automatic_approval_allowed: bool = False


# ---------------------------------------------------------------------------
# Decision policy
# ---------------------------------------------------------------------------


class DecisionPolicyConfig(StrictConfigModel):
    """Final deterministic decision policy."""

    approve_requires_all_criteria_pass: bool = True

    approve_requires_no_material_conflict: bool = True

    unknown_routes_to_manual_review: bool = True

    failed_criterion_routes_to_manual_review: bool = True

    material_conflict_routes_to_manual_review: bool = True

    deny_enabled: bool = False


# ---------------------------------------------------------------------------
# Root configuration
# ---------------------------------------------------------------------------


class RuleConfig(StrictConfigModel):
    """
    Root configuration consumed by the deterministic rule engine.
    """

    rule_set: RuleSetMetadata

    criteria: CriteriaConfig

    consistency: ConsistencyConfig

    missing_evidence: MissingEvidenceConfig

    decision: DecisionPolicyConfig

    @property
    def rule_version(self) -> str:
        """
        Stable version identifier suitable for DecisionResult.

        Example:

            pa-robotic-transbronchial-biopsy:1.0
        """

        return f"{self.rule_set.id}:{self.rule_set.version}"


# ---------------------------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------------------------


class RuleConfigError(RuntimeError):
    """
    Raised when rule configuration cannot be loaded.

    Infrastructure/startup code can catch this exception and fail startup
    cleanly instead of allowing an invalid policy into the rule engine.
    """


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


DEFAULT_RULES_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "rules.yaml"
)


def load_rule_config(
    path: Path | str = DEFAULT_RULES_PATH,
) -> RuleConfig:
    """
    Load and validate the deterministic rule configuration.

    Processing:

        filesystem
            ↓
        YAML
            ↓
        Python mapping
            ↓
        RuleConfig.model_validate(...)
            ↓
        strongly typed immutable configuration

    Raises:
        RuleConfigError:
            File missing, unreadable, malformed YAML, or schema validation
            failure.
    """

    config_path = Path(path)

    if not config_path.is_file():
        raise RuleConfigError(
            f"Rule configuration file does not exist: {config_path}"
        )

    try:
        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            raw_config = yaml.safe_load(file)

    except (OSError, yaml.YAMLError) as exc:
        raise RuleConfigError(
            f"Unable to read rule configuration: {config_path}"
        ) from exc

    if not isinstance(raw_config, dict):
        raise RuleConfigError(
            "Rule configuration root must be a YAML mapping."
        )

    try:
        return RuleConfig.model_validate(raw_config)

    except Exception as exc:
        raise RuleConfigError(
            f"Invalid rule configuration: {config_path}"
        ) from exc