"""
medical-review/app/rules/approval.py
Deterministic Prior Authorization approval rules.

This module contains the core business logic for the current assignment.

Responsibilities:

    ClinicalFacts
        +
    EvidenceCollection
        +
    ConsistencyResult
        +
    RuleConfig
        ↓
    C1 / C2 / C3 / C4
        ↓
    CriteriaResult
        ↓
    DecisionResult

This module MUST remain deterministic.

It must NOT:

- call an LLM;
- parse PDFs;
- generate the final natural-language reason;
- depend on FastAPI;
- depend on OpenAI/Anthropic;
- access files directly;
- mutate rule configuration.

Important architectural invariant:

    Same validated facts
    + same consistency result
    + same rule version
    =
    same DecisionResult.
"""

from __future__ import annotations

from app.domain.case import ConsistencyResult
from app.domain.criteria import (
    CriteriaResult,
    CriterionCode,
    CriterionResult,
    CriterionState,
)
from app.domain.decisions import (
    DecisionCause,
    DecisionResult,
    DecisionStatus,
)
from app.domain.evidence import EvidenceCollection
from app.domain.facts import ClinicalFacts
from app.rules.config import RuleConfig


# =============================================================================
# Helpers
# =============================================================================


def _normalize_text(value: str | None) -> str:
    """
    Normalize text for deterministic case-insensitive comparisons.

    This is intentionally simple.

    More complex semantic normalization belongs in the extraction /
    normalization layer, not inside the rule engine.
    """

    if value is None:
        return ""

    return " ".join(
        value.strip().lower().split()
    )


def _evidence_ids_for_fields(
    evidence: EvidenceCollection,
    *fields: str,
) -> list[str]:
    """
    Return evidence IDs associated with one or more canonical fields.

    Evidence references are attached to CriterionResult so the decision
    remains traceable.

    Duplicate IDs are removed while preserving deterministic order.
    """

    result: list[str] = []
    seen: set[str] = set()

    for field in fields:
        for fact in evidence.get_by_field(field):
            if fact.evidence_id in seen:
                continue

            seen.add(fact.evidence_id)
            result.append(fact.evidence_id)

    return result


def _contains_any_signal(
    text: str | None,
    signals: tuple[str, ...],
) -> bool:
    """
    Determine whether normalized text contains one of the configured signals.

    This is deterministic string matching.

    Semantic interpretation should already have happened during extraction.
    """

    normalized_text = _normalize_text(text)

    if not normalized_text:
        return False

    return any(
        _normalize_text(signal) in normalized_text
        for signal in signals
    )


# =============================================================================
# C1 — Suspicious Pulmonary Nodule
# =============================================================================


def evaluate_c1_suspicious_nodule(
    facts: ClinicalFacts,
    evidence: EvidenceCollection,
    config: RuleConfig,
) -> CriterionResult:
    """
    Evaluate C1:

        Suspicious pulmonary nodule requiring further investigation.

    Evaluation priority:

        1. Lung-RADS, when explicitly available.
        2. Suspicious morphology.
        3. PET SUVmax / FDG avidity.

    Important behavior:

        Missing evidence -> UNKNOWN

        Explicit non-suspicious Lung-RADS -> FAIL

        Suspicious evidence -> PASS

    Lung-RADS receives priority because it is an explicit structured
    radiology classification.

    This makes the synthetic T05 test deterministic:

        Lung-RADS 2
            ↓
        C1 = FAIL
    """

    rule = config.criteria.c1_suspicious_nodule

    evidence_ids = _evidence_ids_for_fields(
        evidence,
        "nodule.lung_rads",
        "nodule.morphology",
        "pet.suv_max",
        "pet.fdg_avid",
    )

    lung_rads = _normalize_text(
        facts.nodule.lung_rads
    ).upper()

    accepted_lung_rads = {
        item.upper()
        for item in rule.accepted_lung_rads
    }

    # ---------------------------------------------------------------------
    # Strong explicit classification
    # ---------------------------------------------------------------------

    if lung_rads:
        if lung_rads in accepted_lung_rads:
            return CriterionResult(
                criterion=CriterionCode.C1,
                state=CriterionState.PASS,
                evidence_ids=evidence_ids,
                reason=(
                    f"Documented Lung-RADS category {lung_rads} "
                    "supports a suspicious pulmonary nodule."
                ),
            )

        return CriterionResult(
            criterion=CriterionCode.C1,
            state=CriterionState.FAIL,
            evidence_ids=evidence_ids,
            reason=(
                f"Documented Lung-RADS category {lung_rads} does not "
                "satisfy the configured suspicious-nodule criteria."
            ),
        )

    # ---------------------------------------------------------------------
    # Morphology fallback
    # ---------------------------------------------------------------------

    morphology = {
        _normalize_text(item)
        for item in facts.nodule.morphology
    }

    configured_morphology = {
        _normalize_text(item)
        for item in rule.suspicious_morphology
    }

    morphology_match = bool(
        morphology.intersection(configured_morphology)
    )

    # ---------------------------------------------------------------------
    # PET fallback
    # ---------------------------------------------------------------------

    suv_max = facts.pet.suv_max

    suv_suspicious = (
        suv_max is not None
        and suv_max
        > rule.pet.suv_max_suspicious_threshold
    )

    fdg_avid = facts.pet.fdg_avid is True

    if morphology_match or suv_suspicious or fdg_avid:
        return CriterionResult(
            criterion=CriterionCode.C1,
            state=CriterionState.PASS,
            evidence_ids=evidence_ids,
            reason=(
                "Available imaging or PET evidence supports a suspicious "
                "pulmonary nodule requiring further evaluation."
            ),
        )

    # ---------------------------------------------------------------------
    # No usable evidence
    # ---------------------------------------------------------------------

    has_any_candidate_evidence = bool(
        morphology
        or suv_max is not None
        or facts.pet.fdg_avid is not None
    )

    if not has_any_candidate_evidence:
        return CriterionResult(
            criterion=CriterionCode.C1,
            state=CriterionState.UNKNOWN,
            evidence_ids=evidence_ids,
            reason=(
                "Insufficient imaging evidence is available to determine "
                "whether the pulmonary nodule satisfies the suspicious "
                "nodule criterion."
            ),
        )

    return CriterionResult(
        criterion=CriterionCode.C1,
        state=CriterionState.FAIL,
        evidence_ids=evidence_ids,
        reason=(
            "Available imaging evidence does not satisfy the configured "
            "suspicious-nodule criteria."
        ),
    )


# =============================================================================
# C2 — Tissue Sampling Recommended
# =============================================================================


def evaluate_c2_tissue_sampling(
    facts: ClinicalFacts,
    evidence: EvidenceCollection,
    config: RuleConfig,
) -> CriterionResult:
    """
    Evaluate C2:

        Explicit medical recommendation for tissue sampling / biopsy.

    Behavior:

        True  -> PASS
        False -> FAIL
        None  -> UNKNOWN

    A suspicious lesion by itself does not satisfy C2.

    The recommendation must be explicitly documented.
    """

    rule = config.criteria.c2_tissue_sampling

    evidence_ids = _evidence_ids_for_fields(
        evidence,
        "recommendation.tissue_sampling_recommended",
        "recommendation.biopsy_recommended",
    )

    tissue_sampling = (
        facts.recommendation.tissue_sampling_recommended
    )

    biopsy = facts.recommendation.biopsy_recommended

    if tissue_sampling is True or biopsy is True:
        return CriterionResult(
            criterion=CriterionCode.C2,
            state=CriterionState.PASS,
            evidence_ids=evidence_ids,
            reason=(
                "The submitted documentation explicitly recommends "
                "tissue sampling or biopsy."
            ),
        )

    if tissue_sampling is False or biopsy is False:
        return CriterionResult(
            criterion=CriterionCode.C2,
            state=CriterionState.FAIL,
            evidence_ids=evidence_ids,
            reason=(
                "The available documentation does not support an explicit "
                "recommendation for tissue sampling."
            ),
        )

    return CriterionResult(
        criterion=CriterionCode.C2,
        state=CriterionState.UNKNOWN,
        evidence_ids=evidence_ids,
        reason=(
            "No reliable explicit tissue-sampling recommendation was "
            "identified in the available evidence."
        ),
    )


# =============================================================================
# C3 — Procedure Alignment
# =============================================================================


def evaluate_c3_procedure_alignment(
    facts: ClinicalFacts,
    evidence: EvidenceCollection,
    config: RuleConfig,
) -> CriterionResult:
    """
    Evaluate C3:

        Requested procedure must align with the documented clinical condition.

    The current prototype evaluates:

        1. requested procedure exists;
        2. procedure is supported by this rule set;
        3. CPT codes do not contradict the configured procedure set;
        4. documented clinical rationale exists;
        5. rationale contains at least one configured supporting signal.

    Missing procedure/rationale -> UNKNOWN.

    Explicit unsupported procedure -> FAIL.
    """

    rule = config.criteria.c3_procedure_alignment

    evidence_ids = _evidence_ids_for_fields(
        evidence,
        "request.procedure_name",
        "request.cpt_codes",
        "recommendation.robotic_bronchoscopy_rationale",
        "recommendation.lower_pneumothorax_risk_documented",
        "history.copd_documented",
    )

    requested_procedure = _normalize_text(
        facts.request.procedure_name
    )

    supported_procedures = {
        _normalize_text(item)
        for item in rule.supported_procedures
    }

    # ---------------------------------------------------------------------
    # Procedure required
    # ---------------------------------------------------------------------

    if not requested_procedure:
        return CriterionResult(
            criterion=CriterionCode.C3,
            state=CriterionState.UNKNOWN,
            evidence_ids=evidence_ids,
            reason=(
                "The requested procedure could not be reliably established."
            ),
        )

    # ---------------------------------------------------------------------
    # Procedure compatibility
    # ---------------------------------------------------------------------

    if requested_procedure not in supported_procedures:
        return CriterionResult(
            criterion=CriterionCode.C3,
            state=CriterionState.FAIL,
            evidence_ids=evidence_ids,
            reason=(
                "The requested procedure is not supported by the active "
                "Prior Authorization rule set."
            ),
        )

    # ---------------------------------------------------------------------
    # CPT compatibility
    # ---------------------------------------------------------------------

    request_codes = {
        code.strip()
        for code in facts.request.cpt_codes
        if code.strip()
    }

    supported_codes = set(
        rule.supported_cpt_codes
    )

    if (
        request_codes
        and supported_codes
        and not request_codes.intersection(supported_codes)
    ):
        return CriterionResult(
            criterion=CriterionCode.C3,
            state=CriterionState.FAIL,
            evidence_ids=evidence_ids,
            reason=(
                "The submitted CPT codes do not align with the configured "
                "procedure rule set."
            ),
        )

    # ---------------------------------------------------------------------
    # Rationale
    # ---------------------------------------------------------------------

    if not rule.require_procedure_rationale:
        return CriterionResult(
            criterion=CriterionCode.C3,
            state=CriterionState.PASS,
            evidence_ids=evidence_ids,
            reason=(
                "The requested procedure matches the supported procedure "
                "configuration."
            ),
        )

    rationale = (
        facts.recommendation.robotic_bronchoscopy_rationale
    )

    if not rationale:
        # A structured explicit fact can still establish one important part
        # of the rationale.
        if (
            facts.recommendation
            .lower_pneumothorax_risk_documented
            is True
        ):
            return CriterionResult(
                criterion=CriterionCode.C3,
                state=CriterionState.PASS,
                evidence_ids=evidence_ids,
                reason=(
                    "The requested procedure is supported and reduced "
                    "pneumothorax risk is explicitly documented."
                ),
            )

        return CriterionResult(
            criterion=CriterionCode.C3,
            state=CriterionState.UNKNOWN,
            evidence_ids=evidence_ids,
            reason=(
                "The requested procedure is recognized, but sufficient "
                "clinical rationale for the robotic approach is unavailable."
            ),
        )

    rationale_supported = _contains_any_signal(
        rationale,
        rule.accepted_rationale_signals,
    )

    if rationale_supported:
        return CriterionResult(
            criterion=CriterionCode.C3,
            state=CriterionState.PASS,
            evidence_ids=evidence_ids,
            reason=(
                "The requested robotic biopsy procedure is supported by "
                "the documented clinical rationale."
            ),
        )

    return CriterionResult(
        criterion=CriterionCode.C3,
        state=CriterionState.UNKNOWN,
        evidence_ids=evidence_ids,
        reason=(
            "Procedure rationale is documented, but the available normalized "
            "evidence does not clearly establish one of the configured "
            "procedure-alignment signals."
        ),
    )


# =============================================================================
# C4 — Pre-Procedure Suitability
# =============================================================================


def evaluate_c4_preprocedure_suitability(
    facts: ClinicalFacts,
    evidence: EvidenceCollection,
    config: RuleConfig,
) -> CriterionResult:
    """
    Evaluate C4:

        Available pre-procedure evidence must identify no clear blocker.

    This criterion combines:

        Pulmonary function
            FEV1
            DLCO
            optional documented tolerance

        Coagulation
            PT
            INR
            PTT

    Evaluation precedence:

        explicit blocker
            -> FAIL

        otherwise missing required evidence
            -> UNKNOWN

        otherwise
            -> PASS

    This distinction is important.

    Example:

        INR = 2.8
        DLCO missing

    There is already an explicit blocker.

    Therefore C4 = FAIL rather than UNKNOWN.
    """

    rule = (
        config.criteria
        .c4_preprocedure_suitability
    )

    pulmonary = rule.pulmonary_function
    coagulation_rule = rule.coagulation

    evidence_ids = _evidence_ids_for_fields(
        evidence,
        "pulmonary_function.fev1_percent_predicted",
        "pulmonary_function.dlco_percent_predicted",
        "pulmonary_function.procedure_tolerated",
        "coagulation.pt_seconds",
        "coagulation.inr",
        "coagulation.ptt_seconds",
    )

    missing: list[str] = []
    blockers: list[str] = []

    # ---------------------------------------------------------------------
    # FEV1
    # ---------------------------------------------------------------------

    fev1 = facts.pulmonary_function.fev1_percent_predicted

    if fev1 is None:
        if pulmonary.require_fev1:
            missing.append("FEV1")

    else:
        # Assignment/design requirement:
        #
        #     FEV1 > 60%
        #
        # not >= 60%.
        if fev1 <= pulmonary.fev1_min_percent_predicted:
            blockers.append(
                (
                    f"FEV1 {fev1}% does not exceed the configured "
                    f"{pulmonary.fev1_min_percent_predicted}% threshold"
                )
            )

    # ---------------------------------------------------------------------
    # DLCO
    # ---------------------------------------------------------------------

    dlco = facts.pulmonary_function.dlco_percent_predicted

    if dlco is None:
        if pulmonary.require_dlco:
            missing.append("DLCO")

    elif (
        pulmonary.dlco_min_percent_predicted is not None
        and dlco < pulmonary.dlco_min_percent_predicted
    ):
        blockers.append(
            (
                f"DLCO {dlco}% is below the configured "
                f"{pulmonary.dlco_min_percent_predicted}% threshold"
            )
        )

    # ---------------------------------------------------------------------
    # Explicit procedure tolerance
    # ---------------------------------------------------------------------

    tolerance = facts.pulmonary_function.procedure_tolerated

    if pulmonary.require_documented_tolerance:
        if tolerance is None:
            missing.append("documented pulmonary procedure tolerance")

        elif tolerance is False:
            blockers.append(
                "Pulmonary testing explicitly indicates inadequate "
                "procedure tolerance"
            )

    # ---------------------------------------------------------------------
    # PT
    # ---------------------------------------------------------------------

    pt = facts.coagulation.pt_seconds

    if pt is None:
        if coagulation_rule.require_pt:
            missing.append("PT")

    elif not coagulation_rule.pt_seconds.contains(pt):
        blockers.append(
            (
                f"PT {pt}s is outside the configured range "
                f"{coagulation_rule.pt_seconds.min}-"
                f"{coagulation_rule.pt_seconds.max}s"
            )
        )

    # ---------------------------------------------------------------------
    # INR
    # ---------------------------------------------------------------------

    inr = facts.coagulation.inr

    if inr is None:
        if coagulation_rule.require_inr:
            missing.append("INR")

    elif not coagulation_rule.inr.contains(inr):
        blockers.append(
            (
                f"INR {inr} is outside the configured range "
                f"{coagulation_rule.inr.min}-"
                f"{coagulation_rule.inr.max}"
            )
        )

    # ---------------------------------------------------------------------
    # PTT
    # ---------------------------------------------------------------------

    ptt = facts.coagulation.ptt_seconds

    if ptt is None:
        if coagulation_rule.require_ptt:
            missing.append("PTT")

    elif not coagulation_rule.ptt_seconds.contains(ptt):
        blockers.append(
            (
                f"PTT {ptt}s is outside the configured range "
                f"{coagulation_rule.ptt_seconds.min}-"
                f"{coagulation_rule.ptt_seconds.max}s"
            )
        )

    # ---------------------------------------------------------------------
    # Explicit blockers have priority
    # ---------------------------------------------------------------------

    if blockers:
        return CriterionResult(
            criterion=CriterionCode.C4,
            state=CriterionState.FAIL,
            evidence_ids=evidence_ids,
            reason=(
                "Pre-procedure evidence identifies a clear blocker: "
                + "; ".join(blockers)
                + "."
            ),
        )

    # ---------------------------------------------------------------------
    # Missing required evidence
    # ---------------------------------------------------------------------

    if missing:
        return CriterionResult(
            criterion=CriterionCode.C4,
            state=CriterionState.UNKNOWN,
            evidence_ids=evidence_ids,
            reason=(
                "Pre-procedure suitability cannot be fully established "
                "because required evidence is missing: "
                + ", ".join(missing)
                + "."
            ),
        )

    # ---------------------------------------------------------------------
    # All required evidence is available and acceptable
    # ---------------------------------------------------------------------

    return CriterionResult(
        criterion=CriterionCode.C4,
        state=CriterionState.PASS,
        evidence_ids=evidence_ids,
        reason=(
            "Available pulmonary-function and coagulation evidence does "
            "not identify a configured pre-procedure blocker."
        ),
    )


# =============================================================================
# Complete Criteria Evaluation
# =============================================================================


def evaluate_criteria(
    facts: ClinicalFacts,
    evidence: EvidenceCollection,
    config: RuleConfig,
) -> CriteriaResult:
    """
    Evaluate all four criteria independently.

    The deterministic order is always:

        C1
        C2
        C3
        C4
    """

    return CriteriaResult(
        c1=evaluate_c1_suspicious_nodule(
            facts=facts,
            evidence=evidence,
            config=config,
        ),
        c2=evaluate_c2_tissue_sampling(
            facts=facts,
            evidence=evidence,
            config=config,
        ),
        c3=evaluate_c3_procedure_alignment(
            facts=facts,
            evidence=evidence,
            config=config,
        ),
        c4=evaluate_c4_preprocedure_suitability(
            facts=facts,
            evidence=evidence,
            config=config,
        ),
    )


# =============================================================================
# Final Decision
# =============================================================================


def determine_decision(
    criteria: CriteriaResult,
    consistency: ConsistencyResult,
    config: RuleConfig,
) -> DecisionResult:
    """
    Produce the authoritative deterministic decision.

    Decision order:

        1. Material conflict
        2. Failed criterion
        3. Unknown criterion
        4. All criteria PASS

    No LLM is involved.

    APPROVE requires:

        C1 = PASS
        C2 = PASS
        C3 = PASS
        C4 = PASS
        no material consistency conflict
    """

    # ---------------------------------------------------------------------
    # Cross-document safety
    # ---------------------------------------------------------------------

    if (
        config.consistency.material_conflict_blocks_approval
        and consistency.has_material_conflict
    ):
        return DecisionResult(
            status=DecisionStatus.MANUAL_REVIEW,
            cause=DecisionCause.MATERIAL_CONFLICT,
            criteria=criteria,
            rule_version=config.rule_version,
        )

    # ---------------------------------------------------------------------
    # Explicit failed rule
    # ---------------------------------------------------------------------

    if criteria.has_failure:
        return DecisionResult(
            status=DecisionStatus.MANUAL_REVIEW,
            cause=DecisionCause.CRITERION_FAILED,
            criteria=criteria,
            rule_version=config.rule_version,
        )

    # ---------------------------------------------------------------------
    # Insufficient evidence
    # ---------------------------------------------------------------------

    if criteria.has_unknown:
        return DecisionResult(
            status=DecisionStatus.MANUAL_REVIEW,
            cause=DecisionCause.INSUFFICIENT_EVIDENCE,
            criteria=criteria,
            rule_version=config.rule_version,
        )

    # ---------------------------------------------------------------------
    # Approval
    # ---------------------------------------------------------------------

    if criteria.all_passed:
        return DecisionResult(
            status=DecisionStatus.APPROVE,
            cause=DecisionCause.ALL_CRITERIA_PASSED,
            criteria=criteria,
            rule_version=config.rule_version,
        )

    # Defensive fail-safe.
    #
    # Under the current domain model this branch should not normally be
    # reachable, but unexpected states must never default to APPROVE.

    return DecisionResult(
        status=DecisionStatus.MANUAL_REVIEW,
        cause=DecisionCause.INSUFFICIENT_EVIDENCE,
        criteria=criteria,
        rule_version=config.rule_version,
    )


# =============================================================================
# Complete Rule Engine
# =============================================================================


def evaluate_approval(
    facts: ClinicalFacts,
    evidence: EvidenceCollection,
    consistency: ConsistencyResult,
    config: RuleConfig,
) -> DecisionResult:
    """
    Public entry point for deterministic authorization evaluation.

    Pipeline:

        ClinicalFacts
              +
        EvidenceCollection
              ↓
        evaluate_criteria()
              ↓
        CriteriaResult
              +
        ConsistencyResult
              ↓
        determine_decision()
              ↓
        DecisionResult

    This function is the primary API that the application service should call.
    """

    criteria = evaluate_criteria(
        facts=facts,
        evidence=evidence,
        config=config,
    )

    return determine_decision(
        criteria=criteria,
        consistency=consistency,
        config=config,
    )