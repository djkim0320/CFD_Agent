"""Typed verification policy, decision, and adaptive-scoring models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt

from cfd_agent.domain import (
    AdaptiveAnchorCandidate,
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    CoefficientThresholds,
    FlightCondition,
    HFAnchorRequest,
)


MODEL_CONFIG = ConfigDict(extra="forbid")


class VerificationDecision(StrEnum):
    """Explicit verification outcomes for stopping and refinement decisions."""

    PASS = "pass"
    NEEDS_MORE_HF = "needs_more_hf"
    FAIL = "fail"


class VerificationPolicyConfig(BaseModel):
    """Configurable stopping policy for verification and refinement."""

    model_config = MODEL_CONFIG

    solver_must_converge: bool = True
    max_iterations: PositiveInt = 3
    min_interval_coverage: float = Field(default=0.9, ge=0.0, le=1.0)
    rmse_limit: CoefficientThresholds = Field(default_factory=CoefficientThresholds)
    holdout_rmse_limit: CoefficientThresholds | None = None
    max_prediction_std: CoefficientThresholds = Field(
        default_factory=lambda: CoefficientThresholds(cl=0.1, cd=0.02, cm=0.05)
    )
    physical_sanity_min_cd: NonNegativeFloat = 0.0
    physical_sanity_max_turning_points: NonNegativeInt = 2
    polar_shape_slope_tolerance: NonNegativeFloat = 0.005
    holdout_match_tolerance_deg: PositiveFloat = 0.5


class AdaptiveAnchorScoringConfig(BaseModel):
    """Weights and limits for adaptive HF anchor candidate scoring."""

    model_config = MODEL_CONFIG

    max_proposed_anchors: PositiveInt = 3
    min_spacing_deg: PositiveFloat = 2.0
    uncertainty_weight: NonNegativeFloat = 1.0
    discrepancy_weight: NonNegativeFloat = 0.75
    regime_weight: NonNegativeFloat = 0.5
    constraint_proximity_weight: NonNegativeFloat = 0.25
    evaluation_cost_weight: NonNegativeFloat = 0.0
    active_constraint_aoa_deg: list[float] = Field(default_factory=list)


class DFIIndicatorName(StrEnum):
    """Named fidelity indicators used by the unified DFI router."""

    D_DFI = "d_dfi"
    B_DFI = "b_dfi"


class DiscrepancyDFIConfig(BaseModel):
    """Config for discrepancy-driven D-DFI when collocated discrepancy data exists."""

    model_config = MODEL_CONFIG

    epsilon: CoefficientThresholds = Field(
        default_factory=lambda: CoefficientThresholds(cl=0.03, cd=0.005, cm=0.015)
    )
    hf_probability_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    minimum_std: NonNegativeFloat = 1e-6


class BoundaryDFIConfig(BaseModel):
    """Config for boundary-style B-DFI when discrepancy collocation is unavailable."""

    model_config = MODEL_CONFIG

    score_epsilon: PositiveFloat = 1.0
    hf_probability_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class DynamicFidelityIndicatorConfig(BaseModel):
    """Top-level router config for D-DFI and B-DFI selection behavior."""

    model_config = MODEL_CONFIG

    d_dfi: DiscrepancyDFIConfig = Field(default_factory=DiscrepancyDFIConfig)
    b_dfi: BoundaryDFIConfig = Field(default_factory=BoundaryDFIConfig)


class CandidatePoint(BaseModel):
    """One HF-evaluable candidate with explainable scoring inputs."""

    model_config = MODEL_CONFIG

    condition: FlightCondition
    predictive_uncertainty: AerodynamicCoefficientUncertainty | None = None
    estimated_discrepancy: AerodynamicCoefficients | None = None
    discrepancy_uncertainty: AerodynamicCoefficientUncertainty | None = None
    collocated_discrepancy_sample_count: NonNegativeInt = 0
    regime_transition_importance: NonNegativeFloat = 0.0
    constraint_proximity: NonNegativeFloat = 0.0
    normalized_evaluation_cost: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale_inputs: list[str] = Field(default_factory=list)


class AnchorSelectionDecision(BaseModel):
    """Ranked fidelity decision with transparent score components and rationale."""

    model_config = MODEL_CONFIG

    candidate: CandidatePoint
    rank: PositiveInt | None = None
    selected: bool = False
    indicator_name: DFIIndicatorName = DFIIndicatorName.B_DFI
    indicator_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    indicator_probability_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    meets_indicator_threshold: bool = False
    total_score: NonNegativeFloat
    uncertainty_score: NonNegativeFloat = 0.0
    estimated_discrepancy_score: NonNegativeFloat = 0.0
    regime_transition_score: NonNegativeFloat = 0.0
    constraint_proximity_score: NonNegativeFloat = 0.0
    evaluation_cost_penalty: NonNegativeFloat = 0.0
    rationale: list[str] = Field(default_factory=list)
    rationale_summary: str = Field(default="baseline adaptive priority", min_length=1)


class AdaptiveAnchorCandidateScore(BaseModel):
    """Scored adaptive HF candidate with score breakdown."""

    model_config = MODEL_CONFIG

    aoa_deg: float = Field(ge=-90.0, le=90.0)
    score: NonNegativeFloat
    uncertainty_score: NonNegativeFloat = 0.0
    discrepancy_score: NonNegativeFloat = 0.0
    regime_score: NonNegativeFloat = 0.0
    constraint_score: NonNegativeFloat = 0.0
    selection_reason: str = Field(default="", min_length=1)


class VerificationAssessment(BaseModel):
    """Structured verification output including next-anchor recommendations."""

    model_config = MODEL_CONFIG

    analysis_id: str
    decision: VerificationDecision
    iteration_index: NonNegativeInt = 0
    solver_converged: bool
    physical_sanity_passed: bool
    uncertainty_passed: bool
    holdout_passed: bool | None = None
    interval_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    rmse: AerodynamicCoefficients | None = None
    holdout_rmse: AerodynamicCoefficients | None = None
    max_prediction_std: AerodynamicCoefficientUncertainty | None = None
    failed_checks: list[str] = Field(default_factory=list)
    recommended_next_anchor_aoa_deg: list[float] = Field(default_factory=list)
    recommended_next_anchor_requests: list[HFAnchorRequest] = Field(default_factory=list)
    candidate_scores: list[AdaptiveAnchorCandidateScore] = Field(default_factory=list)
    summary: str | None = None


class AdaptiveRefinementResult(BaseModel):
    """Adaptive HF refinement proposal generated after verification."""

    model_config = MODEL_CONFIG

    analysis_id: str
    selected_anchor_requests: list[HFAnchorRequest] = Field(default_factory=list)
    ranked_candidates: list[AdaptiveAnchorCandidate] = Field(default_factory=list)
    selection_notes: list[str] = Field(default_factory=list)
