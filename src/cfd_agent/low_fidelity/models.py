"""Typed result models for the low-fidelity sweep pipeline."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt

from cfd_agent.domain import PolarCurve, PolarPoint
from cfd_agent.solvers import SolverAdapterResult


MODEL_CONFIG = ConfigDict(extra="forbid")


class LowFidelityRegimeLabel(StrEnum):
    """Classification labels for LF sweep points."""

    LINEAR = "linear"
    NONLINEAR = "nonlinear"
    STALL_CANDIDATE = "stall_candidate"
    OFF_DESIGN = "off_design"


class RegimeDetectionConfig(BaseModel):
    """Configurable thresholds for derivative-based LF regime detection."""

    model_config = MODEL_CONFIG

    reference_window_half_width_deg: PositiveFloat = 4.0
    minimum_reference_points: PositiveInt = 3
    linear_slope_deviation_ratio_limit: NonNegativeFloat = 0.14
    linear_curvature_limit: NonNegativeFloat = 0.006
    nonlinear_slope_deviation_ratio_limit: NonNegativeFloat = 0.22
    nonlinear_curvature_limit: NonNegativeFloat = 0.012
    stall_slope_ratio_limit: float = Field(default=0.55, ge=0.0, le=1.0)
    stall_drag_slope_limit: NonNegativeFloat = 0.0015
    stall_curvature_limit: NonNegativeFloat = 0.01
    min_candidate_separation_deg: PositiveFloat = 2.0
    transition_region_neighbor_count_each_side: NonNegativeInt = 1
    include_linear_region_boundary_candidates: bool = True


class LowFidelityFeaturePoint(BaseModel):
    """Raw LF sample plus derived local slope, curvature, and regime flags."""

    model_config = MODEL_CONFIG

    raw_point: PolarPoint
    dcl_daoa: float
    d2cl_daoa2: float
    dcd_daoa: float
    d2cd_daoa2: float
    dcm_daoa: float
    d2cm_daoa2: float
    cl_slope_deviation_ratio: NonNegativeFloat
    regime_label: LowFidelityRegimeLabel = LowFidelityRegimeLabel.OFF_DESIGN
    is_linear_region: bool = False
    is_nonlinear_candidate: bool = False
    is_stall_candidate: bool = False

    @property
    def aoa_deg(self) -> float:
        """Return the sample angle of attack."""
        return self.raw_point.condition.aoa_deg


class LowFidelityCandidatePoint(BaseModel):
    """Reusable LF-derived adaptive-sampling candidate for later HF scoring."""

    model_config = MODEL_CONFIG

    feature_point: LowFidelityFeaturePoint
    lf_priority_hint: NonNegativeFloat = 0.0
    reasons: list[str] = Field(default_factory=list)

    @property
    def aoa_deg(self) -> float:
        """Return the candidate angle of attack."""
        return self.feature_point.aoa_deg


class LowFidelityRegimeSummary(BaseModel):
    """Aggregated LF regime annotations for downstream anchor selection."""

    model_config = MODEL_CONFIG

    reference_cl_slope_per_deg: PositiveFloat
    linear_region_start_aoa_deg: float
    linear_region_end_aoa_deg: float
    nonlinear_onset_candidates_aoa_deg: list[float] = Field(default_factory=list)
    nonlinear_region_aoa_deg: list[float] = Field(default_factory=list)
    stall_onset_candidates_aoa_deg: list[float] = Field(default_factory=list)
    near_stall_region_aoa_deg: list[float] = Field(default_factory=list)
    anchor_seed_candidates_aoa_deg: list[float] = Field(default_factory=list)
    candidate_pool_aoa_deg: list[float] = Field(default_factory=list)
    positive_nonlinear_onset_aoa_deg: float | None = None
    negative_nonlinear_onset_aoa_deg: float | None = None
    positive_stall_onset_aoa_deg: float | None = None
    negative_stall_onset_aoa_deg: float | None = None


class LowFidelitySweepResult(BaseModel):
    """Reusable LF sweep output bundle ready for HF anchor selection."""

    model_config = MODEL_CONFIG

    analysis_id: str
    requested_aoa_deg: list[float] = Field(default_factory=list)
    raw_solver_result: SolverAdapterResult
    raw_polar_curve: PolarCurve
    feature_points: list[LowFidelityFeaturePoint] = Field(default_factory=list)
    candidate_pool: list[LowFidelityCandidatePoint] = Field(default_factory=list)
    regime_summary: LowFidelityRegimeSummary
    detection_config: RegimeDetectionConfig
