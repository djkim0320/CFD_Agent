"""Core domain, result, and execution-state schemas for the CFD agent.

Reusable nested solver-config typing lives in ``cfd_agent.domain.config_types`` so
this module can stay centered on the public schema surface.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    computed_field,
    model_validator,
)

from cfd_agent.domain.config_types import SolverSettings


MODEL_CONFIG = ConfigDict(extra="forbid", populate_by_name=True)


class GeometryKind(StrEnum):
    """Geometry families supported by the public schema surface."""

    AIRFOIL_2D = "airfoil_2d"
    WING_3D = "wing_3d"


class Fidelity(StrEnum):
    """Supported solver fidelity levels."""

    LOW = "low"
    HIGH = "high"


class ExperimentStatus(StrEnum):
    """High-level experiment lifecycle states."""

    QUEUED = "queued"
    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class SolverRunStatus(StrEnum):
    """Status for an individual solver execution."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class SampleSource(StrEnum):
    """Origin labels for aerodynamic samples."""

    LOW_FIDELITY = "lf"
    HIGH_FIDELITY = "hf"
    CORRECTED = "corrected"


class VerificationStatus(StrEnum):
    """Status for verification outcomes."""

    PENDING = "pending"
    PASS = "pass"
    NEEDS_MORE_HF = "needs_more_hf"
    FAIL = "fail"


class OptimizationSense(StrEnum):
    """Supported directions for surrogate objective terms."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"
    TARGET = "target"


class CoefficientName(StrEnum):
    """Aerodynamic coefficient names reused by constraints and reports."""

    CL = "cl"
    CD = "cd"
    CM = "cm"


class AirfoilGeometryParameters(BaseModel):
    """2D-first geometry parameters with fields that remain usable for future 3D extension."""

    model_config = MODEL_CONFIG

    geometry_kind: GeometryKind = GeometryKind.AIRFOIL_2D
    name: str = Field(min_length=1)
    family: str | None = None
    chord_m: PositiveFloat = 1.0
    reference_span_m: PositiveFloat = 1.0
    coordinates_uri: str | None = None
    max_thickness_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    max_camber_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    description: str | None = None
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def ignore_computed_inputs(cls, value: object) -> object:
        """Ignore derived inputs that may appear in serialized payloads."""
        if isinstance(value, dict):
            sanitized = dict(value)
            sanitized.pop("reference_area_m2", None)
            return sanitized
        return value

    @computed_field(return_type=float)
    @property
    def reference_area_m2(self) -> float:
        """Return a reference area using chord times reference span."""
        return self.chord_m * self.reference_span_m


class FlightCondition(BaseModel):
    """Single operating condition for a solver sample or anchor evaluation."""

    model_config = MODEL_CONFIG

    aoa_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    mach: NonNegativeFloat = 0.0
    reynolds: NonNegativeFloat
    sideslip_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    ncrit: PositiveFloat = 9.0
    transition_model: str = "e_n"


class AoASweepRequest(BaseModel):
    """Angle-of-attack sweep specification for a full-range LF analysis."""

    model_config = MODEL_CONFIG

    start_aoa_deg: float = Field(alias="start_deg", ge=-90.0, le=90.0)
    stop_aoa_deg: float = Field(alias="stop_deg", ge=-90.0, le=90.0)
    step_aoa_deg: PositiveFloat = Field(default=1.0, alias="step_deg")

    @model_validator(mode="after")
    def validate_range(self) -> "AoASweepRequest":
        """Ensure the sweep is monotonic and reasonably sized."""
        if self.stop_aoa_deg <= self.start_aoa_deg:
            msg = "stop_aoa_deg must be greater than start_aoa_deg"
            raise ValueError(msg)

        span = self.stop_aoa_deg - self.start_aoa_deg
        estimated_points = int(span / self.step_aoa_deg) + 2
        if estimated_points > 2000:
            msg = "AoA sweep would generate too many points"
            raise ValueError(msg)

        return self

    def values(self) -> list[float]:
        """Return inclusive AoA values while always preserving the requested stop point."""
        values = [round(self.start_aoa_deg, 8)]
        current = self.start_aoa_deg
        while current + self.step_aoa_deg < self.stop_aoa_deg - 1e-9:
            current += self.step_aoa_deg
            values.append(round(current, 8))

        stop_value = round(self.stop_aoa_deg, 8)
        if values[-1] != stop_value:
            values.append(stop_value)
        return values


class SolverSpec(BaseModel):
    """Adapter selection and configuration for a solver interface."""

    model_config = MODEL_CONFIG

    fidelity: Fidelity
    adapter_name: str = Field(min_length=1)
    version: str = "mock"
    settings: SolverSettings = Field(default_factory=dict)
    timeout_seconds: PositiveFloat | None = None


class AnchorPolicy(BaseModel):
    """Policy settings for high-fidelity anchor selection."""

    model_config = MODEL_CONFIG

    selection_strategy: str = "initial_seed_v1"
    initial_anchor_count: PositiveInt = 9
    max_hf_points: PositiveInt = 12
    min_spacing_deg: PositiveFloat = 2.0
    force_include_sweep_bounds: bool = True
    include_near_zero_alpha: bool = True
    include_design_alpha: bool = True
    design_aoa_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    top_curvature_point_count: NonNegativeInt = 2
    include_stall_neighborhood: bool = True
    stall_neighborhood_point_count_each_side: NonNegativeInt = 1

    @model_validator(mode="after")
    def validate_counts(self) -> "AnchorPolicy":
        """Ensure the initial anchor count fits within the HF budget."""
        if self.initial_anchor_count > self.max_hf_points:
            msg = "initial_anchor_count must be less than or equal to max_hf_points"
            raise ValueError(msg)
        return self


class CoefficientThresholds(BaseModel):
    """Per-coefficient threshold values."""

    model_config = MODEL_CONFIG

    cl: NonNegativeFloat = 0.05
    cd: NonNegativeFloat = 0.01
    cm: NonNegativeFloat = 0.02


class PhysicalSanityThresholds(BaseModel):
    """Thresholds for simple physical checks on corrected polar shapes."""

    model_config = MODEL_CONFIG

    minimum_centerline_cl_slope_per_deg: NonNegativeFloat = 0.03
    max_drag_shape_violations: NonNegativeInt = 0
    max_linear_region_slope_violations: NonNegativeInt = 0
    max_abs_cl: PositiveFloat = 2.5
    max_abs_cm: PositiveFloat = 1.0
    drag_monotonicity_tolerance: NonNegativeFloat = 0.01


class ActiveCoefficientConstraint(BaseModel):
    """Optional active constraint used to bias adaptive HF proposals."""

    model_config = MODEL_CONFIG

    coefficient: CoefficientName
    target_value: float
    aoa_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    tolerance: PositiveFloat = 0.05
    weight: PositiveFloat = 1.0


class SurrogateObjectiveTerm(BaseModel):
    """One weighted objective term evaluated on corrected surrogate coefficients."""

    model_config = MODEL_CONFIG

    coefficient: CoefficientName
    sense: OptimizationSense = OptimizationSense.MAXIMIZE
    weight: PositiveFloat = 1.0
    target_value: float | None = None

    @model_validator(mode="after")
    def validate_target_value(self) -> "SurrogateObjectiveTerm":
        """Require a target value for target-seeking objective terms."""
        if self.sense == OptimizationSense.TARGET and self.target_value is None:
            msg = "target_value is required when sense='target'"
            raise ValueError(msg)
        return self


class SurrogateOptimizationSpec(BaseModel):
    """Optional surrogate-centric optimization configuration for one experiment."""

    model_config = MODEL_CONFIG

    objective_terms: list[SurrogateObjectiveTerm] = Field(default_factory=list)
    require_feasible: bool = True
    top_candidate_count: PositiveInt = 3


class AdaptiveRefinementPolicy(BaseModel):
    """Configurable scoring weights and output limits for adaptive refinement."""

    model_config = MODEL_CONFIG

    proposal_count: PositiveInt = 3
    min_spacing_deg: PositiveFloat = 2.0
    uncertainty_weight: NonNegativeFloat = 1.0
    discrepancy_weight: NonNegativeFloat = 0.75
    regime_transition_weight: NonNegativeFloat = 0.5
    constraint_weight: NonNegativeFloat = 0.25
    evaluation_cost_weight: NonNegativeFloat = 0.0


class VerificationThresholds(BaseModel):
    """Thresholds controlling validation and adaptive refinement decisions."""

    model_config = MODEL_CONFIG

    max_iterations: PositiveInt = 3
    max_failed_solver_runs: NonNegativeInt = 0
    min_interval_coverage: float = Field(default=0.9, ge=0.0, le=1.0)
    max_uncertainty_violation_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    holdout_match_tolerance_deg: PositiveFloat = 0.5
    rmse_limit: CoefficientThresholds = Field(default_factory=CoefficientThresholds)
    holdout_rmse_limit: CoefficientThresholds | None = None
    max_prediction_std: CoefficientThresholds = Field(
        default_factory=lambda: CoefficientThresholds(cl=0.1, cd=0.02, cm=0.05)
    )
    holdout_pairing_tolerance_deg: PositiveFloat = 0.5
    physical_sanity: PhysicalSanityThresholds = Field(default_factory=PhysicalSanityThresholds)
    adaptive_refinement: AdaptiveRefinementPolicy = Field(default_factory=AdaptiveRefinementPolicy)
    active_constraints: list[ActiveCoefficientConstraint] = Field(default_factory=list)


class AerodynamicCoefficients(BaseModel):
    """Aerodynamic coefficient tuple for a single evaluation point."""

    model_config = MODEL_CONFIG

    cl: float
    cd: NonNegativeFloat
    cm: float


class AerodynamicCoefficientUncertainty(BaseModel):
    """Per-coefficient predictive uncertainty values."""

    model_config = MODEL_CONFIG

    cl_std: NonNegativeFloat
    cd_std: NonNegativeFloat
    cm_std: NonNegativeFloat


class SolverRunMetadata(BaseModel):
    """Metadata describing one LF or HF solver invocation."""

    model_config = MODEL_CONFIG

    run_id: str = Field(default_factory=lambda: f"solver-{uuid4().hex[:12]}")
    analysis_id: str
    solver_name: str = Field(min_length=1)
    solver_version: str = "mock"
    fidelity: Fidelity
    status: SolverRunStatus = SolverRunStatus.PENDING
    condition: FlightCondition | None = None
    iteration_index: NonNegativeInt = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None
    wall_time_seconds: NonNegativeFloat | None = None
    artifacts_uri: str | None = None
    error_message: str | None = None
    settings_snapshot: SolverSettings = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_timestamps(self) -> "SolverRunMetadata":
        """Ensure completion timestamps do not precede start timestamps."""
        if (
            self.started_at is not None
            and self.completed_at is not None
            and self.completed_at < self.started_at
        ):
            msg = "completed_at must be greater than or equal to started_at"
            raise ValueError(msg)
        return self


class PolarPoint(BaseModel):
    """One aerodynamic sample on a polar curve."""

    model_config = MODEL_CONFIG

    condition: FlightCondition
    coefficients: AerodynamicCoefficients
    source: SampleSource
    run_id: str | None = None


class PolarCurve(BaseModel):
    """Collection of aerodynamic samples over a shared flow regime."""

    model_config = MODEL_CONFIG

    source: SampleSource
    points: list[PolarPoint] = Field(default_factory=list)
    label: str | None = None

    @model_validator(mode="after")
    def validate_points(self) -> "PolarCurve":
        """Ensure points share non-AoA flow parameters and do not duplicate AoA values."""
        if not self.points:
            return self

        first = self.points[0].condition
        seen_aoa: set[float] = set()
        for point in self.points:
            condition = point.condition
            if (
                condition.mach != first.mach
                or condition.reynolds != first.reynolds
                or condition.sideslip_deg != first.sideslip_deg
            ):
                msg = "all polar points must share mach, reynolds, and sideslip"
                raise ValueError(msg)

            aoa_key = round(condition.aoa_deg, 8)
            if aoa_key in seen_aoa:
                msg = "polar curve contains duplicate angle-of-attack values"
                raise ValueError(msg)
            seen_aoa.add(aoa_key)

        return self


class HFAnchorRequest(BaseModel):
    """Request to evaluate a specific high-fidelity anchor point."""

    model_config = MODEL_CONFIG

    anchor_id: str = Field(default_factory=lambda: f"anchor-{uuid4().hex[:12]}")
    analysis_id: str | None = None
    condition: FlightCondition
    iteration_index: NonNegativeInt = 0
    selection_score: NonNegativeFloat = 0.0
    selection_rationale: list[str] = Field(default_factory=list)
    source_policy_name: str = Field(default="unspecified", min_length=1)
    source_infill_strategy: str | None = Field(default=None, min_length=1)
    selection_reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def normalize_selection_metadata(self) -> "HFAnchorRequest":
        """Preserve backward compatibility while ensuring traceable selection metadata."""
        if not self.selection_rationale:
            self.selection_rationale = [self.selection_reason]
        if self.source_infill_strategy is None:
            self.source_infill_strategy = self.source_policy_name
        return self


class HFAnchorResult(BaseModel):
    """Result for a high-fidelity anchor evaluation."""

    model_config = MODEL_CONFIG

    anchor_request: HFAnchorRequest
    run_metadata: SolverRunMetadata
    polar_point: PolarPoint | None = None
    message: str | None = None

    @model_validator(mode="after")
    def validate_result(self) -> "HFAnchorResult":
        """Keep result status and optional polar output consistent."""
        if self.run_metadata.status == SolverRunStatus.SUCCEEDED and self.polar_point is None:
            msg = "polar_point is required when a high-fidelity run succeeds"
            raise ValueError(msg)

        if self.polar_point is not None and self.polar_point.source != SampleSource.HIGH_FIDELITY:
            msg = "high-fidelity anchor results must use HIGH_FIDELITY as the sample source"
            raise ValueError(msg)

        return self


class CorrectedPolarPoint(BaseModel):
    """Predicted HF-equivalent sample with uncertainty."""

    model_config = MODEL_CONFIG

    condition: FlightCondition
    corrected_coefficients: AerodynamicCoefficients
    uncertainty: AerodynamicCoefficientUncertainty
    source: SampleSource = SampleSource.CORRECTED


class CorrectedPolarCurve(BaseModel):
    """Full corrected polar prediction with model metadata."""

    model_config = MODEL_CONFIG

    points: list[CorrectedPolarPoint] = Field(default_factory=list)
    model_name: str = "unfit"
    training_anchor_count: NonNegativeInt = 0

    @model_validator(mode="after")
    def validate_points(self) -> "CorrectedPolarCurve":
        """Ensure corrected points do not duplicate AoA values."""
        seen_aoa: set[float] = set()
        for point in self.points:
            aoa_key = round(point.condition.aoa_deg, 8)
            if aoa_key in seen_aoa:
                msg = "corrected polar curve contains duplicate angle-of-attack values"
                raise ValueError(msg)
            seen_aoa.add(aoa_key)
        return self


class AdaptiveAnchorCandidate(BaseModel):
    """Scored adaptive HF candidate proposed during verification."""

    model_config = MODEL_CONFIG

    aoa_deg: float = Field(ge=-90.0, le=90.0)
    total_score: NonNegativeFloat
    uncertainty_score: NonNegativeFloat = 0.0
    estimated_discrepancy_score: NonNegativeFloat = 0.0
    regime_transition_score: NonNegativeFloat = 0.0
    constraint_score: NonNegativeFloat = 0.0
    reasons: list[str] = Field(default_factory=list)


class VerificationRegion(BaseModel):
    """Typed suspicious or recommended AoA region emitted by verification."""

    model_config = MODEL_CONFIG

    aoa_deg: float = Field(ge=-90.0, le=90.0)
    region_kind: str = Field(min_length=1)
    severity: NonNegativeFloat = 0.0
    reasons: list[str] = Field(default_factory=list)
    recommended_for_hf: bool = False


class VerificationReport(BaseModel):
    """Verification outcome for one experiment iteration or final result."""

    model_config = MODEL_CONFIG

    status: VerificationStatus = VerificationStatus.PENDING
    evaluated_anchor_count: NonNegativeInt = 0
    rmse: AerodynamicCoefficients | None = None
    holdout_rmse: AerodynamicCoefficients | None = None
    max_prediction_std: AerodynamicCoefficientUncertainty | None = None
    interval_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    solver_convergence_ok: bool = True
    physical_sanity_ok: bool = True
    uncertainty_ok: bool = True
    holdout_error_ok: bool | None = None
    holdout_evaluated_count: NonNegativeInt = 0
    uncertainty_violation_aoa_deg: list[float] = Field(default_factory=list)
    suspicious_regions: list[VerificationRegion] = Field(default_factory=list)
    recommended_candidate_regions: list[VerificationRegion] = Field(default_factory=list)
    refinement_budget_remaining: NonNegativeInt = 0
    failed_checks: list[str] = Field(default_factory=list)
    recommended_next_anchor_aoa_deg: list[float] = Field(default_factory=list)
    candidate_scores: list[AdaptiveAnchorCandidate] = Field(default_factory=list)
    summary: str | None = None


class SurrogateOptimizationCandidate(BaseModel):
    """One corrected-surrogate candidate evaluated for design optimization."""

    model_config = MODEL_CONFIG

    aoa_deg: float = Field(ge=-90.0, le=90.0)
    coefficients: AerodynamicCoefficients
    uncertainty: AerodynamicCoefficientUncertainty
    objective_value: float
    feasible: bool = True
    violated_constraints: list[str] = Field(default_factory=list)
    objective_breakdown: list[str] = Field(default_factory=list)


class SurrogateOptimizationIteration(BaseModel):
    """Optimization summary for one corrected-surrogate iteration."""

    model_config = MODEL_CONFIG

    iteration_index: NonNegativeInt = 0
    model_name: str = Field(min_length=1)
    evaluated_candidate_count: NonNegativeInt = 0
    feasible_candidate_count: NonNegativeInt = 0
    incumbent: SurrogateOptimizationCandidate | None = None
    top_candidates: list[SurrogateOptimizationCandidate] = Field(default_factory=list)
    summary: str | None = None


class SurrogateOptimizationResult(BaseModel):
    """History of surrogate-centric optimization across refinement iterations."""

    model_config = MODEL_CONFIG

    history: list[SurrogateOptimizationIteration] = Field(default_factory=list)
    incumbent: SurrogateOptimizationCandidate | None = None


class AnalysisRequest(BaseModel):
    """Top-level request model for a multi-fidelity aerodynamic analysis."""

    model_config = MODEL_CONFIG

    geometry: AirfoilGeometryParameters
    operating_point: FlightCondition
    aoa_sweep: AoASweepRequest
    lf_solver: SolverSpec
    hf_solver: SolverSpec
    anchor_policy: AnchorPolicy = Field(default_factory=AnchorPolicy)
    verification_policy: VerificationThresholds = Field(default_factory=VerificationThresholds)
    optimization: SurrogateOptimizationSpec | None = None

    @model_validator(mode="after")
    def validate_solver_roles(self) -> "AnalysisRequest":
        """Ensure LF and HF solver specs are assigned consistently."""
        if self.lf_solver.fidelity != Fidelity.LOW:
            msg = "lf_solver.fidelity must be LOW"
            raise ValueError(msg)
        if self.hf_solver.fidelity != Fidelity.HIGH:
            msg = "hf_solver.fidelity must be HIGH"
            raise ValueError(msg)
        return self


class ExperimentReportArtifact(BaseModel):
    """Persisted report artifact for one experiment execution."""

    model_config = MODEL_CONFIG

    analysis_id: str
    title: str
    summary: str
    markdown: str
    recommendations: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExperimentStatusView(BaseModel):
    """Compact experiment status view for API and CLI inspection."""

    model_config = MODEL_CONFIG

    analysis_id: str
    status: ExperimentStatus
    current_stage: str
    current_iteration: NonNegativeInt = 0
    verification_status: VerificationStatus | None = None
    submitted_at: datetime
    updated_at: datetime


class ExperimentResult(BaseModel):
    """Final or latest assembled outputs for an experiment."""

    model_config = MODEL_CONFIG

    analysis_id: str
    status: ExperimentStatus
    low_fidelity_polar: PolarCurve | None = None
    high_fidelity_anchor_results: list[HFAnchorResult] = Field(default_factory=list)
    corrected_polar: CorrectedPolarCurve | None = None
    optimization_result: SurrogateOptimizationResult | None = None
    verification_report: VerificationReport | None = None
    workflow_metadata: dict[str, object] = Field(default_factory=dict)
    report: ExperimentReportArtifact | None = None
    completed_at: datetime | None = None


class WorkflowPlan(BaseModel):
    """Human-readable workflow stage summary used by scaffold services."""

    model_config = MODEL_CONFIG

    stages: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ExperimentState(BaseModel):
    """Single orchestration-facing execution state object for an experiment."""

    model_config = MODEL_CONFIG

    analysis_id: str = Field(default_factory=lambda: f"analysis-{uuid4().hex[:12]}")
    request: AnalysisRequest
    status: ExperimentStatus = ExperimentStatus.PLANNED
    current_stage: str = "scaffold_created"
    current_iteration: NonNegativeInt = 0
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    planned_stages: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    solver_runs: list[SolverRunMetadata] = Field(default_factory=list)
    low_fidelity_polar: PolarCurve | None = None
    high_fidelity_anchor_requests: list[HFAnchorRequest] = Field(default_factory=list)
    high_fidelity_anchor_results: list[HFAnchorResult] = Field(default_factory=list)
    corrected_polar: CorrectedPolarCurve | None = None
    optimization_result: SurrogateOptimizationResult | None = None
    verification_report: VerificationReport | None = None
    workflow_metadata: dict[str, object] = Field(default_factory=dict)
    report: ExperimentReportArtifact | None = None
    result: ExperimentResult | None = None

    @model_validator(mode="after")
    def validate_timestamps(self) -> "ExperimentState":
        """Ensure update timestamps do not precede submission timestamps."""
        if self.updated_at < self.submitted_at:
            msg = "updated_at must be greater than or equal to submitted_at"
            raise ValueError(msg)
        return self


AnalysisStatus = ExperimentStatus
AnalysisRun = ExperimentState
AirfoilGeometryRef = AirfoilGeometryParameters
OperatingPoint = FlightCondition
AoASweepSpec = AoASweepRequest
VerificationPolicy = VerificationThresholds
