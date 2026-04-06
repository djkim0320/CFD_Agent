"""Typed orchestration state and agent-tool request/response models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from cfd_agent.domain import (
    AnalysisRequest,
    CorrectedPolarCurve,
    ExperimentReportArtifact,
    ExperimentResult,
    ExperimentState,
    HFAnchorRequest,
    HFAnchorResult,
    SurrogateOptimizationResult,
    VerificationReport,
)
from cfd_agent.fusion.models import CCFTrackingSnapshot, TrendAdequacyAssessment
from cfd_agent.high_fidelity.models import (
    BatchInfillSelectionResult,
    HighFidelityExecutionReport,
    InitialAnchorSelectionResult,
)
from cfd_agent.low_fidelity.models import LowFidelitySweepResult
from cfd_agent.verification.models import AdaptiveRefinementResult, AnchorSelectionDecision


MODEL_CONFIG = ConfigDict(extra="forbid")


class SurrogateStackSnapshot(BaseModel):
    """Serializable surrogate-stack composition for one workflow iteration."""

    model_config = MODEL_CONFIG

    iteration_index: int = 0
    model_name: str
    backbone_model_name: str | None = None
    backbone_training_sample_count: int = 0
    bridge_model_name: str | None = None
    bridge_training_sample_count: int = 0
    bridge_enabled: bool = False
    gradient_path_enabled: bool = False
    conservative_mode: bool = False
    metadata: dict[str, object] = Field(default_factory=dict)


class DFIArtifactSnapshot(BaseModel):
    """Serializable DFI scoring artifact bundle for one workflow iteration."""

    model_config = MODEL_CONFIG

    iteration_index: int = 0
    candidate_count: int = 0
    selected_count: int = 0
    collocated_discrepancy_sample_count: int = 0
    indicator_names: list[str] = Field(default_factory=list)
    selected_indicator_names: list[str] = Field(default_factory=list)
    selected_aoa_deg: list[float] = Field(default_factory=list)
    conservative_mode: bool = False
    rationale: list[str] = Field(default_factory=list)
    ranked_decisions: list[AnchorSelectionDecision] = Field(default_factory=list)


class InfillStrategySnapshot(BaseModel):
    """Serializable adaptive infill strategy record for one iteration."""

    model_config = MODEL_CONFIG

    iteration_index: int = 0
    strategy_name: str
    selected_aoa_deg: list[float] = Field(default_factory=list)
    selection_notes: list[str] = Field(default_factory=list)


class RequirementParseSource(StrEnum):
    """Source used to obtain the structured experiment request."""

    STRUCTURED = "structured"
    JSON_PROMPT = "json_prompt"


class RequirementParsingRequest(BaseModel):
    """Typed input contract for requirement parsing."""

    model_config = MODEL_CONFIG

    request_text: str | None = None
    structured_request: AnalysisRequest | None = None

    @model_validator(mode="after")
    def validate_input(self) -> "RequirementParsingRequest":
        """Require either raw text or an already structured request."""
        if self.request_text is None and self.structured_request is None:
            msg = "request_text or structured_request is required"
            raise ValueError(msg)
        return self


class RequirementParsingResult(BaseModel):
    """Typed output contract for requirement parsing."""

    model_config = MODEL_CONFIG

    analysis_request: AnalysisRequest
    source: RequirementParseSource
    summary: str
    assumptions: list[str] = Field(default_factory=list)


class WorkflowPlanningRequest(BaseModel):
    """Typed input contract for workflow planning."""

    model_config = MODEL_CONFIG

    analysis_request: AnalysisRequest


class WorkflowPlanningResult(BaseModel):
    """Typed output contract for workflow planning."""

    model_config = MODEL_CONFIG

    planned_nodes: list[str] = Field(default_factory=list)
    supports_adaptive_refinement: bool = True
    summary: str


class ReportGenerationRequest(BaseModel):
    """Typed input contract for report generation."""

    model_config = MODEL_CONFIG

    experiment_state: ExperimentState
    requirement_summary: str | None = None
    workflow_summary: str | None = None
    correction_model_metadata: dict[str, object] = Field(default_factory=dict)
    adaptive_refinement: AdaptiveRefinementResult | None = None


GeneratedExperimentReport = ExperimentReportArtifact


class WorkflowTraceEntry(BaseModel):
    """Serializable trace record for one orchestration node."""

    model_config = MODEL_CONFIG

    node_name: str
    stage: str
    message: str


class ExperimentWorkflowInput(BaseModel):
    """Input payload accepted by the orchestration graph."""

    model_config = MODEL_CONFIG

    request_text: str | None = None
    structured_request: AnalysisRequest | None = None

    @model_validator(mode="after")
    def validate_input(self) -> "ExperimentWorkflowInput":
        """Require at least one source of experiment requirements."""
        if self.request_text is None and self.structured_request is None:
            msg = "request_text or structured_request is required"
            raise ValueError(msg)
        return self


class ExperimentWorkflowSnapshot(BaseModel):
    """Serializable snapshot of the full orchestration graph state."""

    model_config = MODEL_CONFIG

    workflow_input: ExperimentWorkflowInput
    analysis_request: AnalysisRequest | None = None
    requirement_parsing: RequirementParsingResult | None = None
    workflow_planning: WorkflowPlanningResult | None = None
    experiment_state: ExperimentState | None = None
    fidelity_ladder: dict[str, object] = Field(default_factory=dict)
    low_fidelity_result: LowFidelitySweepResult | None = None
    initial_anchor_selection: InitialAnchorSelectionResult | None = None
    optimization_result: SurrogateOptimizationResult | None = None
    trend_adequacy_history: list[TrendAdequacyAssessment] = Field(default_factory=list)
    surrogate_stack_history: list[SurrogateStackSnapshot] = Field(default_factory=list)
    ranked_candidate_decisions: list[AnchorSelectionDecision] = Field(default_factory=list)
    dfi_artifact_history: list[DFIArtifactSnapshot] = Field(default_factory=list)
    batch_infill_selection: BatchInfillSelectionResult | None = None
    infill_strategy_history: list[InfillStrategySnapshot] = Field(default_factory=list)
    pending_anchor_requests: list[HFAnchorRequest] = Field(default_factory=list)
    high_fidelity_execution_reports: list[HighFidelityExecutionReport] = Field(default_factory=list)
    ccf_history: list[CCFTrackingSnapshot] = Field(default_factory=list)
    correction_model_metadata: dict[str, object] = Field(default_factory=dict)
    adaptive_refinement: AdaptiveRefinementResult | None = None
    final_report: ExperimentReportArtifact | None = None
    trace: list[WorkflowTraceEntry] = Field(default_factory=list)

    @computed_field(return_type=str | None)
    @property
    def analysis_id(self) -> str | None:
        """Return the active analysis ID when an experiment state exists."""
        if self.experiment_state is None:
            return None
        return self.experiment_state.analysis_id


class OrchestrationGraphState(BaseModel):
    """Explicit serializable state passed through the orchestration graph."""

    model_config = MODEL_CONFIG

    analysis_id: str
    request: AnalysisRequest
    requirement_text: str | None = None
    parsed_requirement: RequirementParsingResult | None = None
    workflow_plan: WorkflowPlanningResult | None = None
    experiment_state: ExperimentState
    fidelity_ladder: dict[str, object] = Field(default_factory=dict)
    low_fidelity_result: LowFidelitySweepResult | None = None
    initial_hf_selection: InitialAnchorSelectionResult | None = None
    optimization_result: SurrogateOptimizationResult | None = None
    trend_adequacy_history: list[TrendAdequacyAssessment] = Field(default_factory=list)
    surrogate_stack_history: list[SurrogateStackSnapshot] = Field(default_factory=list)
    ranked_candidate_decisions: list[AnchorSelectionDecision] = Field(default_factory=list)
    dfi_artifact_history: list[DFIArtifactSnapshot] = Field(default_factory=list)
    batch_infill_selection: BatchInfillSelectionResult | None = None
    infill_strategy_history: list[InfillStrategySnapshot] = Field(default_factory=list)
    pending_hf_anchor_requests: list[HFAnchorRequest] = Field(default_factory=list)
    high_fidelity_execution_reports: list[HighFidelityExecutionReport] = Field(default_factory=list)
    high_fidelity_anchor_results: list[HFAnchorResult] = Field(default_factory=list)
    corrected_polar: CorrectedPolarCurve | None = None
    correction_model_metadata: dict[str, object] | None = None
    ccf_history: list[CCFTrackingSnapshot] = Field(default_factory=list)
    verification_report: VerificationReport | None = None
    adaptive_refinement: AdaptiveRefinementResult | None = None
    report_draft: ExperimentReportArtifact | None = None
    final_result: ExperimentResult | None = None
    trace: list[WorkflowTraceEntry] = Field(default_factory=list)
    current_node: str = "parse_spec"
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
