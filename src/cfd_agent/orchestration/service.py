"""Composition root for deterministic experiment orchestration."""

from __future__ import annotations

from collections.abc import Callable

from cfd_agent.domain import (
    AnalysisRequest,
    CorrectedPolarCurve,
    ExperimentReportArtifact,
    ExperimentState,
    ExperimentStatus,
    ExperimentStatusView,
)
from cfd_agent.fusion import (
    CCFTracker,
    CorrectionModelService,
    IntegratedStackedVariableFidelitySurrogate,
    TrendAdequacyAssessor,
)
from cfd_agent.high_fidelity import (
    BatchInfillSelector,
    HighFidelityRunner,
    InitialHighFidelityAnchorSelector,
    build_high_fidelity_execution_backend,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.orchestration.graph import ExperimentWorkflowGraph
from cfd_agent.orchestration.llm import build_llm_client
from cfd_agent.orchestration.models import (
    ExperimentWorkflowInput,
    ExperimentWorkflowSnapshot,
    RequirementParsingRequest,
    WorkflowPlanningRequest,
)
from cfd_agent.orchestration.optimization import SurrogateOptimizationService
from cfd_agent.orchestration.tools import (
    ReportGeneratorTool,
    RequirementParserTool,
    WorkflowPlannerTool,
)
from cfd_agent.solvers import RoutedHighFidelitySolver, RoutedLowFidelitySolver
from cfd_agent.storage import (
    AnalysisRepository,
    LocalFileArtifactStore,
    build_analysis_repository,
    build_experiment_tracker,
)
from cfd_agent.settings import AppSettings, get_settings
from cfd_agent.verification import DynamicFidelityIndicatorService, RuntimeVerificationService


class AnalysisOrchestrator:
    """Top-level orchestrator exposing planning and full workflow execution."""

    def __init__(
        self,
        *,
        repository: AnalysisRepository,
        graph: ExperimentWorkflowGraph,
        requirement_parser: RequirementParserTool,
        workflow_planner: WorkflowPlannerTool,
        request_validator: Callable[[AnalysisRequest], None] | None = None,
    ) -> None:
        self._repository = repository
        self._graph = graph
        self._requirement_parser = requirement_parser
        self._workflow_planner = workflow_planner
        self._request_validator = request_validator

    def submit_analysis(self, request: AnalysisRequest) -> ExperimentState:
        """Create and persist a planned experiment without executing the workflow."""
        parsing = self._requirement_parser.run(
            RequirementParsingRequest(structured_request=request)
        )
        if self._request_validator is not None:
            self._request_validator(parsing.analysis_request)
        planning = self._workflow_planner.run(
            WorkflowPlanningRequest(analysis_request=parsing.analysis_request)
        )
        state = ExperimentState(
            request=parsing.analysis_request,
            status=ExperimentStatus.PLANNED,
            current_stage="parse_spec",
            planned_stages=planning.planned_nodes,
            notes=[parsing.summary, planning.summary],
        )
        return self._repository.create(state)

    def run_analysis(self, request: AnalysisRequest) -> ExperimentWorkflowSnapshot:
        """Execute the deterministic graph starting from a structured request."""
        return self._graph.invoke(
            ExperimentWorkflowInput(structured_request=request)
        )

    def run_analysis_from_text(self, request_text: str) -> ExperimentWorkflowSnapshot:
        """Execute the deterministic graph starting from JSON request text."""
        return self._graph.invoke(
            ExperimentWorkflowInput(request_text=request_text)
        )

    def get_analysis(self, analysis_id: str) -> ExperimentState | None:
        """Fetch the latest persisted experiment state."""
        return self._repository.get(analysis_id)

    def execute_experiment(self, request: AnalysisRequest) -> ExperimentState:
        """Run the experiment and return the persisted terminal state."""
        snapshot = self.run_analysis(request)
        if snapshot.experiment_state is None:
            msg = "workflow completed without an experiment state"
            raise RuntimeError(msg)
        return snapshot.experiment_state

    def get_status(self, analysis_id: str) -> ExperimentStatusView | None:
        """Return a compact status view for an experiment."""
        state = self.get_analysis(analysis_id)
        if state is None:
            return None
        verification_status = (
            state.verification_report.status if state.verification_report is not None else None
        )
        return ExperimentStatusView(
            analysis_id=state.analysis_id,
            status=state.status,
            current_stage=state.current_stage,
            current_iteration=state.current_iteration,
            verification_status=verification_status,
            submitted_at=state.submitted_at,
            updated_at=state.updated_at,
        )

    def get_polar(self, analysis_id: str) -> CorrectedPolarCurve | None:
        """Return the corrected polar when available."""
        state = self.get_analysis(analysis_id)
        if state is None:
            return None
        return state.corrected_polar

    def get_report(self, analysis_id: str) -> ExperimentReportArtifact | None:
        """Return the persisted report artifact when available."""
        state = self.get_analysis(analysis_id)
        if state is None:
            return None
        return state.report


def build_default_orchestrator(
    repository: AnalysisRepository | None = None,
    settings: AppSettings | None = None,
) -> AnalysisOrchestrator:
    """Construct the default deterministic orchestration stack with local mocks."""
    resolved_settings = settings or get_settings()
    repo = repository
    if repo is None:
        repo = build_analysis_repository(
            resolved_settings,
            artifact_store=LocalFileArtifactStore(resolved_settings.storage_root),
            tracker=build_experiment_tracker(resolved_settings),
        )
    llm_client = build_llm_client(resolved_settings)
    request_path_policy = resolved_settings.build_request_path_policy()
    requirement_parser = RequirementParserTool(llm_client)
    workflow_planner = WorkflowPlannerTool(llm_client)
    report_generator = ReportGeneratorTool(llm_client)
    high_fidelity_solver = RoutedHighFidelitySolver(resolved_settings)
    graph = ExperimentWorkflowGraph(
        repository=repo,
        requirement_parser=requirement_parser,
        workflow_planner=workflow_planner,
        report_generator=report_generator,
        low_fidelity_service=LowFidelitySweepService(RoutedLowFidelitySolver(resolved_settings)),
        high_fidelity_selector=InitialHighFidelityAnchorSelector(),
        batch_infill_selector=BatchInfillSelector(),
        high_fidelity_runner=HighFidelityRunner(
            repository=repo,
            backend=build_high_fidelity_execution_backend(
                resolved_settings,
                solver=high_fidelity_solver,
            ),
        ),
        correction_service=CorrectionModelService(),
        surrogate_optimization_service=SurrogateOptimizationService(),
        vf_surrogate_factory=IntegratedStackedVariableFidelitySurrogate,
        fidelity_indicator_service=DynamicFidelityIndicatorService(),
        verification_service=RuntimeVerificationService(),
        trend_assessor=TrendAdequacyAssessor(),
        ccf_tracker=CCFTracker(),
        request_validator=request_path_policy.validate_request,
    )
    return AnalysisOrchestrator(
        repository=repo,
        graph=graph,
        requirement_parser=requirement_parser,
        workflow_planner=workflow_planner,
        request_validator=request_path_policy.validate_request,
    )
