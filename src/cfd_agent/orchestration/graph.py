"""Deterministic LangGraph workflow for multi-fidelity experiments."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from cfd_agent.domain import (
    AnalysisRequest,
    ExperimentResult,
    ExperimentState,
    ExperimentStatus,
    HFAnchorRequest,
    VerificationStatus,
)
from cfd_agent.fusion import CorrectionModelService
from cfd_agent.high_fidelity import (
    HighFidelityExecutionReport,
    HighFidelityRunner,
    InitialAnchorSelectionResult,
    InitialHighFidelityAnchorSelector,
)
from cfd_agent.low_fidelity import LowFidelitySweepResult, LowFidelitySweepService
from cfd_agent.orchestration.models import (
    ExperimentWorkflowInput,
    ExperimentWorkflowSnapshot,
    GeneratedExperimentReport,
    ReportGenerationRequest,
    RequirementParsingRequest,
    RequirementParsingResult,
    WorkflowPlanningRequest,
    WorkflowPlanningResult,
    WorkflowTraceEntry,
)
from cfd_agent.orchestration.tools import (
    ReportGeneratorTool,
    RequirementParserTool,
    WorkflowPlannerTool,
)
from cfd_agent.storage import AnalysisRepository
from cfd_agent.verification.models import AdaptiveRefinementResult
from cfd_agent.verification.policy_impl import VerificationService as StructuredVerificationService


class WorkflowStateData(TypedDict, total=False):
    """Runtime state container used by the compiled LangGraph workflow."""

    workflow_input: ExperimentWorkflowInput
    analysis_request: AnalysisRequest
    requirement_parsing: RequirementParsingResult
    workflow_planning: WorkflowPlanningResult
    experiment_state: ExperimentState
    low_fidelity_result: LowFidelitySweepResult
    initial_anchor_selection: InitialAnchorSelectionResult
    pending_anchor_requests: list[HFAnchorRequest]
    high_fidelity_execution_reports: list[HighFidelityExecutionReport]
    correction_model_metadata: dict[str, object]
    adaptive_refinement: AdaptiveRefinementResult | None
    final_report: GeneratedExperimentReport
    trace: list[WorkflowTraceEntry]


class ExperimentWorkflowGraph:
    """Compile and run the deterministic experiment workflow graph."""

    def __init__(
        self,
        *,
        repository: AnalysisRepository,
        requirement_parser: RequirementParserTool,
        workflow_planner: WorkflowPlannerTool,
        report_generator: ReportGeneratorTool,
        low_fidelity_service: LowFidelitySweepService,
        high_fidelity_selector: InitialHighFidelityAnchorSelector,
        high_fidelity_runner: HighFidelityRunner,
        correction_service: CorrectionModelService,
        verification_service: StructuredVerificationService,
    ) -> None:
        self._repository = repository
        self._requirement_parser = requirement_parser
        self._workflow_planner = workflow_planner
        self._report_generator = report_generator
        self._low_fidelity_service = low_fidelity_service
        self._high_fidelity_selector = high_fidelity_selector
        self._high_fidelity_runner = high_fidelity_runner
        self._correction_service = correction_service
        self._verification_service = verification_service
        self._graph = self._build_graph()

    def invoke(self, workflow_input: ExperimentWorkflowInput) -> ExperimentWorkflowSnapshot:
        """Run the compiled graph and return a serializable workflow snapshot."""
        final_state = self._graph.invoke(
            {
                "workflow_input": workflow_input,
                "pending_anchor_requests": [],
                "high_fidelity_execution_reports": [],
                "correction_model_metadata": {},
                "trace": [],
            }
        )
        return ExperimentWorkflowSnapshot.model_validate(final_state)

    def _build_graph(self):
        """Compile the LangGraph workflow."""
        builder = StateGraph(WorkflowStateData)
        builder.add_node("parse_request", self._parse_request)
        builder.add_node("run_lf_sweep", self._run_lf_sweep)
        builder.add_node("detect_regimes", self._detect_regimes)
        builder.add_node("select_initial_hf_anchors", self._select_initial_hf_anchors)
        builder.add_node("run_hf", self._run_hf)
        builder.add_node("fit_correction", self._fit_correction)
        builder.add_node("verify", self._verify)
        builder.add_node("select_more_hf_if_needed", self._select_more_hf_if_needed)
        builder.add_node("finalize_report", self._finalize_report)

        builder.set_entry_point("parse_request")
        builder.add_edge("parse_request", "run_lf_sweep")
        builder.add_edge("run_lf_sweep", "detect_regimes")
        builder.add_edge("detect_regimes", "select_initial_hf_anchors")
        builder.add_edge("select_initial_hf_anchors", "run_hf")
        builder.add_conditional_edges(
            "run_hf",
            self._route_after_run_hf,
            {
                "fit_correction": "fit_correction",
                "finalize_report": "finalize_report",
            },
        )
        builder.add_edge("fit_correction", "verify")
        builder.add_conditional_edges(
            "verify",
            self._route_after_verify,
            {
                "select_more_hf_if_needed": "select_more_hf_if_needed",
                "finalize_report": "finalize_report",
            },
        )
        builder.add_edge("select_more_hf_if_needed", "run_hf")
        builder.add_edge("finalize_report", END)
        return builder.compile()

    def _parse_request(self, state: WorkflowStateData) -> WorkflowStateData:
        """Parse requirements and create the initial experiment state."""
        workflow_input = state["workflow_input"]
        parsing = self._requirement_parser.run(
            RequirementParsingRequest(
                request_text=workflow_input.request_text,
                structured_request=workflow_input.structured_request,
            )
        )
        planning = self._workflow_planner.run(
            WorkflowPlanningRequest(analysis_request=parsing.analysis_request)
        )
        experiment_state = ExperimentState(
            request=parsing.analysis_request,
            status=ExperimentStatus.PLANNED,
            current_stage="parse_request",
            planned_stages=planning.planned_nodes,
            notes=[parsing.summary, planning.summary],
        )
        persisted_state = self._repository.create(experiment_state)
        trace = self._append_trace(
            state=state,
            node_name="parse_request",
            stage="parse_request",
            message=parsing.summary,
        )
        return {
            "workflow_input": workflow_input,
            "analysis_request": parsing.analysis_request,
            "requirement_parsing": parsing,
            "workflow_planning": planning,
            "experiment_state": persisted_state,
            "trace": trace,
        }

    def _run_lf_sweep(self, state: WorkflowStateData) -> WorkflowStateData:
        """Run the deterministic LF sweep."""
        experiment_state = state["experiment_state"]
        analysis_request = state["analysis_request"]
        low_fidelity_result = self._low_fidelity_service.run(
            experiment_state.analysis_id,
            analysis_request,
        )
        updated_state = experiment_state.model_copy(
            deep=True,
            update={
                "status": ExperimentStatus.RUNNING,
                "current_stage": "run_lf_sweep",
                "updated_at": datetime.now(timezone.utc),
                "low_fidelity_polar": low_fidelity_result.raw_polar_curve,
                "solver_runs": [
                    *experiment_state.solver_runs,
                    *low_fidelity_result.raw_solver_result.solver_runs,
                ],
            },
        )
        persisted_state = self._repository.save(updated_state)
        trace = self._append_trace(
            state=state,
            node_name="run_lf_sweep",
            stage="run_lf_sweep",
            message=(
                f"Generated {len(low_fidelity_result.raw_polar_curve.points)} LF points across "
                f"{len(low_fidelity_result.requested_aoa_deg)} AoA samples."
            ),
        )
        return {
            "experiment_state": persisted_state,
            "low_fidelity_result": low_fidelity_result,
            "trace": trace,
        }

    def _detect_regimes(self, state: WorkflowStateData) -> WorkflowStateData:
        """Record the LF regime summary produced by the LF pipeline."""
        experiment_state = state["experiment_state"]
        low_fidelity_result = state["low_fidelity_result"]
        regime_summary = low_fidelity_result.regime_summary
        updated_state = experiment_state.model_copy(
            deep=True,
            update={
                "current_stage": "detect_regimes",
                "updated_at": datetime.now(timezone.utc),
                "notes": [
                    *experiment_state.notes,
                    (
                        f"Linear region: {regime_summary.linear_region_start_aoa_deg:g} to "
                        f"{regime_summary.linear_region_end_aoa_deg:g} deg."
                    ),
                ],
            },
        )
        persisted_state = self._repository.save(updated_state)
        trace = self._append_trace(
            state=state,
            node_name="detect_regimes",
            stage="detect_regimes",
            message=(
                f"Detected {len(regime_summary.nonlinear_onset_candidates_aoa_deg)} nonlinear and "
                f"{len(regime_summary.stall_onset_candidates_aoa_deg)} stall candidates."
            ),
        )
        return {
            "experiment_state": persisted_state,
            "trace": trace,
        }

    def _select_initial_hf_anchors(self, state: WorkflowStateData) -> WorkflowStateData:
        """Select the first HF anchor batch from the LF result."""
        experiment_state = state["experiment_state"]
        low_fidelity_result = state["low_fidelity_result"]
        selection = self._high_fidelity_selector.select(
            experiment_state.analysis_id,
            experiment_state.request,
            low_fidelity_result,
        )
        updated_state = experiment_state.model_copy(
            deep=True,
            update={
                "current_stage": "select_initial_hf_anchors",
                "updated_at": datetime.now(timezone.utc),
                "notes": [
                    *experiment_state.notes,
                    *selection.selection_notes,
                ],
            },
        )
        persisted_state = self._repository.save(updated_state)
        trace = self._append_trace(
            state=state,
            node_name="select_initial_hf_anchors",
            stage="select_initial_hf_anchors",
            message=f"Selected {len(selection.selected_anchor_requests)} initial HF anchors.",
        )
        return {
            "experiment_state": persisted_state,
            "initial_anchor_selection": selection,
            "pending_anchor_requests": list(selection.selected_anchor_requests),
            "trace": trace,
        }

    def _run_hf(self, state: WorkflowStateData) -> WorkflowStateData:
        """Execute the currently pending HF anchor requests."""
        experiment_state = state["experiment_state"]
        pending_anchor_requests = list(state.get("pending_anchor_requests", []))
        if not pending_anchor_requests:
            msg = "pending_anchor_requests must not be empty when run_hf executes"
            raise ValueError(msg)

        selection = state.get("initial_anchor_selection")
        if selection is None:
            selection = InitialAnchorSelectionResult(
                analysis_id=experiment_state.analysis_id,
                requested_budget=len(pending_anchor_requests),
                selected_anchor_requests=pending_anchor_requests,
                selection_notes=[],
            )
        selection_notes = (
            state.get("adaptive_refinement").selection_notes
            if state.get("adaptive_refinement") is not None
            else selection.selection_notes
        )
        updated_state, execution_report = self._high_fidelity_runner.run_initial_anchors(
            experiment_state,
            selection.model_copy(
                update={
                    "selected_anchor_requests": pending_anchor_requests,
                    "requested_budget": len(pending_anchor_requests),
                    "selection_notes": list(selection_notes),
                }
            ),
        )
        updated_state = updated_state.model_copy(
            deep=True,
            update={
                "current_stage": "run_hf",
                "updated_at": datetime.now(timezone.utc),
            },
        )
        updated_state = self._repository.save(updated_state)

        trace = self._append_trace(
            state=state,
            node_name="run_hf",
            stage="run_hf",
            message=(
                f"HF backend {execution_report.backend_name} completed "
                f"{execution_report.completed_anchor_count}/{execution_report.requested_anchor_count} anchors."
            ),
        )
        return {
            "experiment_state": updated_state,
            "pending_anchor_requests": [],
            "high_fidelity_execution_reports": [
                *state.get("high_fidelity_execution_reports", []),
                execution_report,
            ],
            "trace": trace,
        }

    def _fit_correction(self, state: WorkflowStateData) -> WorkflowStateData:
        """Fit the additive discrepancy model and predict the corrected polar."""
        experiment_state = state["experiment_state"]
        low_fidelity_polar = experiment_state.low_fidelity_polar
        if low_fidelity_polar is None:
            msg = "low_fidelity_polar is required before fitting correction"
            raise ValueError(msg)

        model, corrected_polar = self._correction_service.fit_and_predict(
            request=experiment_state.request,
            low_fidelity_polar=low_fidelity_polar,
            high_fidelity_anchor_results=experiment_state.high_fidelity_anchor_results,
        )
        model_metadata = model.serialize_metadata()
        updated_state = experiment_state.model_copy(
            deep=True,
            update={
                "current_stage": "fit_correction",
                "updated_at": datetime.now(timezone.utc),
                "corrected_polar": corrected_polar,
                "notes": [
                    *experiment_state.notes,
                    (
                        f"Fit {corrected_polar.model_name} on "
                        f"{corrected_polar.training_anchor_count} HF anchors."
                    ),
                ],
            },
        )
        persisted_state = self._repository.save(updated_state)
        trace = self._append_trace(
            state=state,
            node_name="fit_correction",
            stage="fit_correction",
            message=(
                f"Predicted corrected polar with {len(corrected_polar.points)} AoA points "
                f"using {corrected_polar.training_anchor_count} training anchors."
            ),
        )
        return {
            "experiment_state": persisted_state,
            "correction_model_metadata": model_metadata,
            "trace": trace,
        }

    def _verify(self, state: WorkflowStateData) -> WorkflowStateData:
        """Verify the corrected polar and optionally propose more HF anchors."""
        experiment_state = state["experiment_state"]
        low_fidelity_result = state["low_fidelity_result"]
        corrected_polar = experiment_state.corrected_polar
        if corrected_polar is None:
            msg = "corrected_polar is required before verification"
            raise ValueError(msg)

        verification_report, adaptive_refinement = self._verification_service.evaluate(
            analysis_id=experiment_state.analysis_id,
            request=experiment_state.request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=experiment_state.high_fidelity_anchor_results,
            current_iteration=experiment_state.current_iteration,
        )
        updated_state = experiment_state.model_copy(
            deep=True,
            update={
                "current_stage": "verify",
                "updated_at": datetime.now(timezone.utc),
                "verification_report": verification_report,
            },
        )
        persisted_state = self._repository.save(updated_state)
        trace = self._append_trace(
            state=state,
            node_name="verify",
            stage="verify",
            message=verification_report.summary or verification_report.status.value,
        )
        return {
            "experiment_state": persisted_state,
            "adaptive_refinement": adaptive_refinement,
            "trace": trace,
        }

    def _select_more_hf_if_needed(self, state: WorkflowStateData) -> WorkflowStateData:
        """Persist the adaptive HF proposal and prepare the next HF batch."""
        experiment_state = state["experiment_state"]
        adaptive_refinement = state.get("adaptive_refinement")
        if adaptive_refinement is None:
            msg = "adaptive_refinement is required when selecting more HF anchors"
            raise ValueError(msg)

        updated_state = experiment_state.model_copy(
            deep=True,
            update={
                "current_stage": "select_more_hf_if_needed",
                "current_iteration": experiment_state.current_iteration + 1,
                "updated_at": datetime.now(timezone.utc),
                "notes": [
                    *experiment_state.notes,
                    *adaptive_refinement.selection_notes,
                ],
            },
        )
        persisted_state = self._repository.save(updated_state)
        trace = self._append_trace(
            state=state,
            node_name="select_more_hf_if_needed",
            stage="select_more_hf_if_needed",
            message=(
                f"Selected {len(adaptive_refinement.selected_anchor_requests)} adaptive HF anchors."
            ),
        )
        return {
            "experiment_state": persisted_state,
            "pending_anchor_requests": list(adaptive_refinement.selected_anchor_requests),
            "trace": trace,
        }

    def _finalize_report(self, state: WorkflowStateData) -> WorkflowStateData:
        """Finalize the experiment state and generate the report artifact."""
        experiment_state = state["experiment_state"]
        verification_report = experiment_state.verification_report

        if experiment_state.status == ExperimentStatus.FAILED:
            final_status = ExperimentStatus.FAILED
        elif verification_report is not None and verification_report.status == VerificationStatus.PASS:
            final_status = ExperimentStatus.COMPLETED
        else:
            final_status = ExperimentStatus.FAILED

        completed_at = datetime.now(timezone.utc)
        final_result = ExperimentResult(
            analysis_id=experiment_state.analysis_id,
            status=final_status,
            low_fidelity_polar=experiment_state.low_fidelity_polar,
            high_fidelity_anchor_results=experiment_state.high_fidelity_anchor_results,
            corrected_polar=experiment_state.corrected_polar,
            verification_report=verification_report,
            completed_at=completed_at,
        )
        updated_state = experiment_state.model_copy(
            deep=True,
            update={
                "status": final_status,
                "current_stage": "finalize_report",
                "updated_at": completed_at,
                "result": final_result,
            },
        )
        report = self._report_generator.run(
            ReportGenerationRequest(
                experiment_state=updated_state,
                requirement_summary=(
                    state.get("requirement_parsing").summary
                    if state.get("requirement_parsing") is not None
                    else None
                ),
                workflow_summary=(
                    state.get("workflow_planning").summary
                    if state.get("workflow_planning") is not None
                    else None
                ),
                correction_model_metadata=state.get("correction_model_metadata", {}),
                adaptive_refinement=state.get("adaptive_refinement"),
            )
        )
        final_result = final_result.model_copy(update={"report": report})
        finalized_state = updated_state.model_copy(
            deep=True,
            update={
                "report": report,
                "result": final_result,
                "notes": [
                    *updated_state.notes,
                    report.summary,
                ],
            },
        )
        persisted_state = self._repository.save(finalized_state)
        trace = self._append_trace(
            state=state,
            node_name="finalize_report",
            stage="finalize_report",
            message=report.summary,
        )
        return {
            "experiment_state": persisted_state,
            "final_report": report,
            "trace": trace,
        }

    @staticmethod
    def _route_after_run_hf(state: WorkflowStateData) -> str:
        """Route HF execution either into correction fitting or finalization."""
        experiment_state = state["experiment_state"]
        if experiment_state.status == ExperimentStatus.FAILED:
            return "finalize_report"
        return "fit_correction"

    @staticmethod
    def _route_after_verify(state: WorkflowStateData) -> str:
        """Route verification either into refinement or finalization."""
        verification_report = state["experiment_state"].verification_report
        if verification_report is not None and verification_report.status == VerificationStatus.NEEDS_MORE_HF:
            return "select_more_hf_if_needed"
        return "finalize_report"

    @staticmethod
    def _append_trace(
        *,
        state: WorkflowStateData,
        node_name: str,
        stage: str,
        message: str,
    ) -> list[WorkflowTraceEntry]:
        """Return the updated orchestration trace with one appended node record."""
        return [
            *state.get("trace", []),
            WorkflowTraceEntry(node_name=node_name, stage=stage, message=message),
        ]
