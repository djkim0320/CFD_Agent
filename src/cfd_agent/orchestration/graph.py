"""Deterministic orchestration graph for adaptive variable-fidelity experiments."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from cfd_agent.domain import (
    AnalysisRequest,
    AdaptiveAnchorCandidate,
    ExperimentResult,
    ExperimentState,
    ExperimentStatus,
    SolverRunStatus,
    VerificationStatus,
)
from cfd_agent.fusion import CorrectionModelService, VariableFidelitySurrogate
from cfd_agent.high_fidelity import (
    BatchInfillSelector,
    HighFidelityRunner,
    InitialHighFidelityAnchorSelector,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.orchestration.models import (
    ExperimentWorkflowInput,
    ExperimentWorkflowSnapshot,
    OrchestrationGraphState,
    ReportGenerationRequest,
    RequirementParsingRequest,
    WorkflowPlanningRequest,
    WorkflowTraceEntry,
)
from cfd_agent.orchestration.optimization import SurrogateOptimizationService
from cfd_agent.orchestration.tools import (
    ReportGeneratorTool,
    RequirementParserTool,
    WorkflowPlannerTool,
)
from cfd_agent.storage import AnalysisRepository
from cfd_agent.verification import (
    AdaptiveRefinementResult,
    AnchorSelectionDecision,
    DynamicFidelityIndicatorService,
    RuntimeVerificationService,
)


class ExperimentWorkflowGraph:
    """Run the deterministic adaptive variable-fidelity workflow end to end."""

    def __init__(
        self,
        *,
        repository: AnalysisRepository,
        requirement_parser: RequirementParserTool,
        workflow_planner: WorkflowPlannerTool,
        report_generator: ReportGeneratorTool,
        low_fidelity_service: LowFidelitySweepService,
        high_fidelity_selector: InitialHighFidelityAnchorSelector,
        batch_infill_selector: BatchInfillSelector,
        high_fidelity_runner: HighFidelityRunner,
        correction_service: CorrectionModelService,
        surrogate_optimization_service: SurrogateOptimizationService,
        vf_surrogate_factory: Callable[[], VariableFidelitySurrogate],
        fidelity_indicator_service: DynamicFidelityIndicatorService,
        verification_service: RuntimeVerificationService,
        request_validator: Callable[[AnalysisRequest], None] | None = None,
    ) -> None:
        self._repository = repository
        self._requirement_parser = requirement_parser
        self._workflow_planner = workflow_planner
        self._report_generator = report_generator
        self._low_fidelity_service = low_fidelity_service
        self._high_fidelity_selector = high_fidelity_selector
        self._batch_infill_selector = batch_infill_selector
        self._high_fidelity_runner = high_fidelity_runner
        self._correction_service = correction_service
        self._surrogate_optimization_service = surrogate_optimization_service
        self._vf_surrogate_factory = vf_surrogate_factory
        self._fidelity_indicator_service = fidelity_indicator_service
        self._verification_service = verification_service
        self._request_validator = request_validator

    def invoke(self, workflow_input: ExperimentWorkflowInput) -> ExperimentWorkflowSnapshot:
        """Run the deterministic workflow and return a serializable snapshot."""
        state = self._parse_spec(workflow_input)

        while state.current_node != "done":
            if state.current_node == "build_fidelity_ladder":
                state = self._build_fidelity_ladder(state)
            elif state.current_node == "run_lf_sweep":
                state = self._run_lf_sweep(state)
            elif state.current_node == "detect_regimes":
                state = self._detect_regimes(state)
            elif state.current_node == "choose_initial_hf":
                state = self._choose_initial_hf(state)
            elif state.current_node == "run_hf":
                state = self._run_hf(state)
            elif state.current_node == "fit_vf_surrogate":
                state = self._fit_vf_surrogate(state)
            elif state.current_node == "optimize_surrogate":
                state = self._optimize_surrogate(state)
            elif state.current_node == "score_candidates":
                state = self._score_candidates(state)
            elif state.current_node == "choose_batch_infill":
                state = self._choose_batch_infill(state)
            elif state.current_node == "verify":
                state = self._verify(state)
            elif state.current_node == "finalize_report":
                state = self._finalize_report(state)
            else:
                msg = f"unsupported workflow node: {state.current_node}"
                raise RuntimeError(msg)

        return ExperimentWorkflowSnapshot(
            workflow_input=workflow_input,
            analysis_request=state.request,
            requirement_parsing=state.parsed_requirement,
            workflow_planning=state.workflow_plan,
            experiment_state=state.experiment_state,
            fidelity_ladder=state.fidelity_ladder,
            low_fidelity_result=state.low_fidelity_result,
            initial_anchor_selection=state.initial_hf_selection,
            optimization_result=state.optimization_result,
            ranked_candidate_decisions=state.ranked_candidate_decisions,
            batch_infill_selection=state.batch_infill_selection,
            pending_anchor_requests=state.pending_hf_anchor_requests,
            high_fidelity_execution_reports=state.high_fidelity_execution_reports,
            correction_model_metadata=state.correction_model_metadata or {},
            adaptive_refinement=state.adaptive_refinement,
            final_report=state.report_draft,
            trace=state.trace,
        )

    def _parse_spec(self, workflow_input: ExperimentWorkflowInput) -> OrchestrationGraphState:
        """Parse the request and initialize the persisted experiment state."""
        parsing = self._requirement_parser.run(
            RequirementParsingRequest(
                request_text=workflow_input.request_text,
                structured_request=workflow_input.structured_request,
            )
        )
        if self._request_validator is not None:
            self._request_validator(parsing.analysis_request)
        planning = self._workflow_planner.run(
            WorkflowPlanningRequest(analysis_request=parsing.analysis_request)
        )
        experiment_state = self._repository.create(
            ExperimentState(
                request=parsing.analysis_request,
                status=ExperimentStatus.RUNNING,
                current_stage="parse_spec",
                planned_stages=planning.planned_nodes,
                notes=[parsing.summary, planning.summary],
            )
        )
        return OrchestrationGraphState(
            analysis_id=experiment_state.analysis_id,
            request=parsing.analysis_request,
            requirement_text=workflow_input.request_text,
            parsed_requirement=parsing,
            workflow_plan=planning,
            experiment_state=experiment_state,
            current_node="build_fidelity_ladder",
            trace=[
                WorkflowTraceEntry(
                    node_name="parse_spec",
                    stage="parse_spec",
                    message="Parsed the experiment specification and initialized workflow state.",
                )
            ],
        )

    def _build_fidelity_ladder(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Record the LF -> surrogate -> HF ladder used by the experiment."""
        surrogate = self._vf_surrogate_factory()
        fidelity_ladder = {
            "low_fidelity": {
                "adapter_name": state.request.lf_solver.adapter_name,
                "version": state.request.lf_solver.version,
            },
            "variable_fidelity_surrogate": {
                "model_name": surrogate.model_name,
            },
            "high_fidelity": {
                "adapter_name": state.request.hf_solver.adapter_name,
                "version": state.request.hf_solver.version,
            },
        }
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "build_fidelity_ladder",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        f"Fidelity ladder: {state.request.lf_solver.adapter_name} -> {surrogate.model_name} -> {state.request.hf_solver.adapter_name}.",
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "fidelity_ladder": fidelity_ladder,
                "current_node": "run_lf_sweep",
                "trace": self._append_trace(
                    state.trace,
                    node_name="build_fidelity_ladder",
                    message="Built the variable-fidelity ladder for the experiment.",
                ),
            },
        )

    def _run_lf_sweep(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Run the low-fidelity AoA sweep."""
        low_fidelity_result = self._low_fidelity_service.run(state.analysis_id, state.request)
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "run_lf_sweep",
                    "updated_at": datetime.now(timezone.utc),
                    "low_fidelity_polar": low_fidelity_result.raw_polar_curve,
                    "notes": [
                        *state.experiment_state.notes,
                        f"Ran LF sweep across {len(low_fidelity_result.requested_aoa_deg)} AoA points.",
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "low_fidelity_result": low_fidelity_result,
                "current_node": "detect_regimes",
                "trace": self._append_trace(
                    state.trace,
                    node_name="run_lf_sweep",
                    message="Completed the low-fidelity sweep across the requested AoA grid.",
                ),
            },
        )

    def _detect_regimes(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Record LF regime annotations already computed by the LF pipeline."""
        low_fidelity_result = state.low_fidelity_result
        if low_fidelity_result is None:
            msg = "low_fidelity_result is required before detect_regimes"
            raise RuntimeError(msg)

        summary = low_fidelity_result.regime_summary
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "detect_regimes",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        (
                            f"Detected LF regimes across {summary.linear_region_start_aoa_deg:g} to "
                            f"{summary.linear_region_end_aoa_deg:g} deg with "
                            f"{len(summary.nonlinear_onset_candidates_aoa_deg)} nonlinear and "
                            f"{len(summary.stall_onset_candidates_aoa_deg)} stall candidates."
                        ),
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "current_node": "choose_initial_hf",
                "trace": self._append_trace(
                    state.trace,
                    node_name="detect_regimes",
                    message="Recorded LF regime annotations and adaptive candidate regions.",
                ),
            },
        )

    def _choose_initial_hf(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Choose the deterministic initial HF anchors."""
        low_fidelity_result = state.low_fidelity_result
        if low_fidelity_result is None:
            msg = "low_fidelity_result is required before choose_initial_hf"
            raise RuntimeError(msg)

        selection = self._high_fidelity_selector.select(
            state.analysis_id,
            state.request,
            low_fidelity_result,
        )
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "choose_initial_hf",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        *selection.selection_notes,
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "initial_hf_selection": selection,
                "pending_hf_anchor_requests": list(selection.selected_anchor_requests),
                "current_node": "run_hf",
                "trace": self._append_trace(
                    state.trace,
                    node_name="choose_initial_hf",
                    message=f"Selected {len(selection.selected_anchor_requests)} initial HF anchors.",
                ),
            },
        )

    def _run_hf(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Run the current pending HF anchor batch."""
        pending_anchor_requests = list(state.pending_hf_anchor_requests)
        if not pending_anchor_requests:
            msg = "pending_hf_anchor_requests is required before run_hf"
            raise RuntimeError(msg)

        selection_notes = self._selection_notes_for_pending_batch(state)
        persisted_state, execution_report = self._high_fidelity_runner.run_anchor_batch(
            state=state.experiment_state,
            anchor_requests=pending_anchor_requests,
            selection_notes=selection_notes,
            success_stage="run_hf",
            failure_stage="run_hf",
        )
        max_batch_iteration = max(
            (anchor_request.iteration_index for anchor_request in pending_anchor_requests),
            default=persisted_state.current_iteration,
        )
        if (
            persisted_state.current_iteration != max_batch_iteration
            or persisted_state.current_stage != "run_hf"
        ):
            persisted_state = self._repository.save(
                persisted_state.model_copy(
                    deep=True,
                    update={
                        "current_iteration": max(
                            persisted_state.current_iteration,
                            max_batch_iteration,
                        ),
                        "current_stage": "run_hf",
                        "updated_at": datetime.now(timezone.utc),
                    },
                )
            )

        next_node = "finalize_report" if persisted_state.status == ExperimentStatus.FAILED else "fit_vf_surrogate"
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "pending_hf_anchor_requests": [],
                "high_fidelity_anchor_results": list(persisted_state.high_fidelity_anchor_results),
                "high_fidelity_execution_reports": [
                    *state.high_fidelity_execution_reports,
                    execution_report,
                ],
                "current_node": next_node,
                "trace": self._append_trace(
                    state.trace,
                    node_name="run_hf",
                    message=(
                        f"Executed HF batch for {execution_report.requested_anchor_count} anchors; "
                        f"{execution_report.completed_anchor_count} completed and "
                        f"{execution_report.failed_anchor_count} failed."
                    ),
                ),
            },
        )

    def _fit_vf_surrogate(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Fit the variable-fidelity surrogate and predict the corrected polar."""
        low_fidelity_result = state.low_fidelity_result
        if low_fidelity_result is None:
            msg = "low_fidelity_result is required before fit_vf_surrogate"
            raise RuntimeError(msg)
        surrogate = self._vf_surrogate_factory()
        model, corrected_polar = self._correction_service.fit_and_predict(
            request=state.request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=state.experiment_state.high_fidelity_anchor_results,
            model=surrogate,
        )
        correction_metadata = model.serialize_metadata()
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "fit_vf_surrogate",
                    "updated_at": datetime.now(timezone.utc),
                    "corrected_polar": corrected_polar,
                    "notes": [
                        *state.experiment_state.notes,
                        (
                            f"Fit {corrected_polar.model_name} on "
                            f"{corrected_polar.training_anchor_count} HF anchors."
                        ),
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "corrected_polar": corrected_polar,
                "correction_model_metadata": correction_metadata,
                "current_node": "optimize_surrogate",
                "trace": self._append_trace(
                    state.trace,
                    node_name="fit_vf_surrogate",
                    message="Fit the variable-fidelity surrogate and predicted the corrected polar.",
                ),
            },
        )

    def _optimize_surrogate(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Optimize the current corrected surrogate before deciding on new HF truth updates."""
        corrected_polar = state.corrected_polar
        if corrected_polar is None:
            msg = "corrected_polar is required before optimize_surrogate"
            raise RuntimeError(msg)

        optimization_result = self._surrogate_optimization_service.optimize(
            request=state.request,
            corrected_polar=corrected_polar,
            iteration_index=state.experiment_state.current_iteration,
            previous_result=state.experiment_state.optimization_result,
        )
        summary = (
            optimization_result.history[-1].summary
            if optimization_result.history
            else "No surrogate optimization objective configured."
        )
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "optimize_surrogate",
                    "updated_at": datetime.now(timezone.utc),
                    "optimization_result": optimization_result,
                    "notes": [
                        *state.experiment_state.notes,
                        summary,
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "optimization_result": optimization_result,
                "current_node": "score_candidates",
                "trace": self._append_trace(
                    state.trace,
                    node_name="optimize_surrogate",
                    message=summary,
                ),
            },
        )

    def _score_candidates(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Score adaptive HF candidates using the DFI-style policy layer."""
        low_fidelity_result = state.low_fidelity_result
        corrected_polar = state.corrected_polar
        if low_fidelity_result is None or corrected_polar is None:
            msg = "low_fidelity_result and corrected_polar are required before score_candidates"
            raise RuntimeError(msg)

        ranked_candidates = self._fidelity_indicator_service.rank_candidates(
            request=state.request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            occupied_aoa_deg=self._occupied_hf_anchor_aoa_deg(state.experiment_state),
            selection_limit=self._remaining_hf_budget(state.experiment_state),
        )
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "score_candidates",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        f"Scored {len(ranked_candidates)} adaptive HF candidates.",
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "ranked_candidate_decisions": ranked_candidates,
                "current_node": "choose_batch_infill",
                "trace": self._append_trace(
                    state.trace,
                    node_name="score_candidates",
                    message=f"Scored {len(ranked_candidates)} candidates for adaptive HF evaluation.",
                ),
            },
        )

    def _choose_batch_infill(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Choose a diverse adaptive HF batch from the ranked candidates."""
        remaining_budget = self._remaining_hf_budget(state.experiment_state)
        batch_size = min(
            state.request.verification_policy.adaptive_refinement.proposal_count,
            remaining_budget,
        )
        selection = self._batch_infill_selector.select(
            analysis_id=state.analysis_id,
            request=state.request,
            ranked_candidates=state.ranked_candidate_decisions,
            batch_size=batch_size,
            iteration_index=state.experiment_state.current_iteration + 1,
            occupied_aoa_deg=self._occupied_hf_anchor_aoa_deg(state.experiment_state),
        )
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "choose_batch_infill",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        *selection.selection_notes,
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "batch_infill_selection": selection,
                "current_node": "verify",
                "trace": self._append_trace(
                    state.trace,
                    node_name="choose_batch_infill",
                    message=f"Selected {len(selection.selected_anchor_requests)} adaptive HF infill anchors.",
                ),
            },
        )

    def _verify(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Verify the corrected polar and decide whether to refine or finalize."""
        low_fidelity_result = state.low_fidelity_result
        corrected_polar = state.corrected_polar
        if low_fidelity_result is None or corrected_polar is None:
            msg = "low_fidelity_result and corrected_polar are required before verify"
            raise RuntimeError(msg)

        precomputed_refinement = self._build_precomputed_refinement(state)
        verification_report, adaptive_refinement = self._verification_service.evaluate(
            analysis_id=state.analysis_id,
            request=state.request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=state.experiment_state.high_fidelity_anchor_results,
            current_iteration=state.experiment_state.current_iteration,
            adaptive_refinement=precomputed_refinement,
        )
        pending_anchor_requests = (
            list(adaptive_refinement.selected_anchor_requests)
            if (
                adaptive_refinement is not None
                and verification_report.status == VerificationStatus.NEEDS_MORE_HF
            )
            else []
        )
        next_node = "run_hf" if pending_anchor_requests else "finalize_report"
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "verify",
                    "updated_at": datetime.now(timezone.utc),
                    "verification_report": verification_report,
                    "notes": [
                        *state.experiment_state.notes,
                        verification_report.summary or "Verification completed.",
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "verification_report": verification_report,
                "adaptive_refinement": adaptive_refinement,
                "pending_hf_anchor_requests": pending_anchor_requests,
                "current_node": next_node,
                "trace": self._append_trace(
                    state.trace,
                    node_name="verify",
                    message=verification_report.summary or "Verification completed.",
                ),
            },
        )

    def _finalize_report(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Finalize the experiment result and generate the report artifact."""
        verification_report = state.experiment_state.verification_report
        if state.experiment_state.status == ExperimentStatus.FAILED:
            final_status = ExperimentStatus.FAILED
        elif verification_report is not None and verification_report.status == VerificationStatus.PASS:
            final_status = ExperimentStatus.COMPLETED
        elif verification_report is not None and verification_report.status == VerificationStatus.FAIL:
            final_status = ExperimentStatus.FAILED
        else:
            final_status = state.experiment_state.status

        completed_at = datetime.now(timezone.utc)
        final_result = ExperimentResult(
            analysis_id=state.analysis_id,
            status=final_status,
            low_fidelity_polar=state.experiment_state.low_fidelity_polar,
            high_fidelity_anchor_results=state.experiment_state.high_fidelity_anchor_results,
            corrected_polar=state.corrected_polar or state.experiment_state.corrected_polar,
            optimization_result=state.optimization_result or state.experiment_state.optimization_result,
            verification_report=verification_report,
            completed_at=completed_at,
        )
        pre_report_state = state.experiment_state.model_copy(
            deep=True,
            update={
                "status": final_status,
                "current_stage": "finalize_report",
                "updated_at": completed_at,
                "corrected_polar": state.corrected_polar or state.experiment_state.corrected_polar,
                "optimization_result": state.optimization_result or state.experiment_state.optimization_result,
                "result": final_result,
            },
        )
        report = self._report_generator.run(
            ReportGenerationRequest(
                experiment_state=pre_report_state,
                requirement_summary=state.parsed_requirement.summary if state.parsed_requirement else None,
                workflow_summary=state.workflow_plan.summary if state.workflow_plan else None,
                correction_model_metadata=state.correction_model_metadata or {},
                adaptive_refinement=state.adaptive_refinement,
            )
        )
        finalized_result = final_result.model_copy(update={"report": report})
        finalized_state = self._repository.save(
            pre_report_state.model_copy(
                deep=True,
                update={
                    "report": report,
                    "result": finalized_result,
                    "updated_at": datetime.now(timezone.utc),
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": finalized_state,
                "report_draft": report,
                "final_result": finalized_result,
                "current_node": "done",
                "trace": self._append_trace(
                    state.trace,
                    node_name="finalize_report",
                    message=f"Finalized the experiment with status {final_status.value}.",
                ),
            },
        )

    @staticmethod
    def _append_trace(
        trace: list[WorkflowTraceEntry],
        *,
        node_name: str,
        message: str,
    ) -> list[WorkflowTraceEntry]:
        """Return the trace with one appended node entry."""
        return [
            *trace,
            WorkflowTraceEntry(
                node_name=node_name,
                stage=node_name,
                message=message,
            ),
        ]

    @staticmethod
    def _selection_notes_for_pending_batch(state: OrchestrationGraphState) -> list[str]:
        """Return the selection notes that explain the current pending HF batch."""
        pending_aoa_deg = {
            round(anchor_request.condition.aoa_deg, 8)
            for anchor_request in state.pending_hf_anchor_requests
        }
        if state.batch_infill_selection is not None:
            batch_aoa_deg = {
                round(anchor_request.condition.aoa_deg, 8)
                for anchor_request in state.batch_infill_selection.selected_anchor_requests
            }
            if pending_aoa_deg == batch_aoa_deg:
                return list(state.batch_infill_selection.selection_notes)
        if state.initial_hf_selection is not None:
            initial_aoa_deg = {
                round(anchor_request.condition.aoa_deg, 8)
                for anchor_request in state.initial_hf_selection.selected_anchor_requests
            }
            if pending_aoa_deg == initial_aoa_deg:
                return list(state.initial_hf_selection.selection_notes)
        return []

    def _remaining_hf_budget(self, experiment_state: ExperimentState) -> int:
        """Return the remaining unique successful HF anchor budget."""
        occupied = self._occupied_hf_anchor_aoa_deg(experiment_state)
        return max(experiment_state.request.anchor_policy.max_hf_points - len(occupied), 0)

    @staticmethod
    def _occupied_hf_anchor_aoa_deg(experiment_state: ExperimentState) -> list[float]:
        """Return AoA values already covered by successful HF anchors."""
        return sorted(
            {
                round(result.anchor_request.condition.aoa_deg, 8)
                for result in experiment_state.high_fidelity_anchor_results
                if result.run_metadata.status == SolverRunStatus.SUCCEEDED
                and result.polar_point is not None
            }
        )

    def _build_precomputed_refinement(
        self,
        state: OrchestrationGraphState,
    ) -> AdaptiveRefinementResult | None:
        """Translate scored candidates plus batch infill into the verifier input shape."""
        if not state.ranked_candidate_decisions and state.batch_infill_selection is None:
            return None

        selected_anchor_requests = (
            list(state.batch_infill_selection.selected_anchor_requests)
            if state.batch_infill_selection is not None
            else []
        )
        ranked_candidates = [
            self._decision_to_candidate(decision)
            for decision in state.ranked_candidate_decisions
        ]
        selection_notes = (
            list(state.batch_infill_selection.selection_notes)
            if state.batch_infill_selection is not None
            else [f"Ranked {len(ranked_candidates)} adaptive candidates."]
        )
        return AdaptiveRefinementResult(
            analysis_id=state.analysis_id,
            selected_anchor_requests=selected_anchor_requests,
            ranked_candidates=ranked_candidates,
            selection_notes=selection_notes,
        )

    @staticmethod
    def _decision_to_candidate(decision: AnchorSelectionDecision) -> AdaptiveAnchorCandidate:
        """Convert a ranked candidate decision into the verifier report shape."""
        return AdaptiveAnchorCandidate(
            aoa_deg=decision.candidate.condition.aoa_deg,
            total_score=decision.total_score,
            uncertainty_score=decision.uncertainty_score,
            estimated_discrepancy_score=decision.estimated_discrepancy_score,
            regime_transition_score=decision.regime_transition_score,
            constraint_score=decision.constraint_proximity_score,
            reasons=list(decision.rationale),
        )
