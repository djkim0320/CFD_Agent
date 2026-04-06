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
from cfd_agent.fusion import (
    CCFComponents,
    CCFTracker,
    CorrectionModelService,
    TrendAdequacyAssessment,
    TrendAdequacyAssessor,
    TrendAdequacyClass,
    VariableFidelitySurrogate,
)
from cfd_agent.high_fidelity import (
    BatchInfillSelector,
    HighFidelityRunner,
    InitialHighFidelityAnchorSelector,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.orchestration.models import (
    DFIArtifactSnapshot,
    ExperimentWorkflowInput,
    ExperimentWorkflowSnapshot,
    InfillStrategySnapshot,
    OrchestrationGraphState,
    ReportGenerationRequest,
    RequirementParsingRequest,
    SurrogateStackSnapshot,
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
        trend_assessor: TrendAdequacyAssessor | None = None,
        ccf_tracker: CCFTracker | None = None,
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
        self._trend_assessor = trend_assessor or TrendAdequacyAssessor()
        self._ccf_tracker = ccf_tracker or CCFTracker()
        self._request_validator = request_validator

    def invoke(self, workflow_input: ExperimentWorkflowInput) -> ExperimentWorkflowSnapshot:
        """Run the deterministic workflow and return a serializable snapshot."""
        state = self._parse_spec(workflow_input)

        while state.current_node != "done":
            if state.current_node == "initial_sampling":
                state = self._initial_sampling(state)
            elif state.current_node == "lf_sweep":
                state = self._lf_sweep(state)
            elif state.current_node == "initial_hf_seeds":
                state = self._initial_hf_seeds(state)
            elif state.current_node == "trend_assessment":
                state = self._trend_assessment(state)
            elif state.current_node == "build_vf_backbone":
                state = self._build_vf_backbone(state)
            elif state.current_node == "build_additive_bridge_if_possible":
                state = self._build_additive_bridge_if_possible(state)
            elif state.current_node == "optional_gradient_path":
                state = self._optional_gradient_path(state)
            elif state.current_node == "compute_dfi_surface":
                state = self._compute_dfi_surface(state)
            elif state.current_node == "choose_hybrid_infill_batch":
                state = self._choose_hybrid_infill_batch(state)
            elif state.current_node == "decide_lf_or_hf_per_candidate":
                state = self._decide_lf_or_hf_per_candidate(state)
            elif state.current_node == "update_surrogate_dfi_and_ccf":
                state = self._update_surrogate_dfi_and_ccf(state)
            elif state.current_node == "fit_vf_surrogate":
                state = self._build_vf_backbone(state)
            elif state.current_node == "optimize_surrogate":
                state = self._optimize_surrogate(state)
            elif state.current_node == "score_candidates":
                state = self._compute_dfi_surface(state)
            elif state.current_node == "choose_batch_infill":
                state = self._choose_hybrid_infill_batch(state)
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
            trend_adequacy_history=state.trend_adequacy_history,
            surrogate_stack_history=state.surrogate_stack_history,
            ranked_candidate_decisions=state.ranked_candidate_decisions,
            dfi_artifact_history=state.dfi_artifact_history,
            batch_infill_selection=state.batch_infill_selection,
            infill_strategy_history=state.infill_strategy_history,
            pending_anchor_requests=state.pending_hf_anchor_requests,
            high_fidelity_execution_reports=state.high_fidelity_execution_reports,
            ccf_history=state.ccf_history,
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
            current_node="initial_sampling",
            trace=[
                WorkflowTraceEntry(
                    node_name="parse_spec",
                    stage="parse_spec",
                    message="Parsed the experiment specification and initialized workflow state.",
                )
            ],
        )

    def _initial_sampling(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Record the initial LF -> surrogate -> HF ladder before any sampling runs."""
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
                    "current_stage": "initial_sampling",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        f"Fidelity ladder: {state.request.lf_solver.adapter_name} -> {surrogate.model_name} -> {state.request.hf_solver.adapter_name}.",
                    ],
                    "workflow_metadata": self._with_workflow_metadata(
                        state.experiment_state.workflow_metadata,
                        fidelity_ladder=fidelity_ladder,
                    ),
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "fidelity_ladder": fidelity_ladder,
                "current_node": "lf_sweep",
                "trace": self._append_trace(
                    state.trace,
                    node_name="initial_sampling",
                    message="Initialized the blended variable-fidelity workflow and recorded the fidelity ladder.",
                ),
            },
        )

    def _lf_sweep(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Run the low-fidelity AoA sweep."""
        low_fidelity_result = self._low_fidelity_service.run(state.analysis_id, state.request)
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "lf_sweep",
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
                "current_node": "initial_hf_seeds",
                "trace": self._append_trace(
                    state.trace,
                    node_name="lf_sweep",
                    message="Completed the low-fidelity sweep across the requested AoA grid.",
                ),
            },
        )

    def _initial_hf_seeds(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Select and execute the initial or loop-carried HF seed batch."""
        low_fidelity_result = state.low_fidelity_result
        if low_fidelity_result is None:
            msg = "low_fidelity_result is required before initial_hf_seeds"
            raise RuntimeError(msg)

        summary = low_fidelity_result.regime_summary
        selection = state.initial_hf_selection
        pending_anchor_requests = list(state.pending_hf_anchor_requests)
        if not pending_anchor_requests:
            selection = self._high_fidelity_selector.select(
                state.analysis_id,
                state.request,
                low_fidelity_result,
            )
            pending_anchor_requests = list(selection.selected_anchor_requests)

        if not pending_anchor_requests:
            msg = "initial_hf_seeds requires at least one pending HF anchor request"
            raise RuntimeError(msg)

        selection_notes = self._selection_notes_for_pending_batch(state)
        if selection is not None and not selection_notes:
            selection_notes = list(selection.selection_notes)
        persisted_state, execution_report = self._high_fidelity_runner.run_anchor_batch(
            state=state.experiment_state,
            anchor_requests=pending_anchor_requests,
            selection_notes=selection_notes,
            success_stage="initial_hf_seeds",
            failure_stage="initial_hf_seeds",
        )
        max_batch_iteration = max(
            (anchor_request.iteration_index for anchor_request in pending_anchor_requests),
            default=persisted_state.current_iteration,
        )
        if (
            persisted_state.current_iteration != max_batch_iteration
            or persisted_state.current_stage != "initial_hf_seeds"
        ):
            persisted_state = self._repository.save(
                persisted_state.model_copy(
                    deep=True,
                    update={
                        "current_iteration": max(
                            persisted_state.current_iteration,
                            max_batch_iteration,
                        ),
                        "current_stage": "initial_hf_seeds",
                        "updated_at": datetime.now(timezone.utc),
                        "notes": [
                            *persisted_state.notes,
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

        next_node = "finalize_report" if persisted_state.status == ExperimentStatus.FAILED else "trend_assessment"
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "initial_hf_selection": selection,
                "pending_hf_anchor_requests": [],
                "high_fidelity_anchor_results": list(persisted_state.high_fidelity_anchor_results),
                "high_fidelity_execution_reports": [
                    *state.high_fidelity_execution_reports,
                    execution_report,
                ],
                "current_node": next_node,
                "trace": self._append_trace(
                    state.trace,
                    node_name="initial_hf_seeds",
                    message=(
                        f"Executed the HF seed batch for {execution_report.requested_anchor_count} anchors; "
                        f"{execution_report.completed_anchor_count} completed and "
                        f"{execution_report.failed_anchor_count} failed."
                    ),
                ),
            },
        )

    def _trend_assessment(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Assess LF/HF trend adequacy before building the surrogate stack."""
        low_fidelity_result = state.low_fidelity_result
        if low_fidelity_result is None:
            msg = "low_fidelity_result is required before trend_assessment"
            raise RuntimeError(msg)

        assessment = self._assess_trend_adequacy(
            request=state.request,
            low_fidelity_result=low_fidelity_result,
            high_fidelity_anchor_results=state.experiment_state.high_fidelity_anchor_results,
        )
        trend_history = [*state.trend_adequacy_history, assessment]
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "trend_assessment",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        assessment.summary or "Trend adequacy assessment completed.",
                    ],
                    "workflow_metadata": self._with_workflow_metadata(
                        state.experiment_state.workflow_metadata,
                        trend_adequacy_history=[
                            item.model_dump(mode="json") for item in trend_history
                        ],
                    ),
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "trend_adequacy_history": trend_history,
                "current_node": "build_vf_backbone",
                "trace": self._append_trace(
                    state.trace,
                    node_name="trend_assessment",
                    message=assessment.summary or "Trend adequacy assessment completed.",
                ),
            },
        )

    def _build_vf_backbone(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Fit the blended VF backbone and update the corrected surrogate state."""
        low_fidelity_result = state.low_fidelity_result
        if low_fidelity_result is None:
            msg = "low_fidelity_result is required before build_vf_backbone"
            raise RuntimeError(msg)
        surrogate = self._vf_surrogate_factory()
        model, corrected_polar = self._correction_service.fit_and_predict(
            request=state.request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=state.experiment_state.high_fidelity_anchor_results,
            model=surrogate,
        )
        correction_metadata = model.serialize_metadata()
        optimization_result = self._surrogate_optimization_service.optimize(
            request=state.request,
            corrected_polar=corrected_polar,
            iteration_index=state.experiment_state.current_iteration,
            previous_result=state.experiment_state.optimization_result,
        )
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "build_vf_backbone",
                    "updated_at": datetime.now(timezone.utc),
                    "corrected_polar": corrected_polar,
                    "optimization_result": optimization_result,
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
                "optimization_result": optimization_result,
                "correction_model_metadata": correction_metadata,
                "current_node": "build_additive_bridge_if_possible",
                "trace": self._append_trace(
                    state.trace,
                    node_name="build_vf_backbone",
                    message="Built the global variable-fidelity backbone and updated the corrected surrogate.",
                ),
            },
        )

    def _optimize_surrogate(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Backward-compatible alias for older graph plans with a separate optimize node."""
        corrected_polar = state.corrected_polar
        if corrected_polar is None:
            msg = "corrected_polar is required before optimize_surrogate"
            raise RuntimeError(msg)

        optimization_result = state.optimization_result or self._surrogate_optimization_service.optimize(
            request=state.request,
            corrected_polar=corrected_polar,
            iteration_index=state.experiment_state.current_iteration,
            previous_result=state.experiment_state.optimization_result,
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
                        "Surrogate optimization already completed; advancing to DFI surface scoring.",
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "optimization_result": optimization_result,
                "current_node": "compute_dfi_surface",
                "trace": self._append_trace(
                    state.trace,
                    node_name="optimize_surrogate",
                    message="Reused the surrogate optimization result and advanced to DFI scoring.",
                ),
            },
        )

    def _build_additive_bridge_if_possible(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Record whether the local additive bridge is active in the current surrogate stack."""
        correction_metadata = state.correction_model_metadata or {}
        bridge_metadata = (
            correction_metadata.get("bridge", {})
            if isinstance(correction_metadata.get("bridge", {}), dict)
            else {}
        )
        backbone_metadata = (
            correction_metadata.get("backbone", {})
            if isinstance(correction_metadata.get("backbone", {}), dict)
            else {}
        )
        latest_trend = state.trend_adequacy_history[-1] if state.trend_adequacy_history else None
        bridge_training_count = int(correction_metadata.get("bridge_training_sample_count", 0) or 0)
        stack_snapshot = SurrogateStackSnapshot(
            iteration_index=state.experiment_state.current_iteration,
            model_name=str(correction_metadata.get("model_name", state.corrected_polar.model_name if state.corrected_polar else "unknown")),
            backbone_model_name=str(backbone_metadata.get("model_name", "")) or None,
            backbone_training_sample_count=int(backbone_metadata.get("training_sample_count", correction_metadata.get("training_sample_count", 0)) or 0),
            bridge_model_name=str(bridge_metadata.get("model_name", "")) or None,
            bridge_training_sample_count=bridge_training_count,
            bridge_enabled=bool(bridge_training_count > 0 or bridge_metadata.get("enabled", False)),
            gradient_path_enabled=False,
            conservative_mode=bool(latest_trend and latest_trend.classification == TrendAdequacyClass.POOR),
            metadata=correction_metadata,
        )
        stack_history = [*state.surrogate_stack_history, stack_snapshot]
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "build_additive_bridge_if_possible",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        (
                            "Enabled additive bridge discrepancy layer."
                            if stack_snapshot.bridge_enabled
                            else "No collocated discrepancy anchors were available; additive bridge remains disabled."
                        ),
                    ],
                    "workflow_metadata": self._with_workflow_metadata(
                        state.experiment_state.workflow_metadata,
                        surrogate_stack_history=[
                            item.model_dump(mode="json") for item in stack_history
                        ],
                    ),
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "surrogate_stack_history": stack_history,
                "current_node": "optional_gradient_path",
                "trace": self._append_trace(
                    state.trace,
                    node_name="build_additive_bridge_if_possible",
                    message=(
                        "Recorded additive bridge activation for the current surrogate stack."
                    ),
                ),
            },
        )

    def _optional_gradient_path(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Persist the current gradient-path status for the blended workflow."""
        stack_history = list(state.surrogate_stack_history)
        if stack_history:
            latest_stack = stack_history[-1].model_copy(update={"gradient_path_enabled": False})
            stack_history[-1] = latest_stack
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "optional_gradient_path",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        "Gradient-enhanced path is not enabled in the current deterministic mock-first workflow.",
                    ],
                    "workflow_metadata": self._with_workflow_metadata(
                        state.experiment_state.workflow_metadata,
                        surrogate_stack_history=[
                            item.model_dump(mode="json") for item in stack_history
                        ],
                        gradient_path={
                            "enabled": False,
                            "reason": "gradient-enhanced path is not enabled in the current deterministic mock-first workflow",
                        },
                    ),
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "surrogate_stack_history": stack_history,
                "current_node": "compute_dfi_surface",
                "trace": self._append_trace(
                    state.trace,
                    node_name="optional_gradient_path",
                    message="Recorded the optional gradient path status for the current workflow iteration.",
                ),
            },
        )

    def _compute_dfi_surface(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Compute the adaptive DFI surface over the corrected surrogate."""
        low_fidelity_result = state.low_fidelity_result
        corrected_polar = state.corrected_polar
        if low_fidelity_result is None or corrected_polar is None:
            msg = "low_fidelity_result and corrected_polar are required before compute_dfi_surface"
            raise RuntimeError(msg)

        conservative_mode = (
            bool(state.trend_adequacy_history)
            and state.trend_adequacy_history[-1].classification == TrendAdequacyClass.POOR
        )
        high_fidelity_results_for_dfi = (
            [] if conservative_mode else state.experiment_state.high_fidelity_anchor_results
        )
        ranked_candidates = self._fidelity_indicator_service.rank_candidates(
            request=state.request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=high_fidelity_results_for_dfi,
            occupied_aoa_deg=self._occupied_hf_anchor_aoa_deg(state.experiment_state),
            selection_limit=self._remaining_hf_budget(state.experiment_state),
        )
        dfi_snapshot = DFIArtifactSnapshot(
            iteration_index=state.experiment_state.current_iteration,
            candidate_count=len(ranked_candidates),
            selected_count=sum(1 for decision in ranked_candidates if decision.selected),
            collocated_discrepancy_sample_count=max(
                (decision.candidate.collocated_discrepancy_sample_count for decision in ranked_candidates),
                default=0,
            ),
            indicator_names=[decision.indicator_name.value for decision in ranked_candidates],
            selected_indicator_names=[
                decision.indicator_name.value for decision in ranked_candidates if decision.selected
            ],
            selected_aoa_deg=[
                decision.candidate.condition.aoa_deg for decision in ranked_candidates if decision.selected
            ],
            conservative_mode=conservative_mode,
            rationale=(
                ["poor trend adequacy forces conservative B-DFI routing"]
                if conservative_mode
                else ["DFI routing uses discrepancy support when collocated anchors exist"]
            ),
            ranked_decisions=ranked_candidates,
        )
        dfi_history = [*state.dfi_artifact_history, dfi_snapshot]
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "compute_dfi_surface",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        f"Computed a DFI surface over {len(ranked_candidates)} adaptive candidates.",
                    ],
                    "workflow_metadata": self._with_workflow_metadata(
                        state.experiment_state.workflow_metadata,
                        dfi_artifact_history=[
                            item.model_dump(mode="json") for item in dfi_history
                        ],
                    ),
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "ranked_candidate_decisions": ranked_candidates,
                "dfi_artifact_history": dfi_history,
                "current_node": "choose_hybrid_infill_batch",
                "trace": self._append_trace(
                    state.trace,
                    node_name="compute_dfi_surface",
                    message=f"Computed DFI scores for {len(ranked_candidates)} adaptive candidates.",
                ),
            },
        )

    def _choose_hybrid_infill_batch(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Choose the adaptive hybrid infill batch from the DFI-ranked candidates."""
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
        infill_snapshot = InfillStrategySnapshot(
            iteration_index=state.experiment_state.current_iteration + 1,
            strategy_name=(
                selection.selected_anchor_requests[0].source_infill_strategy
                if selection.selected_anchor_requests
                else "hybrid_3point_v1"
            ),
            selected_aoa_deg=[
                anchor.condition.aoa_deg for anchor in selection.selected_anchor_requests
            ],
            selection_notes=list(selection.selection_notes),
        )
        infill_history = [*state.infill_strategy_history, infill_snapshot]
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "choose_hybrid_infill_batch",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        *selection.selection_notes,
                    ],
                    "workflow_metadata": self._with_workflow_metadata(
                        state.experiment_state.workflow_metadata,
                        infill_strategy_history=[
                            item.model_dump(mode="json") for item in infill_history
                        ],
                    ),
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "batch_infill_selection": selection,
                "infill_strategy_history": infill_history,
                "current_node": "decide_lf_or_hf_per_candidate",
                "trace": self._append_trace(
                    state.trace,
                    node_name="choose_hybrid_infill_batch",
                    message=f"Selected {len(selection.selected_anchor_requests)} adaptive HF infill anchors.",
                ),
            },
        )

    def _decide_lf_or_hf_per_candidate(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Persist the HF-vs-surrogate decision outcome for the ranked candidate batch."""
        selection = state.batch_infill_selection
        if selection is None:
            msg = "batch_infill_selection is required before decide_lf_or_hf_per_candidate"
            raise RuntimeError(msg)
        selected_aoa_deg = [anchor.condition.aoa_deg for anchor in selection.selected_anchor_requests]
        message = (
            f"Marked {len(selected_aoa_deg)} candidates for HF truth maintenance; "
            f"remaining candidates stay on the corrected surrogate."
        )
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "decide_lf_or_hf_per_candidate",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        message,
                    ],
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "current_node": "update_surrogate_dfi_and_ccf",
                "trace": self._append_trace(
                    state.trace,
                    node_name="decide_lf_or_hf_per_candidate",
                    message=message,
                ),
            },
        )

    def _update_surrogate_dfi_and_ccf(self, state: OrchestrationGraphState) -> OrchestrationGraphState:
        """Track CCF and persist blended-workflow metadata before verification."""
        latest_dfi = state.dfi_artifact_history[-1] if state.dfi_artifact_history else None
        latest_trend = state.trend_adequacy_history[-1] if state.trend_adequacy_history else None
        latest_stack = state.surrogate_stack_history[-1] if state.surrogate_stack_history else None
        ranked_candidates = state.ranked_candidate_decisions
        selected_decisions = [decision for decision in ranked_candidates if decision.selected]
        ccf_snapshot = self._ccf_tracker.track(
            CCFComponents(
                hf_function=float(latest_stack.bridge_training_sample_count if latest_stack is not None else 0.0),
                hf_gradient=float(
                    sum(decision.indicator_probability for decision in selected_decisions) / len(selected_decisions)
                ) if selected_decisions else 0.0,
                lf_function=float(latest_trend.aggregate_score if latest_trend is not None else 0.0),
                lf_gradient=float(
                    sum(decision.regime_transition_score for decision in ranked_candidates) / len(ranked_candidates)
                ) if ranked_candidates else 0.0,
            )
        )
        ccf_history = [*state.ccf_history, ccf_snapshot]
        correction_metadata = dict(state.correction_model_metadata or {})
        correction_metadata["trend_adequacy"] = (
            latest_trend.model_dump(mode="json") if latest_trend is not None else None
        )
        correction_metadata["surrogate_stack"] = (
            latest_stack.model_dump(mode="json") if latest_stack is not None else None
        )
        correction_metadata["dfi"] = latest_dfi.model_dump(mode="json") if latest_dfi is not None else None
        correction_metadata["ccf"] = [snapshot.model_dump(mode="json") for snapshot in ccf_history]
        persisted_state = self._repository.save(
            state.experiment_state.model_copy(
                deep=True,
                update={
                    "current_stage": "update_surrogate_dfi_and_ccf",
                    "updated_at": datetime.now(timezone.utc),
                    "notes": [
                        *state.experiment_state.notes,
                        f"Tracked CCF history length {len(ccf_history)} and persisted blended workflow metadata.",
                    ],
                    "workflow_metadata": self._with_workflow_metadata(
                        state.experiment_state.workflow_metadata,
                        ccf_history=[snapshot.model_dump(mode="json") for snapshot in ccf_history],
                        trend_adequacy_history=[
                            item.model_dump(mode="json") for item in state.trend_adequacy_history
                        ],
                        surrogate_stack_history=[
                            item.model_dump(mode="json") for item in state.surrogate_stack_history
                        ],
                        dfi_artifact_history=[
                            item.model_dump(mode="json") for item in state.dfi_artifact_history
                        ],
                        infill_strategy_history=[
                            item.model_dump(mode="json") for item in state.infill_strategy_history
                        ],
                    ),
                },
            )
        )
        return state.model_copy(
            deep=True,
            update={
                "experiment_state": persisted_state,
                "ccf_history": ccf_history,
                "correction_model_metadata": correction_metadata,
                "current_node": "verify",
                "trace": self._append_trace(
                    state.trace,
                    node_name="update_surrogate_dfi_and_ccf",
                    message="Updated CCF tracking and persisted the blended workflow metadata bundle.",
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
        next_node = "initial_hf_seeds" if pending_anchor_requests else "finalize_report"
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
                    "workflow_metadata": self._with_workflow_metadata(
                        state.experiment_state.workflow_metadata,
                        latest_verification=verification_report.model_dump(mode="json"),
                    ),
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
        final_workflow_metadata = self._with_workflow_metadata(
            state.experiment_state.workflow_metadata,
            finalized_with_metadata=True,
        )
        final_result = ExperimentResult(
            analysis_id=state.analysis_id,
            status=final_status,
            low_fidelity_polar=state.experiment_state.low_fidelity_polar,
            high_fidelity_anchor_results=state.experiment_state.high_fidelity_anchor_results,
            corrected_polar=state.corrected_polar or state.experiment_state.corrected_polar,
            optimization_result=state.optimization_result or state.experiment_state.optimization_result,
            verification_report=verification_report,
            workflow_metadata=final_workflow_metadata,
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
                "workflow_metadata": final_workflow_metadata,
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

    def _assess_trend_adequacy(
        self,
        *,
        request: AnalysisRequest,
        low_fidelity_result,
        high_fidelity_anchor_results,
    ) -> TrendAdequacyAssessment:
        """Return the latest LF/HF trend adequacy assessment."""
        training_points = self._build_collocated_training_points(
            request=request,
            low_fidelity_result=low_fidelity_result,
            high_fidelity_anchor_results=high_fidelity_anchor_results,
        )
        if not training_points:
            return TrendAdequacyAssessment(
                classification=TrendAdequacyClass.UNCERTAIN,
                aggregate_score=0.5,
                rank_agreement_score=0.5,
                normalized_discrepancy_score=0.5,
                normalized_discrepancy_value=0.0,
                regime_alignment_score=0.0,
                training_sample_count=0,
                reference_transition_count=0,
                rationale=[
                    "classified_as=uncertain",
                    "no collocated LF/HF discrepancy samples were available",
                ],
                summary="LF/HF trend adequacy is uncertain because no collocated discrepancy samples are available.",
            )
        reference_transition_aoa_deg = [
            *low_fidelity_result.regime_summary.nonlinear_onset_candidates_aoa_deg,
            *low_fidelity_result.regime_summary.stall_onset_candidates_aoa_deg,
        ]
        return self._trend_assessor.assess(
            training_points,
            reference_transition_aoa_deg=reference_transition_aoa_deg,
        )

    def _build_collocated_training_points(
        self,
        *,
        request: AnalysisRequest,
        low_fidelity_result,
        high_fidelity_anchor_results,
    ) -> list[object]:
        """Build optional collocated training points for trend and bridge diagnostics."""
        low_fidelity_points = list(low_fidelity_result.raw_polar_curve.points)
        tolerance_deg = 0.25
        training_points: list[object] = []
        for result in high_fidelity_anchor_results:
            if result.run_metadata.status != SolverRunStatus.SUCCEEDED or result.polar_point is None:
                continue
            nearest_low_fidelity_point = min(
                low_fidelity_points,
                key=lambda point: abs(point.condition.aoa_deg - result.polar_point.condition.aoa_deg),
            )
            if abs(nearest_low_fidelity_point.condition.aoa_deg - result.polar_point.condition.aoa_deg) > tolerance_deg:
                continue
            training_points.append(
                self._correction_service.build_training_points(
                    request=request,
                    low_fidelity_polar=low_fidelity_result.raw_polar_curve,
                    high_fidelity_anchor_results=[result],
                    anchor_pairing_tolerance_deg=tolerance_deg,
                )[0]
            )
        return training_points

    @staticmethod
    def _with_workflow_metadata(
        current_metadata: dict[str, object],
        **updates: object,
    ) -> dict[str, object]:
        """Return workflow metadata merged with JSON-safe updates."""
        merged = dict(current_metadata)
        merged.update(updates)
        return merged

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
