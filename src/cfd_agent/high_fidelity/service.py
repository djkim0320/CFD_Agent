"""Initial HF anchor selection and execution services."""

from __future__ import annotations

from datetime import datetime, timezone

from cfd_agent.domain import (
    AnalysisRequest,
    ExperimentState,
    ExperimentStatus,
    HFAnchorRequest,
    HFAnchorResult,
    SolverRunMetadata,
    SolverRunStatus,
)
from cfd_agent.high_fidelity.backends import HighFidelityExecutionBackend
from cfd_agent.high_fidelity.models import (
    HighFidelityExecutionConfig,
    HighFidelityExecutionReport,
    InitialAnchorSelectionResult,
)
from cfd_agent.low_fidelity import LowFidelitySweepResult
from cfd_agent.storage import AnalysisRepository


class InitialHighFidelityAnchorSelector:
    """Select the initial high-fidelity anchor set from the LF sweep output."""

    def select(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        lf_sweep_result: LowFidelitySweepResult,
    ) -> InitialAnchorSelectionResult:
        """Select a deterministic, policy-driven initial HF anchor set."""
        policy = request.anchor_policy
        budget = min(policy.initial_anchor_count, policy.max_hf_points)
        aoa_grid = lf_sweep_result.requested_aoa_deg
        selected_reasons: dict[float, list[str]] = {}
        selection_order: list[float] = []
        truncated_candidates_aoa_deg: list[float] = []
        selection_notes: list[str] = []

        def add_anchor(target_aoa_deg: float, reason: str) -> None:
            nearest_aoa_deg = self._nearest_allowed_aoa(
                target_aoa_deg=target_aoa_deg,
                aoa_grid=aoa_grid,
                selected_aoa_deg=list(selected_reasons),
                min_spacing_deg=policy.min_spacing_deg,
            )
            if nearest_aoa_deg is None:
                truncated_candidates_aoa_deg.append(round(target_aoa_deg, 8))
                return
            if nearest_aoa_deg not in selected_reasons:
                selected_reasons[nearest_aoa_deg] = []
                selection_order.append(nearest_aoa_deg)
            if reason not in selected_reasons[nearest_aoa_deg]:
                selected_reasons[nearest_aoa_deg].append(reason)

        if policy.force_include_sweep_bounds and aoa_grid:
            add_anchor(aoa_grid[0], "alpha_min")
            add_anchor(aoa_grid[-1], "alpha_max")

        if policy.include_near_zero_alpha:
            add_anchor(0.0, "alpha_near_zero")

        design_aoa_deg = policy.design_aoa_deg
        if policy.include_design_alpha and design_aoa_deg is not None:
            add_anchor(design_aoa_deg, "design_alpha")

        curvature_candidates = sorted(
            lf_sweep_result.feature_points,
            key=lambda point: abs(point.d2cl_daoa2),
            reverse=True,
        )
        added_curvature = 0
        for feature_point in curvature_candidates:
            if added_curvature >= policy.top_curvature_point_count:
                break
            existing_count = len(selected_reasons)
            add_anchor(feature_point.aoa_deg, "top_curvature")
            if len(selected_reasons) > existing_count:
                added_curvature += 1

        if policy.include_stall_neighborhood:
            stall_candidates = lf_sweep_result.regime_summary.stall_onset_candidates_aoa_deg
            aoa_index_map = {round(value, 8): index for index, value in enumerate(aoa_grid)}
            for stall_aoa_deg in stall_candidates:
                center_index = aoa_index_map.get(round(stall_aoa_deg, 8))
                if center_index is None:
                    continue
                for offset in range(
                    -policy.stall_neighborhood_point_count_each_side,
                    policy.stall_neighborhood_point_count_each_side + 1,
                ):
                    candidate_index = center_index + offset
                    if 0 <= candidate_index < len(aoa_grid):
                        reason = "stall_onset" if offset == 0 else "stall_neighborhood"
                        add_anchor(aoa_grid[candidate_index], reason)

        ordered_anchor_aoa_deg = selection_order[:budget]
        if len(ordered_anchor_aoa_deg) < len(selection_order):
            truncated_candidates_aoa_deg.extend(selection_order[budget:])

        anchor_requests = [
            HFAnchorRequest(
                analysis_id=analysis_id,
                condition=request.operating_point.model_copy(update={"aoa_deg": aoa_value}),
                iteration_index=0,
                selection_reason=";".join(selected_reasons[aoa_value]),
            )
            for aoa_value in ordered_anchor_aoa_deg
        ]

        if anchor_requests:
            selection_notes.append(
                f"Selected {len(anchor_requests)} initial HF anchors using {policy.selection_strategy}."
            )

        return InitialAnchorSelectionResult(
            analysis_id=analysis_id,
            requested_budget=budget,
            selected_anchor_requests=anchor_requests,
            truncated_candidate_aoa_deg=sorted({round(value, 8) for value in truncated_candidates_aoa_deg}),
            selection_notes=selection_notes,
        )

    @staticmethod
    def _nearest_allowed_aoa(
        *,
        target_aoa_deg: float,
        aoa_grid: list[float],
        selected_aoa_deg: list[float],
        min_spacing_deg: float,
    ) -> float | None:
        """Return the nearest AoA grid point satisfying the spacing constraint."""
        for candidate_aoa_deg in sorted(
            aoa_grid,
            key=lambda value: (abs(value - target_aoa_deg), abs(value), value),
        ):
            if any(
                abs(candidate_aoa_deg - selected) < min_spacing_deg
                and round(candidate_aoa_deg, 8) != round(selected, 8)
                for selected in selected_aoa_deg
            ):
                continue
            return round(candidate_aoa_deg, 8)
        return None

class HighFidelityRunner:
    """Execute initial HF anchor requests through a pluggable backend."""

    def __init__(
        self,
        repository: AnalysisRepository,
        backend: HighFidelityExecutionBackend,
        config: HighFidelityExecutionConfig | None = None,
    ) -> None:
        self._repository = repository
        self._backend = backend
        self._config = config or HighFidelityExecutionConfig()

    def run_initial_anchors(
        self,
        state: ExperimentState,
        selection_result: InitialAnchorSelectionResult,
    ) -> tuple[ExperimentState, HighFidelityExecutionReport]:
        """Execute the initial HF anchors and persist the updated state."""
        return self.run_anchor_batch(
            state=state,
            anchor_requests=selection_result.selected_anchor_requests,
            selection_notes=selection_result.selection_notes,
            success_stage="high_fidelity_initial_anchors_complete",
            failure_stage="high_fidelity_initial_anchors_failed",
        )

    def run_anchor_batch(
        self,
        *,
        state: ExperimentState,
        anchor_requests: list[HFAnchorRequest],
        selection_notes: list[str] | None = None,
        success_stage: str = "high_fidelity_batch_complete",
        failure_stage: str = "high_fidelity_batch_failed",
    ) -> tuple[ExperimentState, HighFidelityExecutionReport]:
        """Execute a generic HF anchor batch and persist the updated state."""
        error_messages: list[str] = []
        selected_requests = list(anchor_requests)
        notes = list(selection_notes or [])
        attempt_count = 0

        for attempt_index in range(self._config.max_retries + 1):
            attempt_count = attempt_index + 1
            try:
                solver_result = self._backend.execute(
                    analysis_id=state.analysis_id,
                    request=state.request,
                    anchor_requests=selected_requests,
                )
                updated_state = state.model_copy(
                    deep=True,
                    update={
                        "status": ExperimentStatus.RUNNING,
                        "current_stage": success_stage,
                        "updated_at": datetime.now(timezone.utc),
                        "high_fidelity_anchor_requests": [
                            *state.high_fidelity_anchor_requests,
                            *selected_requests,
                        ],
                        "high_fidelity_anchor_results": [
                            *state.high_fidelity_anchor_results,
                            *solver_result.anchor_results,
                        ],
                        "solver_runs": [
                            *state.solver_runs,
                            *solver_result.solver_runs,
                        ],
                        "notes": [
                            *state.notes,
                            *notes,
                        ],
                    },
                )
                persisted_state = self._repository.save(updated_state)
                report = HighFidelityExecutionReport(
                    analysis_id=state.analysis_id,
                    backend_name=self._backend.name,
                    attempt_count=attempt_count,
                    succeeded=True,
                    requested_anchor_count=len(selected_requests),
                    completed_anchor_count=len(solver_result.anchor_results),
                    failed_anchor_count=0,
                    error_messages=error_messages,
                )
                return persisted_state, report
            except Exception as exc:
                error_messages.append(str(exc))

        failed_results = self._build_failed_results(
            analysis_id=state.analysis_id,
            request=state.request,
            anchor_requests=selected_requests,
            error_message=error_messages[-1] if error_messages else "HF execution failed.",
        )
        updated_state = state.model_copy(
            deep=True,
            update={
                "status": ExperimentStatus.FAILED,
                "current_stage": failure_stage,
                "updated_at": datetime.now(timezone.utc),
                "high_fidelity_anchor_requests": [
                    *state.high_fidelity_anchor_requests,
                    *selected_requests,
                ],
                "high_fidelity_anchor_results": [
                    *state.high_fidelity_anchor_results,
                    *failed_results,
                ],
                "solver_runs": [
                    *state.solver_runs,
                    *(result.run_metadata for result in failed_results),
                ],
                "notes": [
                    *state.notes,
                    *notes,
                    *[f"HF execution error: {message}" for message in error_messages],
                ],
            },
        )
        persisted_state = self._repository.save(updated_state)
        report = HighFidelityExecutionReport(
            analysis_id=state.analysis_id,
            backend_name=self._backend.name,
            attempt_count=attempt_count,
            succeeded=False,
            requested_anchor_count=len(selected_requests),
            completed_anchor_count=0,
            failed_anchor_count=len(selected_requests),
            error_messages=error_messages,
        )
        return persisted_state, report

    def run_adaptive_anchors(
        self,
        state: ExperimentState,
        anchor_requests: list[HFAnchorRequest],
        *,
        selection_notes: list[str] | None = None,
    ) -> tuple[ExperimentState, HighFidelityExecutionReport]:
        """Execute adaptively selected HF anchors and persist the updated state."""
        return self.run_anchor_batch(
            state=state,
            anchor_requests=anchor_requests,
            selection_notes=selection_notes,
            success_stage="high_fidelity_adaptive_anchors_complete",
            failure_stage="high_fidelity_adaptive_anchors_failed",
        )

    @staticmethod
    def _build_failed_results(
        *,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: list[HFAnchorRequest],
        error_message: str,
    ) -> list[HFAnchorResult]:
        """Build failure records for each requested anchor point."""
        return [
            HFAnchorResult(
                anchor_request=anchor_request,
                run_metadata=SolverRunMetadata(
                    analysis_id=analysis_id,
                    solver_name=request.hf_solver.adapter_name,
                    solver_version=request.hf_solver.version,
                    fidelity=request.hf_solver.fidelity,
                    status=SolverRunStatus.FAILED,
                    condition=anchor_request.condition,
                    iteration_index=anchor_request.iteration_index,
                    error_message=error_message,
                    settings_snapshot=request.hf_solver.settings,
                ),
                message=error_message,
            )
            for anchor_request in anchor_requests
        ]
