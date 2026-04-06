"""Initial HF anchor selection and execution services."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

from cfd_agent.domain import (
    AdaptiveAnchorCandidate,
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
    BatchInfillSelectionConfig,
    BatchInfillSelectionResult,
    HighFidelityExecutionConfig,
    HighFidelityExecutionReport,
    InitialAnchorSelectionResult,
)
from cfd_agent.low_fidelity import LowFidelitySweepResult
from cfd_agent.storage import AnalysisRepository


class InitialAnchorPolicy:
    """Select the deterministic initial high-fidelity anchor set from the LF sweep output."""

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

        curvature_candidates = self._rank_curvature_candidates(lf_sweep_result)
        added_curvature = 0
        for feature_point in curvature_candidates:
            if added_curvature >= policy.top_curvature_point_count:
                break
            existing_count = len(selected_reasons)
            add_anchor(feature_point.aoa_deg, "top_curvature")
            if len(selected_reasons) > existing_count:
                added_curvature += 1

        if policy.include_stall_neighborhood:
            self._add_stall_region_anchors(
                add_anchor=add_anchor,
                aoa_grid=aoa_grid,
                lf_sweep_result=lf_sweep_result,
                point_count_each_side=policy.stall_neighborhood_point_count_each_side,
            )

        ordered_anchor_aoa_deg = selection_order[:budget]
        if len(ordered_anchor_aoa_deg) < len(selection_order):
            truncated_candidates_aoa_deg.extend(selection_order[budget:])

        anchor_requests = [
            HFAnchorRequest(
                analysis_id=analysis_id,
                condition=request.operating_point.model_copy(update={"aoa_deg": aoa_value}),
                iteration_index=0,
                selection_score=self._score_initial_anchor_reasons(selected_reasons[aoa_value]),
                selection_rationale=list(selected_reasons[aoa_value]),
                source_policy_name=policy.selection_strategy,
                selection_reason=";".join(selected_reasons[aoa_value]),
            )
            for aoa_value in ordered_anchor_aoa_deg
        ]

        if anchor_requests:
            selection_notes.append(
                f"Selected {len(anchor_requests)} initial HF anchors using {policy.selection_strategy}."
            )
            selection_notes.append(
                "Initial anchors include sweep bounds, reference AoA anchors, high-curvature points, and near-stall candidates."
            )

        return InitialAnchorSelectionResult(
            analysis_id=analysis_id,
            requested_budget=budget,
            selected_anchor_requests=anchor_requests,
            truncated_candidate_aoa_deg=sorted({round(value, 8) for value in truncated_candidates_aoa_deg}),
            selection_notes=selection_notes,
        )

    @staticmethod
    def _rank_curvature_candidates(lf_sweep_result: LowFidelitySweepResult):
        """Rank curvature candidates using normalized CL/CD/CM curvature magnitude."""
        feature_points = list(lf_sweep_result.feature_points)
        max_cl = max((abs(point.d2cl_daoa2) for point in feature_points), default=1e-9) or 1e-9
        max_cd = max((abs(point.d2cd_daoa2) for point in feature_points), default=1e-9) or 1e-9
        max_cm = max((abs(point.d2cm_daoa2) for point in feature_points), default=1e-9) or 1e-9
        return sorted(
            feature_points,
            key=lambda point: (
                -(
                    abs(point.d2cl_daoa2) / max_cl
                    + abs(point.d2cd_daoa2) / max_cd
                    + abs(point.d2cm_daoa2) / max_cm
                ),
                abs(point.aoa_deg),
                point.aoa_deg,
            ),
        )

    @staticmethod
    def _add_stall_region_anchors(
        *,
        add_anchor,
        aoa_grid: list[float],
        lf_sweep_result: LowFidelitySweepResult,
        point_count_each_side: int,
    ) -> None:
        """Add explicit stall-onset and near-stall anchors from LF regime annotations."""
        near_stall_candidates = lf_sweep_result.regime_summary.near_stall_region_aoa_deg
        if near_stall_candidates:
            for aoa_value in near_stall_candidates:
                if aoa_value in lf_sweep_result.regime_summary.stall_onset_candidates_aoa_deg:
                    add_anchor(aoa_value, "stall_onset")
                else:
                    add_anchor(aoa_value, "near_stall_candidate")
            return

        stall_candidates = lf_sweep_result.regime_summary.stall_onset_candidates_aoa_deg
        aoa_index_map = {round(value, 8): index for index, value in enumerate(aoa_grid)}
        for stall_aoa_deg in stall_candidates:
            center_index = aoa_index_map.get(round(stall_aoa_deg, 8))
            if center_index is None:
                continue
            for offset in range(-point_count_each_side, point_count_each_side + 1):
                candidate_index = center_index + offset
                if 0 <= candidate_index < len(aoa_grid):
                    reason = "stall_onset" if offset == 0 else "stall_neighborhood"
                    add_anchor(aoa_grid[candidate_index], reason)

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

    @staticmethod
    def _score_initial_anchor_reasons(reasons: Sequence[str]) -> float:
        """Return a deterministic score explaining why an initial anchor was seeded."""
        weights = {
            "alpha_min": 1.0,
            "alpha_max": 1.0,
            "alpha_near_zero": 0.95,
            "design_alpha": 0.95,
            "top_curvature": 0.9,
            "stall_onset": 0.95,
            "near_stall_candidate": 0.85,
            "stall_neighborhood": 0.8,
        }
        return round(sum(weights.get(reason, 0.5) for reason in reasons), 6)


class InitialHighFidelityAnchorSelector(InitialAnchorPolicy):
    """Backward-compatible alias for the deterministic initial anchor policy."""


class BatchInfillSelector:
    """Select a diverse adaptive HF batch from ranked candidate points."""

    def __init__(
        self,
        config: BatchInfillSelectionConfig | None = None,
    ) -> None:
        self._config = config or BatchInfillSelectionConfig()

    def select(
        self,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        ranked_candidates: Sequence[Any],
        batch_size: int,
        iteration_index: int,
        occupied_aoa_deg: Sequence[float] | None = None,
    ) -> BatchInfillSelectionResult:
        """Return a diverse batch of new HF anchor requests from ranked candidates."""
        occupied = [round(value, 8) for value in (occupied_aoa_deg or [])]
        normalized_candidates = self._normalize_candidates(ranked_candidates)
        remaining = list(normalized_candidates)
        selected: list[dict[str, Any]] = []
        seen_objective_labels: set[str] = set()
        notes: list[str] = []
        skipped_aoa_deg: list[float] = []

        while len(selected) < batch_size and remaining:
            strict_eligible = [
                candidate
                for candidate in remaining
                if self._is_spacing_eligible(
                    aoa_deg=candidate["aoa_deg"],
                    occupied_aoa_deg=occupied,
                    selected_aoa_deg=[item["aoa_deg"] for item in selected],
                    min_spacing_deg=self._config.min_spacing_deg,
                )
            ]
            eligible = strict_eligible
            if not eligible and self._config.allow_spacing_relaxation:
                eligible = [
                    candidate
                    for candidate in remaining
                    if round(candidate["aoa_deg"], 8) not in occupied
                    and all(round(candidate["aoa_deg"], 8) != round(item["aoa_deg"], 8) for item in selected)
                ]
                if eligible and "Relaxed spacing constraints to fill the requested infill batch." not in notes:
                    notes.append("Relaxed spacing constraints to fill the requested infill batch.")
            if not eligible:
                break

            best_candidate = max(
                eligible,
                key=lambda candidate: self._selection_utility(
                    candidate=candidate,
                    occupied_aoa_deg=occupied,
                    selected_aoa_deg=[item["aoa_deg"] for item in selected],
                    seen_objective_labels=seen_objective_labels,
                ),
            )
            selected.append(best_candidate)
            seen_objective_labels.update(best_candidate["objective_labels"])
            remaining = [
                candidate
                for candidate in remaining
                if round(candidate["aoa_deg"], 8) != round(best_candidate["aoa_deg"], 8)
            ]

        skipped_aoa_deg.extend(candidate["aoa_deg"] for candidate in remaining)
        selected_anchor_requests = [
            HFAnchorRequest(
                analysis_id=analysis_id,
                condition=request.operating_point.model_copy(update={"aoa_deg": candidate["aoa_deg"]}),
                iteration_index=iteration_index,
                selection_score=candidate["total_score"],
                selection_rationale=list(candidate["rationale"] or ["adaptive_priority"]),
                source_policy_name=candidate["source_policy_name"],
                selection_reason=candidate["selection_reason"],
            )
            for candidate in selected
        ]
        if selected_anchor_requests:
            notes.append(
                f"Selected {len(selected_anchor_requests)} adaptive HF anchors with diversity-aware infill."
            )
        return BatchInfillSelectionResult(
            analysis_id=analysis_id,
            requested_batch_size=batch_size,
            selected_anchor_requests=selected_anchor_requests,
            skipped_candidate_aoa_deg=sorted({round(value, 8) for value in skipped_aoa_deg}),
            selection_notes=notes,
        )

    def _normalize_candidates(self, ranked_candidates: Sequence[Any]) -> list[dict[str, Any]]:
        """Normalize supported candidate record types for infill selection."""
        normalized: list[dict[str, Any]] = []
        for source_rank, candidate in enumerate(ranked_candidates, start=1):
            if hasattr(candidate, "candidate") and hasattr(candidate.candidate, "condition"):
                aoa_deg = float(candidate.candidate.condition.aoa_deg)
                total_score = float(getattr(candidate, "total_score"))
                rationale = list(getattr(candidate, "rationale", []))
                objective_labels = self._objective_labels_from_scores(
                    uncertainty_score=float(getattr(candidate, "uncertainty_score", 0.0)),
                    discrepancy_score=float(getattr(candidate, "estimated_discrepancy_score", 0.0)),
                    regime_score=float(getattr(candidate, "regime_transition_score", 0.0)),
                    constraint_score=float(getattr(candidate, "constraint_proximity_score", 0.0)),
                )
            elif isinstance(candidate, AdaptiveAnchorCandidate):
                aoa_deg = float(candidate.aoa_deg)
                total_score = float(candidate.total_score)
                rationale = list(candidate.reasons)
                objective_labels = self._objective_labels_from_scores(
                    uncertainty_score=float(candidate.uncertainty_score),
                    discrepancy_score=float(candidate.estimated_discrepancy_score),
                    regime_score=float(candidate.regime_transition_score),
                    constraint_score=float(candidate.constraint_score),
                )
            else:
                continue

            selection_reason = "batch_infill:" + "; ".join(rationale or ["adaptive_priority"])
            normalized.append(
                {
                    "aoa_deg": aoa_deg,
                    "total_score": total_score,
                    "rationale": rationale,
                    "objective_labels": objective_labels,
                    "selection_reason": selection_reason,
                    "source_policy_name": "batch_infill_selector",
                    "source_rank": source_rank,
                }
            )

        normalized.sort(
            key=lambda item: (
                -item["total_score"],
                item["source_rank"],
                abs(item["aoa_deg"]),
                item["aoa_deg"],
            )
        )
        return normalized

    def _selection_utility(
        self,
        *,
        candidate: dict[str, Any],
        occupied_aoa_deg: Sequence[float],
        selected_aoa_deg: Sequence[float],
        seen_objective_labels: set[str],
    ) -> tuple[float, float, float, float, int, float, float]:
        """Return a deterministic utility tuple for greedy diverse infill selection."""
        spacing_bonus = self._spacing_bonus(
            aoa_deg=candidate["aoa_deg"],
            occupied_aoa_deg=occupied_aoa_deg,
            selected_aoa_deg=selected_aoa_deg,
        )
        objective_bonus = self._objective_diversity_bonus(
            objective_labels=candidate["objective_labels"],
            seen_objective_labels=seen_objective_labels,
        )
        utility = (
            candidate["total_score"]
            + self._config.spacing_bonus_weight * spacing_bonus
            + self._config.objective_diversity_weight * objective_bonus
        )
        return (
            utility,
            candidate["total_score"],
            objective_bonus,
            spacing_bonus,
            -candidate["source_rank"],
            -abs(candidate["aoa_deg"]),
            -candidate["aoa_deg"],
        )

    @staticmethod
    def _objective_labels_from_scores(
        *,
        uncertainty_score: float,
        discrepancy_score: float,
        regime_score: float,
        constraint_score: float,
    ) -> list[str]:
        """Derive dominant objective labels from the candidate score breakdown."""
        components = {
            "uncertainty": uncertainty_score,
            "discrepancy": discrepancy_score,
            "regime_transition": regime_score,
            "constraint": constraint_score,
        }
        max_score = max(components.values(), default=0.0)
        if max_score <= 0.0:
            return ["overall"]
        threshold = max_score * 0.6
        return [label for label, value in components.items() if value >= threshold and value > 0.0]

    def _spacing_bonus(
        self,
        *,
        aoa_deg: float,
        occupied_aoa_deg: Sequence[float],
        selected_aoa_deg: Sequence[float],
    ) -> float:
        """Prefer candidates that improve AoA coverage away from current anchors."""
        compared = [*occupied_aoa_deg, *selected_aoa_deg]
        if not compared:
            return 1.0
        nearest_distance = min(abs(aoa_deg - occupied) for occupied in compared)
        return min(nearest_distance / max(self._config.min_spacing_deg, 1e-6), 2.0)

    @staticmethod
    def _objective_diversity_bonus(
        *,
        objective_labels: Sequence[str],
        seen_objective_labels: set[str],
    ) -> float:
        """Prefer candidates that add new objective coverage to the selected batch."""
        if not objective_labels:
            return 0.0
        if not seen_objective_labels:
            return 1.0
        new_labels = [label for label in objective_labels if label not in seen_objective_labels]
        return len(new_labels) / len(objective_labels)

    @staticmethod
    def _is_spacing_eligible(
        *,
        aoa_deg: float,
        occupied_aoa_deg: Sequence[float],
        selected_aoa_deg: Sequence[float],
        min_spacing_deg: float,
    ) -> bool:
        """Return whether a candidate respects the requested spacing against anchors and current selections."""
        compared = [*occupied_aoa_deg, *selected_aoa_deg]
        return all(abs(aoa_deg - occupied) >= min_spacing_deg for occupied in compared)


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
        pending_requests = list(selected_requests)
        collected_solver_runs: list[SolverRunMetadata] = []
        collected_run_ids: set[str] = set()
        completed_results_by_key: dict[tuple[object, ...], HFAnchorResult] = {}
        failed_run_by_key: dict[tuple[object, ...], SolverRunMetadata] = {}
        attempt_count = 0
        max_attempts = self._config.max_retries + 1

        for attempt_index in range(max_attempts):
            if not pending_requests:
                break
            attempt_count = attempt_index + 1
            try:
                solver_result = self._backend.execute(
                    analysis_id=state.analysis_id,
                    request=state.request,
                    anchor_requests=pending_requests,
                )
            except Exception as exc:
                self._record_error_message(error_messages, str(exc))
                if attempt_count >= max_attempts:
                    break
                continue

            for solver_run in solver_result.solver_runs:
                self._collect_solver_run(
                    collected_solver_runs=collected_solver_runs,
                    collected_run_ids=collected_run_ids,
                    solver_run=solver_run,
                )

            succeeded_keys: set[tuple[object, ...]] = set()
            for anchor_result in solver_result.anchor_results:
                anchor_key = self._anchor_key(anchor_result.anchor_request)
                if self._is_successful_anchor_result(anchor_result):
                    succeeded_keys.add(anchor_key)
                    completed_results_by_key[anchor_key] = anchor_result
                    self._collect_solver_run(
                        collected_solver_runs=collected_solver_runs,
                        collected_run_ids=collected_run_ids,
                        solver_run=anchor_result.run_metadata,
                    )
                    continue

                failed_run = self._coerce_failed_anchor_run(anchor_result)
                failed_run_by_key[anchor_key] = failed_run
                self._record_error_message(
                    error_messages,
                    failed_run.error_message,
                )
                self._collect_solver_run(
                    collected_solver_runs=collected_solver_runs,
                    collected_run_ids=collected_run_ids,
                    solver_run=failed_run,
                )

            pending_key_set = {self._anchor_key(anchor_request) for anchor_request in pending_requests}
            for solver_run in solver_result.solver_runs:
                if solver_run.status != SolverRunStatus.FAILED or solver_run.condition is None:
                    continue
                run_key = self._run_key(solver_run)
                if run_key not in pending_key_set:
                    continue
                failed_run_by_key[run_key] = solver_run
                self._record_error_message(error_messages, solver_run.error_message)

            pending_requests = [
                anchor_request
                for anchor_request in pending_requests
                if self._anchor_key(anchor_request) not in succeeded_keys
            ]
            if not pending_requests:
                ordered_results = self._ordered_batch_results(
                    anchor_requests=selected_requests,
                    completed_results_by_key=completed_results_by_key,
                    failed_run_by_key=failed_run_by_key,
                    analysis_id=state.analysis_id,
                    request=state.request,
                    default_error_message=(
                        error_messages[-1] if error_messages else "HF execution failed."
                    ),
                )
                updated_state = state.model_copy(
                    deep=True,
                    update={
                        "status": ExperimentStatus.RUNNING,
                        "current_stage": success_stage,
                        "updated_at": datetime.now(timezone.utc),
                        "high_fidelity_anchor_requests": [
                            *state.high_fidelity_anchor_requests,
                            *ordered_results["anchor_requests"],
                        ],
                        "high_fidelity_anchor_results": [
                            *state.high_fidelity_anchor_results,
                            *ordered_results["anchor_results"],
                        ],
                        "solver_runs": [
                            *state.solver_runs,
                            *collected_solver_runs,
                            *ordered_results["synthetic_failure_runs"],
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
                    completed_anchor_count=len(completed_results_by_key),
                    failed_anchor_count=0,
                    error_messages=error_messages,
                )
                return persisted_state, report

            if attempt_count >= max_attempts:
                break

        ordered_results = self._ordered_batch_results(
            analysis_id=state.analysis_id,
            request=state.request,
            anchor_requests=selected_requests,
            completed_results_by_key=completed_results_by_key,
            failed_run_by_key=failed_run_by_key,
            default_error_message=error_messages[-1] if error_messages else "HF execution failed.",
        )
        updated_state = state.model_copy(
            deep=True,
            update={
                "status": ExperimentStatus.FAILED,
                "current_stage": failure_stage,
                "updated_at": datetime.now(timezone.utc),
                "high_fidelity_anchor_requests": [
                    *state.high_fidelity_anchor_requests,
                    *ordered_results["anchor_requests"],
                ],
                "high_fidelity_anchor_results": [
                    *state.high_fidelity_anchor_results,
                    *ordered_results["anchor_results"],
                ],
                "solver_runs": [
                    *state.solver_runs,
                    *collected_solver_runs,
                    *ordered_results["synthetic_failure_runs"],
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
            completed_anchor_count=len(completed_results_by_key),
            failed_anchor_count=len(selected_requests) - len(completed_results_by_key),
            error_messages=error_messages,
        )
        return persisted_state, report

    @staticmethod
    def _record_error_message(error_messages: list[str], message: str | None) -> None:
        """Preserve distinct non-empty error messages in the order they occur."""
        if not message:
            return
        if message not in error_messages:
            error_messages.append(message)

    @staticmethod
    def _is_successful_anchor_result(anchor_result: HFAnchorResult) -> bool:
        """Return whether an anchor result is actually complete and usable."""
        return (
            anchor_result.run_metadata.status == SolverRunStatus.SUCCEEDED
            and anchor_result.polar_point is not None
        )

    @staticmethod
    def _coerce_failed_anchor_run(anchor_result: HFAnchorResult) -> SolverRunMetadata:
        """Normalize an invalid or failed anchor result into failed run metadata."""
        error_message = anchor_result.run_metadata.error_message
        if not error_message:
            if anchor_result.run_metadata.status == SolverRunStatus.SUCCEEDED:
                error_message = "HF anchor result was missing a polar point."
            else:
                error_message = "HF anchor result failed."

        condition = anchor_result.run_metadata.condition or anchor_result.anchor_request.condition
        return anchor_result.run_metadata.model_copy(
            update={
                "status": SolverRunStatus.FAILED,
                "condition": condition,
                "iteration_index": anchor_result.anchor_request.iteration_index,
                "error_message": error_message,
            }
        )

    @staticmethod
    def _collect_solver_run(
        *,
        collected_solver_runs: list[SolverRunMetadata],
        collected_run_ids: set[str],
        solver_run: SolverRunMetadata,
    ) -> None:
        """Append one solver run at most once so partial backend records are preserved."""
        if solver_run.run_id in collected_run_ids:
            return
        collected_run_ids.add(solver_run.run_id)
        collected_solver_runs.append(solver_run)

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

    @staticmethod
    def _anchor_key(anchor_request: HFAnchorRequest) -> tuple[object, ...]:
        """Return a stable key for one requested HF anchor."""
        return (
            round(anchor_request.condition.aoa_deg, 8),
            round(anchor_request.condition.mach, 8),
            round(anchor_request.condition.reynolds, 3),
            round(anchor_request.condition.sideslip_deg, 8),
            anchor_request.iteration_index,
        )

    @staticmethod
    def _run_key(solver_run: SolverRunMetadata) -> tuple[object, ...] | None:
        """Return a request-comparable key for one solver run when possible."""
        if solver_run.condition is None:
            return None
        return (
            round(solver_run.condition.aoa_deg, 8),
            round(solver_run.condition.mach, 8),
            round(solver_run.condition.reynolds, 3),
            round(solver_run.condition.sideslip_deg, 8),
            solver_run.iteration_index,
        )

    def _ordered_batch_results(
        self,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: list[HFAnchorRequest],
        completed_results_by_key: dict[tuple[object, ...], HFAnchorResult],
        failed_run_by_key: dict[tuple[object, ...], SolverRunMetadata],
        default_error_message: str,
    ) -> dict[str, list[object]]:
        """Return one final per-anchor result in request order plus synthetic failures."""
        ordered_anchor_results: list[HFAnchorResult] = []
        ordered_anchor_requests: list[HFAnchorRequest] = []
        synthetic_failure_runs: list[SolverRunMetadata] = []

        for anchor_request in anchor_requests:
            anchor_key = self._anchor_key(anchor_request)
            ordered_anchor_requests.append(anchor_request)
            if anchor_key in completed_results_by_key:
                ordered_anchor_results.append(completed_results_by_key[anchor_key])
                continue

            failure_run = failed_run_by_key.get(anchor_key)
            if failure_run is None:
                failure_result = self._build_failed_results(
                    analysis_id=analysis_id,
                    request=request,
                    anchor_requests=[anchor_request],
                    error_message=default_error_message,
                )[0]
                synthetic_failure_runs.append(failure_result.run_metadata)
                ordered_anchor_results.append(failure_result)
                continue

            ordered_anchor_results.append(
                HFAnchorResult(
                    anchor_request=anchor_request,
                    run_metadata=failure_run,
                    message=failure_run.error_message or default_error_message,
                )
            )

        return {
            "anchor_requests": ordered_anchor_requests,
            "anchor_results": ordered_anchor_results,
            "synthetic_failure_runs": synthetic_failure_runs,
        }
