"""Tests for initial HF anchor selection and execution."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from cfd_agent.domain import (
    AdaptiveAnchorCandidate,
    AerodynamicCoefficients,
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    ExperimentState,
    ExperimentStatus,
    AoASweepRequest,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    HFAnchorResult,
    PolarCurve,
    PolarPoint,
    SampleSource,
    SolverRunMetadata,
    SolverRunStatus,
    SolverSpec,
    VerificationPolicy,
)
from cfd_agent.high_fidelity import (
    BatchInfillStrategy,
    BatchInfillSelectionConfig,
    BatchInfillSelector,
    HighFidelityExecutionBackend,
    HighFidelityExecutionConfig,
    HighFidelityRunner,
    InitialAnchorPolicy,
    InitialHighFidelityAnchorSelector,
    LocalHighFidelityExecutionBackend,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver, SolverAdapterResult
from cfd_agent.storage import InMemoryAnalysisRepository


def make_request() -> AnalysisRequest:
    """Create a representative analysis request for HF pipeline tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=2.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_aoa_deg=-6.0, stop_aoa_deg=18.0, step_aoa_deg=1.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(
            initial_anchor_count=9,
            max_hf_points=9,
            min_spacing_deg=1.0,
            design_aoa_deg=6.0,
            top_curvature_point_count=2,
            stall_neighborhood_point_count_each_side=1,
        ),
        verification_policy=VerificationPolicy(),
    )


def make_state(request: AnalysisRequest) -> ExperimentState:
    """Create a representative experiment state before HF execution."""
    lf_result = LowFidelitySweepService(MockLowFidelitySolver()).run("analysis-test", request)
    return ExperimentState(
        analysis_id="analysis-test",
        request=request,
        status=ExperimentStatus.RUNNING,
        current_stage="low_fidelity_complete",
        low_fidelity_polar=lf_result.raw_polar_curve,
    )


class FailOnceThenSucceedBackend(HighFidelityExecutionBackend):
    """Test backend that fails a fixed number of times before succeeding."""

    name = "fail-n-times"

    def __init__(self, failures_before_success: int = 1) -> None:
        self.calls = 0
        self._failures_before_success = failures_before_success
        self._delegate = LocalHighFidelityExecutionBackend(MockHighFidelitySolver())

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests,
    ) -> SolverAdapterResult:
        self.calls += 1
        if self.calls <= self._failures_before_success:
            raise RuntimeError("transient hf backend error")
        return self._delegate.execute(analysis_id, request, anchor_requests)


class DistinctMessageRetryBackend(HighFidelityExecutionBackend):
    """Backend that raises a sequence of exceptions before optionally succeeding."""

    name = "distinct-message-retry"

    def __init__(self, messages: list[str], *, succeed_after_messages: bool) -> None:
        self.calls = 0
        self._messages = list(messages)
        self._succeed_after_messages = succeed_after_messages
        self._delegate = LocalHighFidelityExecutionBackend(MockHighFidelitySolver())

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests,
    ) -> SolverAdapterResult:
        if self.calls < len(self._messages):
            message = self._messages[self.calls]
            self.calls += 1
            raise RuntimeError(message)

        self.calls += 1
        if not self._succeed_after_messages:
            raise RuntimeError(self._messages[-1] if self._messages else "persistent hf backend error")
        return self._delegate.execute(analysis_id, request, anchor_requests)


class AlwaysFailBackend(HighFidelityExecutionBackend):
    """Test backend that always fails for retry/failure-reporting checks."""

    name = "always-fail"

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests,
    ) -> SolverAdapterResult:
        del analysis_id, request, anchor_requests
        raise RuntimeError("persistent hf backend error")


def make_anchor_requests(request: AnalysisRequest) -> list[HFAnchorRequest]:
    """Create a small deterministic anchor batch for retry tests."""
    return [
        HFAnchorRequest(
            analysis_id="analysis-test",
            condition=request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
            iteration_index=0,
            selection_score=1.0 - 0.1 * index,
            selection_rationale=["manual_test_anchor", f"aoa_{aoa_deg:g}"],
            source_policy_name="test_policy",
            selection_reason="test",
        )
        for index, aoa_deg in enumerate((0.0, 8.0))
    ]


def make_partial_result(
    *,
    analysis_id: str,
    request: AnalysisRequest,
    anchor_requests: list[HFAnchorRequest],
    succeeded_anchor_indices: list[int],
    failed_anchor_indices: list[int],
    error_message: str,
) -> SolverAdapterResult:
    """Build a mixed-status solver result with explicit per-anchor run records."""
    anchor_results: list[HFAnchorResult] = []
    solver_runs: list[SolverRunMetadata] = []
    points: list[PolarPoint] = []

    for index in succeeded_anchor_indices:
        anchor_request = anchor_requests[index]
        run_metadata = SolverRunMetadata(
            run_id=f"{analysis_id}-hf-success-{index}",
            analysis_id=analysis_id,
            solver_name=request.hf_solver.adapter_name,
            solver_version=request.hf_solver.version,
            fidelity=Fidelity.HIGH,
            status=SolverRunStatus.SUCCEEDED,
            condition=anchor_request.condition,
            iteration_index=anchor_request.iteration_index,
            wall_time_seconds=0.2,
            settings_snapshot=request.hf_solver.settings,
        )
        polar_point = PolarPoint(
            condition=anchor_request.condition,
            coefficients=AerodynamicCoefficients(
                cl=0.2 + 0.05 * index,
                cd=0.01 + 0.001 * index,
                cm=-0.03 - 0.002 * index,
            ),
            source=SampleSource.HIGH_FIDELITY,
            run_id=run_metadata.run_id,
        )
        anchor_results.append(
            HFAnchorResult(
                anchor_request=anchor_request,
                run_metadata=run_metadata,
                polar_point=polar_point,
            )
        )
        solver_runs.append(run_metadata)
        points.append(polar_point)

    for index in failed_anchor_indices:
        anchor_request = anchor_requests[index]
        solver_runs.append(
            SolverRunMetadata(
                run_id=f"{analysis_id}-hf-fail-{index}",
                analysis_id=analysis_id,
                solver_name=request.hf_solver.adapter_name,
                solver_version=request.hf_solver.version,
                fidelity=Fidelity.HIGH,
                status=SolverRunStatus.FAILED,
                condition=anchor_request.condition,
                iteration_index=anchor_request.iteration_index,
                error_message=error_message,
                settings_snapshot=request.hf_solver.settings,
            )
        )

    return SolverAdapterResult(
        solver_name=request.hf_solver.adapter_name,
        solver_version=request.hf_solver.version,
        fidelity=Fidelity.HIGH,
        source=SampleSource.HIGH_FIDELITY,
        requested_aoa_deg=[point.condition.aoa_deg for point in points],
        polar_curve=PolarCurve(
            source=SampleSource.HIGH_FIDELITY,
            label="partial-hf",
            points=points,
        ),
        solver_runs=solver_runs,
        anchor_results=anchor_results,
    )


class PartialFailureThenSucceedBackend(HighFidelityExecutionBackend):
    """Backend that returns one success and one failure before recovering."""

    name = "partial-then-succeed"

    def __init__(self) -> None:
        self.calls = 0
        self.requested_anchor_counts: list[int] = []

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: list[HFAnchorRequest],
    ) -> SolverAdapterResult:
        self.calls += 1
        self.requested_anchor_counts.append(len(anchor_requests))
        if self.calls == 1:
            return make_partial_result(
                analysis_id=analysis_id,
                request=request,
                anchor_requests=anchor_requests,
                succeeded_anchor_indices=[0],
                failed_anchor_indices=[1],
                error_message="anchor convergence failure",
            )
        return LocalHighFidelityExecutionBackend(MockHighFidelitySolver()).execute(
            analysis_id,
            request,
            anchor_requests,
        )


class PartialFailureAlwaysBackend(HighFidelityExecutionBackend):
    """Backend that leaves one anchor failing on every attempt."""

    name = "partial-always-fail"

    def __init__(self) -> None:
        self.calls = 0
        self.requested_anchor_counts: list[int] = []

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: list[HFAnchorRequest],
    ) -> SolverAdapterResult:
        self.calls += 1
        self.requested_anchor_counts.append(len(anchor_requests))
        if len(anchor_requests) == 1:
            return make_partial_result(
                analysis_id=analysis_id,
                request=request,
                anchor_requests=anchor_requests,
                succeeded_anchor_indices=[],
                failed_anchor_indices=[0],
                error_message="anchor still diverged",
            )
        return make_partial_result(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
            succeeded_anchor_indices=[0],
            failed_anchor_indices=[1],
            error_message="anchor still diverged",
        )


class FailedAnchorResultThenSucceedBackend(HighFidelityExecutionBackend):
    """Backend that first returns failed anchor results, then succeeds on retry."""

    name = "failed-anchor-result-then-succeed"

    def __init__(self) -> None:
        self.calls = 0
        self.requested_anchor_counts: list[int] = []

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: list[HFAnchorRequest],
    ):
        self.calls += 1
        self.requested_anchor_counts.append(len(anchor_requests))
        if self.calls == 1:
            failed_anchor_results = [
                HFAnchorResult(
                    anchor_request=anchor_request,
                    run_metadata=SolverRunMetadata(
                        run_id=f"{analysis_id}-failed-anchor-{index}",
                        analysis_id=analysis_id,
                        solver_name=request.hf_solver.adapter_name,
                        solver_version=request.hf_solver.version,
                        fidelity=Fidelity.HIGH,
                        status=SolverRunStatus.FAILED,
                        condition=anchor_request.condition,
                        iteration_index=anchor_request.iteration_index,
                        error_message="backend returned failed anchor result",
                        settings_snapshot=request.hf_solver.settings,
                    ),
                    message="backend returned failed anchor result",
                )
                for index, anchor_request in enumerate(anchor_requests)
            ]
            return SimpleNamespace(
                solver_runs=[],
                anchor_results=failed_anchor_results,
            )

        return LocalHighFidelityExecutionBackend(MockHighFidelitySolver()).execute(
            analysis_id,
            request,
            anchor_requests,
        )


class MixedAnchorResultBackend(HighFidelityExecutionBackend):
    """Backend that returns one succeeded anchor result and one failed anchor result."""

    name = "mixed-anchor-result-backend"

    def __init__(self) -> None:
        self.calls = 0
        self.requested_anchor_counts: list[int] = []

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: list[HFAnchorRequest],
    ):
        self.calls += 1
        self.requested_anchor_counts.append(len(anchor_requests))
        if self.calls == 1:
            successful_result = LocalHighFidelityExecutionBackend(MockHighFidelitySolver()).execute(
                analysis_id,
                request,
                [anchor_requests[0]],
            ).anchor_results[0]
            failed_result = HFAnchorResult(
                anchor_request=anchor_requests[1],
                run_metadata=SolverRunMetadata(
                    run_id=f"{analysis_id}-mixed-failed-1",
                    analysis_id=analysis_id,
                    solver_name=request.hf_solver.adapter_name,
                    solver_version=request.hf_solver.version,
                    fidelity=Fidelity.HIGH,
                    status=SolverRunStatus.FAILED,
                    condition=anchor_requests[1].condition,
                    iteration_index=anchor_requests[1].iteration_index,
                    error_message="mixed anchor failure",
                    settings_snapshot=request.hf_solver.settings,
                ),
                message="mixed anchor failure",
            )
            return SimpleNamespace(
                solver_runs=[failed_result.run_metadata],
                anchor_results=[successful_result, failed_result],
            )

        return LocalHighFidelityExecutionBackend(MockHighFidelitySolver()).execute(
            analysis_id,
            request,
            anchor_requests,
        )


class IncompleteAnchorResultBackend(HighFidelityExecutionBackend):
    """Backend that returns a success-like anchor result without a polar point."""

    name = "incomplete-anchor-result-backend"

    def __init__(self) -> None:
        self.calls = 0
        self.requested_anchor_counts: list[int] = []

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: list[HFAnchorRequest],
    ):
        self.calls += 1
        self.requested_anchor_counts.append(len(anchor_requests))
        incomplete_results = [
            SimpleNamespace(
                anchor_request=anchor_request,
                run_metadata=SolverRunMetadata(
                    run_id=f"{analysis_id}-incomplete-{index}",
                    analysis_id=analysis_id,
                    solver_name=request.hf_solver.adapter_name,
                    solver_version=request.hf_solver.version,
                    fidelity=Fidelity.HIGH,
                    status=SolverRunStatus.SUCCEEDED,
                    condition=anchor_request.condition,
                    iteration_index=anchor_request.iteration_index,
                    error_message=None,
                    settings_snapshot=request.hf_solver.settings,
                ),
                polar_point=None,
            )
            for index, anchor_request in enumerate(anchor_requests)
        ]
        return SimpleNamespace(
            solver_runs=[],
            anchor_results=incomplete_results,
        )


class HighFidelityPipelineTests(unittest.TestCase):
    """Focused tests for initial HF anchor selection and execution."""

    def test_initial_anchor_selector_includes_expected_policy_points(self) -> None:
        """The initial selector should include bounds, zero/design, and nonlinear seeds."""
        request = make_request()
        lf_result = LowFidelitySweepService(MockLowFidelitySolver()).run("analysis-test", request)

        selection = InitialHighFidelityAnchorSelector().select(
            analysis_id="analysis-test",
            request=request,
            lf_sweep_result=lf_result,
        )

        selected_aoa_deg = [anchor.condition.aoa_deg for anchor in selection.selected_anchor_requests]
        selection_reasons = [anchor.selection_reason for anchor in selection.selected_anchor_requests]

        self.assertIn(-6.0, selected_aoa_deg)
        self.assertIn(18.0, selected_aoa_deg)
        self.assertIn(0.0, selected_aoa_deg)
        self.assertIn(6.0, selected_aoa_deg)
        self.assertEqual(len(selected_aoa_deg), len(set(selected_aoa_deg)))
        self.assertLessEqual(len(selected_aoa_deg), request.anchor_policy.initial_anchor_count)
        self.assertTrue(all(anchor.iteration_index == 0 for anchor in selection.selected_anchor_requests))
        self.assertTrue(all(anchor.selection_score > 0.0 for anchor in selection.selected_anchor_requests))
        self.assertTrue(all(anchor.selection_rationale for anchor in selection.selected_anchor_requests))
        self.assertTrue(
            all(
                anchor.source_policy_name == request.anchor_policy.selection_strategy
                for anchor in selection.selected_anchor_requests
            )
        )
        self.assertTrue(any("top_curvature" in reason for reason in selection_reasons))
        self.assertTrue(
            any(
                "stall_onset" in reason
                or "stall_neighborhood" in reason
                or "near_stall_candidate" in reason
                for reason in selection_reasons
            )
        )
        repeated_selection = InitialAnchorPolicy().select(
            analysis_id="analysis-test",
            request=request,
            lf_sweep_result=lf_result,
        )
        self.assertEqual(
            [anchor.condition.aoa_deg for anchor in repeated_selection.selected_anchor_requests],
            selected_aoa_deg,
        )
        self.assertEqual(
            [anchor.selection_reason for anchor in repeated_selection.selected_anchor_requests],
            selection_reasons,
        )

    def test_batch_infill_selector_avoids_clustered_points(self) -> None:
        """The infill selector should choose a diverse batch instead of clustered top scores."""
        request = make_request()
        selector = BatchInfillSelector(
            BatchInfillSelectionConfig(
                min_spacing_deg=2.0,
                spacing_bonus_weight=0.5,
                objective_diversity_weight=0.0,
            )
        )
        ranked_candidates = [
            AdaptiveAnchorCandidate(
                aoa_deg=4.0,
                total_score=1.0,
                uncertainty_score=1.0,
                reasons=["uncertainty"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=4.8,
                total_score=0.98,
                uncertainty_score=0.98,
                reasons=["uncertainty"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=5.3,
                total_score=0.96,
                uncertainty_score=0.96,
                reasons=["uncertainty"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=10.0,
                total_score=0.82,
                estimated_discrepancy_score=0.82,
                reasons=["estimated_discrepancy"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=-3.0,
                total_score=0.8,
                regime_transition_score=0.8,
                reasons=["regime_transition"],
            ),
        ]

        result = selector.select(
            analysis_id="analysis-test",
            request=request,
            ranked_candidates=ranked_candidates,
            batch_size=3,
            iteration_index=1,
        )

        selected_aoa_deg = [anchor.condition.aoa_deg for anchor in result.selected_anchor_requests]
        self.assertEqual(len(selected_aoa_deg), 3)
        self.assertEqual(len(selected_aoa_deg), len(set(selected_aoa_deg)))
        self.assertIn(4.0, selected_aoa_deg)
        self.assertIn(10.0, selected_aoa_deg)
        self.assertIn(-3.0, selected_aoa_deg)
        self.assertNotIn(4.8, selected_aoa_deg)
        self.assertTrue(all(anchor.iteration_index == 1 for anchor in result.selected_anchor_requests))
        self.assertTrue(all(anchor.selection_score > 0.0 for anchor in result.selected_anchor_requests))
        self.assertTrue(all(anchor.selection_rationale for anchor in result.selected_anchor_requests))
        self.assertTrue(
            all(anchor.source_policy_name == "batch_infill_selector" for anchor in result.selected_anchor_requests)
        )
        self.assertTrue(
            all(anchor.source_infill_strategy == BatchInfillStrategy.HYBRID_3POINT_V1.value for anchor in result.selected_anchor_requests)
        )

    def test_batch_infill_selector_preserves_objective_diversity_when_scores_are_close(self) -> None:
        """The infill selector should keep support for multi-objective adaptive batches."""
        request = make_request()
        selector = BatchInfillSelector(
            BatchInfillSelectionConfig(
                min_spacing_deg=1.5,
                spacing_bonus_weight=0.1,
                objective_diversity_weight=0.6,
            )
        )
        ranked_candidates = [
            AdaptiveAnchorCandidate(
                aoa_deg=3.0,
                total_score=0.95,
                uncertainty_score=0.95,
                reasons=["uncertainty"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=7.0,
                total_score=0.93,
                uncertainty_score=0.93,
                reasons=["uncertainty"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=11.0,
                total_score=0.92,
                estimated_discrepancy_score=0.92,
                reasons=["estimated_discrepancy"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=14.0,
                total_score=0.9,
                constraint_score=0.9,
                reasons=["active_constraint"],
            ),
        ]

        result = selector.select(
            analysis_id="analysis-test",
            request=request,
            ranked_candidates=ranked_candidates,
            batch_size=3,
            iteration_index=2,
        )

        selected_reasons = [anchor.selection_reason for anchor in result.selected_anchor_requests]
        selected_aoa_deg = [anchor.condition.aoa_deg for anchor in result.selected_anchor_requests]
        self.assertEqual(len(selected_aoa_deg), 3)
        self.assertIn(3.0, selected_aoa_deg)
        self.assertIn(11.0, selected_aoa_deg)
        self.assertIn(14.0, selected_aoa_deg)
        self.assertTrue(any("uncertainty" in reason for reason in selected_reasons))
        self.assertTrue(any("estimated_discrepancy" in reason for reason in selected_reasons))
        self.assertTrue(any("active_constraint" in reason for reason in selected_reasons))
        for anchor in result.selected_anchor_requests:
            self.assertGreater(anchor.selection_score, 0.0)
            self.assertTrue(anchor.selection_rationale)
            self.assertEqual(anchor.source_policy_name, "batch_infill_selector")
            self.assertEqual(anchor.source_infill_strategy, BatchInfillStrategy.HYBRID_3POINT_V1.value)

    def test_batch_infill_selector_hybrid_strategy_uses_augmentation_and_preserves_metadata(self) -> None:
        """The default hybrid strategy should avoid clustered role picks and preserve traceability."""
        request = make_request()
        selector = BatchInfillSelector(
            BatchInfillSelectionConfig(
                strategy=BatchInfillStrategy.HYBRID_3POINT_V1,
                min_spacing_deg=2.0,
                allow_spacing_relaxation=False,
                hybrid_role_shortlist_size=3,
            )
        )
        ranked_candidates = [
            SimpleNamespace(
                candidate=SimpleNamespace(
                    condition=request.operating_point.model_copy(update={"aoa_deg": 4.0}),
                ),
                total_score=1.0,
                uncertainty_score=1.0,
                estimated_discrepancy_score=0.2,
                regime_transition_score=0.1,
                constraint_proximity_score=0.0,
                expected_improvement_score=None,
                predicted_objective_value=None,
                rationale=["highest uncertainty"],
            ),
            SimpleNamespace(
                candidate=SimpleNamespace(
                    condition=request.operating_point.model_copy(update={"aoa_deg": 4.5}),
                ),
                total_score=0.97,
                uncertainty_score=0.4,
                estimated_discrepancy_score=0.25,
                regime_transition_score=0.05,
                constraint_proximity_score=0.0,
                expected_improvement_score=1.1,
                predicted_objective_value=-0.15,
                rationale=["expected improvement candidate"],
            ),
            SimpleNamespace(
                candidate=SimpleNamespace(
                    condition=request.operating_point.model_copy(update={"aoa_deg": 10.0}),
                ),
                total_score=0.9,
                uncertainty_score=0.35,
                estimated_discrepancy_score=0.7,
                regime_transition_score=0.0,
                constraint_proximity_score=0.1,
                expected_improvement_score=1.0,
                predicted_objective_value=-0.2,
                rationale=["expected improvement candidate"],
            ),
            SimpleNamespace(
                candidate=SimpleNamespace(
                    condition=request.operating_point.model_copy(update={"aoa_deg": -3.0}),
                ),
                total_score=0.88,
                uncertainty_score=0.2,
                estimated_discrepancy_score=0.45,
                regime_transition_score=1.0,
                constraint_proximity_score=0.0,
                expected_improvement_score=None,
                predicted_objective_value=None,
                rationale=["near a nonlinear regime transition"],
            ),
        ]

        result = selector.select(
            analysis_id="analysis-test",
            request=request,
            ranked_candidates=ranked_candidates,
            batch_size=3,
            iteration_index=2,
        )

        selected_aoa_deg = [anchor.condition.aoa_deg for anchor in result.selected_anchor_requests]
        self.assertEqual(selected_aoa_deg, [4.0, 10.0, -3.0])
        self.assertNotIn(4.5, selected_aoa_deg)
        self.assertEqual(len(selected_aoa_deg), len(set(selected_aoa_deg)))
        self.assertTrue(any("hybrid_3point_v1" in note for note in result.selection_notes))
        for anchor in result.selected_anchor_requests:
            self.assertEqual(anchor.iteration_index, 2)
            self.assertEqual(anchor.source_policy_name, "batch_infill_selector")
            self.assertEqual(anchor.source_infill_strategy, BatchInfillStrategy.HYBRID_3POINT_V1.value)
            self.assertGreater(anchor.selection_score, 0.0)
            self.assertTrue(anchor.selection_rationale)
        self.assertTrue(
            any("maximum uncertainty infill point" in rationale for anchor in result.selected_anchor_requests for rationale in anchor.selection_rationale)
        )
        self.assertTrue(
            any("predicted-minimum infill point" in rationale or "expected-improvement infill point" in rationale for anchor in result.selected_anchor_requests for rationale in anchor.selection_rationale)
        )
        self.assertTrue(
            any("DFI-risk regime-critical infill point" in rationale for anchor in result.selected_anchor_requests for rationale in anchor.selection_rationale)
        )

    def test_batch_infill_selector_legacy_strategy_remains_available_for_benchmarking(self) -> None:
        """The older greedy strategy should remain callable for benchmarking comparisons."""
        request = make_request()
        selector = BatchInfillSelector(
            BatchInfillSelectionConfig(
                strategy=BatchInfillStrategy.GREEDY_LEGACY_V1,
                min_spacing_deg=2.0,
                spacing_bonus_weight=0.5,
                objective_diversity_weight=0.0,
            )
        )
        ranked_candidates = [
            AdaptiveAnchorCandidate(
                aoa_deg=4.0,
                total_score=1.0,
                uncertainty_score=1.0,
                reasons=["uncertainty"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=4.8,
                total_score=0.98,
                uncertainty_score=0.98,
                reasons=["uncertainty"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=10.0,
                total_score=0.82,
                estimated_discrepancy_score=0.82,
                reasons=["estimated_discrepancy"],
            ),
            AdaptiveAnchorCandidate(
                aoa_deg=-3.0,
                total_score=0.8,
                regime_transition_score=0.8,
                reasons=["regime_transition"],
            ),
        ]

        result = selector.select(
            analysis_id="analysis-test",
            request=request,
            ranked_candidates=ranked_candidates,
            batch_size=3,
            iteration_index=3,
        )

        selected_aoa_deg = [anchor.condition.aoa_deg for anchor in result.selected_anchor_requests]
        self.assertEqual(selected_aoa_deg, [4.0, 10.0, -3.0])
        self.assertTrue(any("greedy legacy adaptive infill" in note.lower() for note in result.selection_notes))
        self.assertTrue(
            all(anchor.source_infill_strategy == BatchInfillStrategy.GREEDY_LEGACY_V1.value for anchor in result.selected_anchor_requests)
        )

    def test_high_fidelity_runner_executes_selected_anchors_and_persists_state(self) -> None:
        """The HF runner should execute the selected anchors and persist results."""
        request = make_request()
        lf_result = LowFidelitySweepService(MockLowFidelitySolver()).run("analysis-test", request)
        selection = InitialHighFidelityAnchorSelector().select("analysis-test", request, lf_result)
        repository = InMemoryAnalysisRepository()
        initial_state = make_state(request)
        repository.create(initial_state)

        runner = HighFidelityRunner(
            repository=repository,
            backend=LocalHighFidelityExecutionBackend(MockHighFidelitySolver()),
        )
        updated_state, report = runner.run_initial_anchors(initial_state, selection)
        persisted_state = repository.get("analysis-test")

        self.assertTrue(report.succeeded)
        self.assertEqual(report.attempt_count, 1)
        self.assertEqual(report.completed_anchor_count, len(selection.selected_anchor_requests))
        self.assertIsNotNone(persisted_state)
        self.assertEqual(updated_state.current_stage, "high_fidelity_initial_anchors_complete")
        self.assertEqual(len(updated_state.high_fidelity_anchor_requests), len(selection.selected_anchor_requests))
        self.assertEqual(len(updated_state.high_fidelity_anchor_results), len(selection.selected_anchor_requests))
        self.assertEqual(len(updated_state.solver_runs), len(selection.selected_anchor_requests))
        self.assertTrue(
            all(
                anchor_result.run_metadata.status == SolverRunStatus.SUCCEEDED
                for anchor_result in updated_state.high_fidelity_anchor_results
            )
        )
        self.assertTrue(
            all(
                anchor_result.anchor_request.selection_rationale
                and anchor_result.anchor_request.source_policy_name == request.anchor_policy.selection_strategy
                for anchor_result in updated_state.high_fidelity_anchor_results
            )
        )
        self.assertEqual(
            len(persisted_state.high_fidelity_anchor_results),
            len(selection.selected_anchor_requests),
        )

    def test_high_fidelity_runner_retries_and_reports_failure(self) -> None:
        """The HF runner should retry transient failures and report exhausted failures."""
        request = make_request()
        lf_result = LowFidelitySweepService(MockLowFidelitySolver()).run("analysis-test", request)
        selection = InitialHighFidelityAnchorSelector().select("analysis-test", request, lf_result)

        retry_repository = InMemoryAnalysisRepository()
        retry_state = make_state(request)
        retry_repository.create(retry_state)
        retry_backend = FailOnceThenSucceedBackend(failures_before_success=2)

        retry_runner = HighFidelityRunner(
            repository=retry_repository,
            backend=retry_backend,
            config=HighFidelityExecutionConfig(max_retries=2),
        )
        retried_state, retry_report = retry_runner.run_initial_anchors(retry_state, selection)

        self.assertTrue(retry_report.succeeded)
        self.assertEqual(retry_report.attempt_count, 3)
        self.assertEqual(retry_backend.calls, 3)
        self.assertIn("transient hf backend error", retry_report.error_messages)
        self.assertEqual(retried_state.current_stage, "high_fidelity_initial_anchors_complete")

        failure_repository = InMemoryAnalysisRepository()
        failure_state = make_state(request)
        failure_repository.create(failure_state)
        failure_runner = HighFidelityRunner(
            repository=failure_repository,
            backend=AlwaysFailBackend(),
            config=HighFidelityExecutionConfig(max_retries=1),
        )
        failed_state, failure_report = failure_runner.run_initial_anchors(failure_state, selection)

        self.assertFalse(failure_report.succeeded)
        self.assertEqual(failure_report.attempt_count, 2)
        self.assertEqual(failure_report.failed_anchor_count, len(selection.selected_anchor_requests))
        self.assertEqual(failed_state.status, ExperimentStatus.FAILED)
        self.assertEqual(failed_state.current_stage, "high_fidelity_initial_anchors_failed")
        self.assertTrue(
            all(
                anchor_result.run_metadata.status == SolverRunStatus.FAILED
                for anchor_result in failed_state.high_fidelity_anchor_results
            )
        )
        self.assertTrue(any("persistent hf backend error" in note for note in failed_state.notes))

    def test_high_fidelity_runner_preserves_distinct_exception_messages_until_success(self) -> None:
        """Exception-driven retries should preserve distinct messages across attempts."""
        request = make_request()
        repository = InMemoryAnalysisRepository()
        state = make_state(request)
        repository.create(state)
        selection = InitialHighFidelityAnchorSelector().select(
            "analysis-test",
            request,
            LowFidelitySweepService(MockLowFidelitySolver()).run("analysis-test", request),
        )
        backend = DistinctMessageRetryBackend(
            ["transient hf backend error #1", "transient hf backend error #2"],
            succeed_after_messages=True,
        )
        runner = HighFidelityRunner(
            repository=repository,
            backend=backend,
            config=HighFidelityExecutionConfig(max_retries=2),
        )

        updated_state, report = runner.run_initial_anchors(state, selection)

        self.assertTrue(report.succeeded)
        self.assertEqual(report.attempt_count, 3)
        self.assertEqual(report.error_messages, ["transient hf backend error #1", "transient hf backend error #2"])
        self.assertEqual(len(updated_state.high_fidelity_anchor_results), len(selection.selected_anchor_requests))
        self.assertTrue(
            all(result.run_metadata.status == SolverRunStatus.SUCCEEDED for result in updated_state.high_fidelity_anchor_results)
        )

    def test_high_fidelity_runner_fails_after_exception_retries_are_exhausted(self) -> None:
        """Exception-driven failures should not report terminal failure before retries are exhausted."""
        request = make_request()
        repository = InMemoryAnalysisRepository()
        state = make_state(request)
        repository.create(state)
        selection = InitialHighFidelityAnchorSelector().select(
            "analysis-test",
            request,
            LowFidelitySweepService(MockLowFidelitySolver()).run("analysis-test", request),
        )
        backend = DistinctMessageRetryBackend(
            ["persistent hf backend error #1", "persistent hf backend error #2"],
            succeed_after_messages=False,
        )
        runner = HighFidelityRunner(
            repository=repository,
            backend=backend,
            config=HighFidelityExecutionConfig(max_retries=1),
        )

        failed_state, report = runner.run_initial_anchors(state, selection)

        self.assertFalse(report.succeeded)
        self.assertEqual(report.attempt_count, 2)
        self.assertEqual(report.failed_anchor_count, len(selection.selected_anchor_requests))
        self.assertEqual(report.error_messages, ["persistent hf backend error #1", "persistent hf backend error #2"])
        self.assertEqual(failed_state.status, ExperimentStatus.FAILED)
        self.assertTrue(any("persistent hf backend error #2" in note for note in failed_state.notes))

    def test_high_fidelity_runner_retries_only_pending_anchors_after_partial_failure(self) -> None:
        """A partial batch should retry only the failed anchors until all succeed."""
        request = make_request()
        repository = InMemoryAnalysisRepository()
        state = make_state(request)
        repository.create(state)
        anchor_requests = make_anchor_requests(request)
        backend = PartialFailureThenSucceedBackend()
        runner = HighFidelityRunner(
            repository=repository,
            backend=backend,
            config=HighFidelityExecutionConfig(max_retries=1),
        )

        updated_state, report = runner.run_anchor_batch(
            state=state,
            anchor_requests=anchor_requests,
            selection_notes=["partial retry test"],
        )

        self.assertTrue(report.succeeded)
        self.assertEqual(report.attempt_count, 2)
        self.assertEqual(backend.requested_anchor_counts, [2, 1])
        self.assertEqual(report.requested_anchor_count, 2)
        self.assertEqual(report.completed_anchor_count, 2)
        self.assertEqual(report.failed_anchor_count, 0)
        self.assertEqual(len(updated_state.high_fidelity_anchor_requests), 2)
        self.assertEqual(len(updated_state.high_fidelity_anchor_results), 2)
        self.assertTrue(
            all(result.run_metadata.status == SolverRunStatus.SUCCEEDED for result in updated_state.high_fidelity_anchor_results)
        )
        self.assertEqual(len(updated_state.solver_runs), 3)
        self.assertTrue(any(message == "anchor convergence failure" for message in report.error_messages))

    def test_high_fidelity_runner_retries_failed_anchor_result_objects(self) -> None:
        """Failed anchor results returned by a backend should remain pending for retry."""
        request = make_request()
        repository = InMemoryAnalysisRepository()
        state = make_state(request)
        repository.create(state)
        anchor_requests = make_anchor_requests(request)
        backend = FailedAnchorResultThenSucceedBackend()
        runner = HighFidelityRunner(
            repository=repository,
            backend=backend,
            config=HighFidelityExecutionConfig(max_retries=1),
        )

        updated_state, report = runner.run_anchor_batch(
            state=state,
            anchor_requests=anchor_requests,
        )

        self.assertTrue(report.succeeded)
        self.assertEqual(backend.requested_anchor_counts, [2, 2])
        self.assertEqual(report.completed_anchor_count, 2)
        self.assertEqual(report.failed_anchor_count, 0)
        self.assertIn("backend returned failed anchor result", report.error_messages)
        self.assertTrue(
            all(result.run_metadata.status == SolverRunStatus.SUCCEEDED for result in updated_state.high_fidelity_anchor_results)
        )

    def test_high_fidelity_runner_retries_only_failed_items_from_mixed_anchor_results(self) -> None:
        """Mixed succeeded and failed anchor results should retry only the unfinished anchors."""
        request = make_request()
        repository = InMemoryAnalysisRepository()
        state = make_state(request)
        repository.create(state)
        anchor_requests = make_anchor_requests(request)
        backend = MixedAnchorResultBackend()
        runner = HighFidelityRunner(
            repository=repository,
            backend=backend,
            config=HighFidelityExecutionConfig(max_retries=1),
        )

        updated_state, report = runner.run_anchor_batch(
            state=state,
            anchor_requests=anchor_requests,
        )

        self.assertTrue(report.succeeded)
        self.assertEqual(backend.requested_anchor_counts, [2, 1])
        self.assertEqual(report.completed_anchor_count, 2)
        self.assertEqual(report.failed_anchor_count, 0)
        self.assertIn("mixed anchor failure", report.error_messages)
        self.assertEqual(len(updated_state.high_fidelity_anchor_results), 2)
        self.assertTrue(
            all(result.run_metadata.status == SolverRunStatus.SUCCEEDED for result in updated_state.high_fidelity_anchor_results)
        )

    def test_high_fidelity_runner_does_not_treat_incomplete_anchor_results_as_completed(self) -> None:
        """Success-like anchor results without polar points should remain pending and eventually fail."""
        request = make_request()
        repository = InMemoryAnalysisRepository()
        state = make_state(request)
        repository.create(state)
        anchor_requests = make_anchor_requests(request)
        backend = IncompleteAnchorResultBackend()
        runner = HighFidelityRunner(
            repository=repository,
            backend=backend,
            config=HighFidelityExecutionConfig(max_retries=1),
        )

        failed_state, report = runner.run_anchor_batch(
            state=state,
            anchor_requests=anchor_requests,
        )

        self.assertFalse(report.succeeded)
        self.assertEqual(backend.requested_anchor_counts, [2, 2])
        self.assertEqual(report.completed_anchor_count, 0)
        self.assertEqual(report.failed_anchor_count, 2)
        self.assertIn("missing a polar point", " ".join(report.error_messages))
        self.assertTrue(
            all(result.run_metadata.status == SolverRunStatus.FAILED for result in failed_state.high_fidelity_anchor_results)
        )

    def test_high_fidelity_runner_reports_partial_failure_after_retry_exhaustion(self) -> None:
        """A partially successful batch should preserve successes and count only remaining failures."""
        request = make_request()
        repository = InMemoryAnalysisRepository()
        state = make_state(request)
        repository.create(state)
        anchor_requests = make_anchor_requests(request)
        backend = PartialFailureAlwaysBackend()
        runner = HighFidelityRunner(
            repository=repository,
            backend=backend,
            config=HighFidelityExecutionConfig(max_retries=1),
        )

        failed_state, report = runner.run_anchor_batch(
            state=state,
            anchor_requests=anchor_requests,
            selection_notes=["partial exhaustion test"],
        )

        self.assertFalse(report.succeeded)
        self.assertEqual(report.attempt_count, 2)
        self.assertEqual(backend.requested_anchor_counts, [2, 1])
        self.assertEqual(report.requested_anchor_count, 2)
        self.assertEqual(report.completed_anchor_count, 1)
        self.assertEqual(report.failed_anchor_count, 1)
        self.assertEqual(failed_state.status, ExperimentStatus.FAILED)
        self.assertEqual(failed_state.current_stage, "high_fidelity_batch_failed")
        self.assertEqual(len(failed_state.high_fidelity_anchor_results), 2)
        succeeded_results = [
            result for result in failed_state.high_fidelity_anchor_results
            if result.run_metadata.status == SolverRunStatus.SUCCEEDED
        ]
        failed_results = [
            result for result in failed_state.high_fidelity_anchor_results
            if result.run_metadata.status == SolverRunStatus.FAILED
        ]
        self.assertEqual(len(succeeded_results), 1)
        self.assertEqual(len(failed_results), 1)
        self.assertTrue(all(result.anchor_request.selection_rationale for result in failed_state.high_fidelity_anchor_results))
        self.assertTrue(
            all(result.anchor_request.source_policy_name == "test_policy" for result in failed_state.high_fidelity_anchor_results)
        )
        self.assertEqual(len(failed_state.solver_runs), 3)
        self.assertTrue(any("anchor still diverged" in message for message in report.error_messages))
