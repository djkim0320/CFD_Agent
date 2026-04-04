"""Tests for initial HF anchor selection and execution."""

from __future__ import annotations

import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    ExperimentState,
    ExperimentStatus,
    AoASweepRequest,
    Fidelity,
    FlightCondition,
    SolverRunStatus,
    SolverSpec,
    VerificationPolicy,
)
from cfd_agent.high_fidelity import (
    HighFidelityExecutionBackend,
    HighFidelityExecutionConfig,
    HighFidelityRunner,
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
    """Test backend that fails once before delegating to the local backend."""

    name = "fail-once"

    def __init__(self) -> None:
        self.calls = 0
        self._delegate = LocalHighFidelityExecutionBackend(MockHighFidelitySolver())

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests,
    ) -> SolverAdapterResult:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("transient hf backend error")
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
        self.assertTrue(any("top_curvature" in reason for reason in selection_reasons))
        self.assertTrue(
            any("stall_onset" in reason or "stall_neighborhood" in reason for reason in selection_reasons)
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
        retry_backend = FailOnceThenSucceedBackend()

        retry_runner = HighFidelityRunner(
            repository=retry_repository,
            backend=retry_backend,
            config=HighFidelityExecutionConfig(max_retries=1),
        )
        retried_state, retry_report = retry_runner.run_initial_anchors(retry_state, selection)

        self.assertTrue(retry_report.succeeded)
        self.assertEqual(retry_report.attempt_count, 2)
        self.assertEqual(retry_backend.calls, 2)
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
