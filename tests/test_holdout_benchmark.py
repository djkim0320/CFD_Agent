"""Tests for holdout benchmarking utilities."""

from __future__ import annotations

import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    Fidelity,
    FlightCondition,
    SolverSpec,
    VerificationPolicy,
)
from cfd_agent.orchestration import build_default_orchestrator
from cfd_agent.settings import AppSettings
from cfd_agent.solvers import build_high_fidelity_solver
from cfd_agent.storage import InMemoryAnalysisRepository
from cfd_agent.verification import HoldoutBenchmarkService


def make_request() -> AnalysisRequest:
    """Create a representative request for benchmark tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_deg=-6.0, stop_deg=14.0, step_deg=1.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(design_aoa_deg=4.0),
        verification_policy=VerificationPolicy(),
    )


class HoldoutBenchmarkTests(unittest.TestCase):
    """Verify the LF-vs-corrected benchmark workflow."""

    def test_benchmark_report_shows_corrected_improvement(self) -> None:
        """The corrected polar should improve on LF at synthetic holdout points."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_default_orchestrator(repository=repository, settings=AppSettings())
        state = orchestrator.execute_experiment(make_request())
        benchmark_service = HoldoutBenchmarkService(build_high_fidelity_solver(AppSettings(), "mock-hf"))

        holdouts = benchmark_service.select_default_holdouts(state, count=3)
        benchmark = benchmark_service.evaluate(state, holdout_aoa_deg=holdouts)

        self.assertEqual(benchmark.evaluated_holdout_count, len(holdouts))
        self.assertTrue(benchmark.corrected_beats_lf)
        self.assertLess(benchmark.corrected_rmse.cl, benchmark.baseline_rmse.cl)
        self.assertLess(benchmark.corrected_rmse.cd, benchmark.baseline_rmse.cd)
        self.assertLess(benchmark.corrected_rmse.cm, benchmark.baseline_rmse.cm)
        self.assertIn("Holdout Benchmark", benchmark.markdown)
