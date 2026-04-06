"""Focused tests for surrogate-centric optimization and selective HF truth updates."""

from __future__ import annotations

import unittest

from cfd_agent.domain import (
    ActiveCoefficientConstraint,
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    CoefficientName,
    CoefficientThresholds,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    OptimizationSense,
    SolverSpec,
    SurrogateObjectiveTerm,
    SurrogateOptimizationSpec,
    VerificationStatus,
    VerificationThresholds,
)
from cfd_agent.fusion import CorrectionModelService
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.orchestration import SurrogateOptimizationService, build_default_orchestrator
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.storage import InMemoryAnalysisRepository


def make_request(
    *,
    anchor_policy: AnchorPolicy | None = None,
    verification_policy: VerificationThresholds | None = None,
    optimization: SurrogateOptimizationSpec | None = None,
) -> AnalysisRequest:
    """Create a representative analysis request for surrogate optimization tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_deg=-6.0, stop_deg=18.0, step_deg=1.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=anchor_policy or AnchorPolicy(design_aoa_deg=6.0),
        verification_policy=verification_policy or VerificationThresholds(),
        optimization=optimization,
    )


def build_reference_case(request: AnalysisRequest, analysis_id: str):
    """Build one deterministic LF/HF/corrected reference case."""
    low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
    hf_solver = MockHighFidelitySolver()
    anchor_requests = [
        HFAnchorRequest(
            analysis_id=analysis_id,
            condition=request.operating_point.model_copy(update={"aoa_deg": aoa_value}),
            iteration_index=0,
            selection_reason="optimization_test",
        )
        for aoa_value in [-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0]
    ]
    hf_result = hf_solver.run_anchor_points(
        analysis_id=analysis_id,
        request=request,
        anchor_requests=anchor_requests,
    )
    _, corrected_polar = CorrectionModelService().fit_and_predict(
        request=request,
        low_fidelity_polar=low_fidelity_result.raw_polar_curve,
        high_fidelity_anchor_results=hf_result.anchor_results,
    )
    return low_fidelity_result, hf_result, corrected_polar


def expected_objective_value(request: AnalysisRequest, point) -> float:
    """Evaluate the configured synthetic objective for one corrected polar point."""
    total = 0.0
    for term in request.optimization.objective_terms:
        coefficient_value = float(getattr(point.corrected_coefficients, term.coefficient.value))
        if term.sense == OptimizationSense.MAXIMIZE:
            total += term.weight * coefficient_value
        elif term.sense == OptimizationSense.MINIMIZE:
            total -= term.weight * coefficient_value
        else:
            total -= term.weight * abs(coefficient_value - float(term.target_value))
    return total


def is_feasible(request: AnalysisRequest, point) -> bool:
    """Return whether a corrected polar point satisfies the active constraints."""
    for constraint in request.verification_policy.active_constraints:
        coefficient_value = float(getattr(point.corrected_coefficients, constraint.coefficient.value))
        if abs(coefficient_value - constraint.target_value) > constraint.tolerance:
            return False
    return True


class SurrogateOptimizationTests(unittest.TestCase):
    """Verify the surrogate-centric optimization loop stays deterministic and selective."""

    def test_surrogate_optimization_service_selects_best_feasible_candidate(self) -> None:
        """Optimization should evaluate corrected polars with objective and constraint logic."""
        request = make_request(
            optimization=SurrogateOptimizationSpec(
                objective_terms=[
                    SurrogateObjectiveTerm(
                        coefficient=CoefficientName.CL,
                        sense=OptimizationSense.MAXIMIZE,
                        weight=1.0,
                    ),
                    SurrogateObjectiveTerm(
                        coefficient=CoefficientName.CD,
                        sense=OptimizationSense.MINIMIZE,
                        weight=20.0,
                    ),
                ],
                top_candidate_count=3,
            ),
            verification_policy=VerificationThresholds(
                active_constraints=[
                    ActiveCoefficientConstraint(
                        coefficient=CoefficientName.CM,
                        target_value=-0.05,
                        tolerance=0.1,
                    )
                ]
            ),
        )
        _, _, corrected_polar = build_reference_case(request, "analysis-surrogate-service")

        result = SurrogateOptimizationService().optimize(
            request=request,
            corrected_polar=corrected_polar,
            iteration_index=0,
        )

        self.assertIsNotNone(result.incumbent)
        self.assertEqual(len(result.history), 1)
        self.assertGreaterEqual(result.history[0].evaluated_candidate_count, len(corrected_polar.points))
        self.assertGreaterEqual(len(result.history[0].top_candidates), 1)
        self.assertTrue(result.incumbent.feasible)
        self.assertTrue(result.incumbent.objective_breakdown)

        expected = max(
            [
                point
                for point in corrected_polar.points
                if is_feasible(request, point)
            ],
            key=lambda point: expected_objective_value(request, point),
        )
        self.assertAlmostEqual(result.incumbent.aoa_deg, expected.condition.aoa_deg, places=8)
        self.assertAlmostEqual(
            result.incumbent.objective_value,
            expected_objective_value(request, expected),
            places=12,
        )

    def test_graph_preserves_optimization_history_and_keeps_hf_selective(self) -> None:
        """Graph execution should optimize on the surrogate while refining HF selectively."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_default_orchestrator(repository=repository)
        request = make_request(
            anchor_policy=AnchorPolicy(
                design_aoa_deg=6.0,
                initial_anchor_count=5,
                max_hf_points=9,
            ),
            verification_policy=VerificationThresholds(
                max_iterations=3,
                max_uncertainty_violation_fraction=0.0,
                min_interval_coverage=0.0,
                max_prediction_std=CoefficientThresholds(
                    cl=1e-4,
                    cd=1e-4,
                    cm=1e-4,
                ),
            ),
            optimization=SurrogateOptimizationSpec(
                objective_terms=[
                    SurrogateObjectiveTerm(
                        coefficient=CoefficientName.CL,
                        sense=OptimizationSense.MAXIMIZE,
                        weight=1.0,
                    ),
                    SurrogateObjectiveTerm(
                        coefficient=CoefficientName.CD,
                        sense=OptimizationSense.MINIMIZE,
                        weight=12.0,
                    ),
                ],
                top_candidate_count=2,
            ),
        )

        snapshot = orchestrator.run_analysis(request)

        self.assertIsNotNone(snapshot.experiment_state)
        self.assertIsNotNone(snapshot.experiment_state.optimization_result)
        self.assertIsNotNone(snapshot.optimization_result)
        self.assertGreaterEqual(len(snapshot.high_fidelity_execution_reports), 2)
        self.assertGreaterEqual(len(snapshot.optimization_result.history), 2)
        self.assertIn("optimize_surrogate", [entry.node_name for entry in snapshot.trace])
        self.assertIsNotNone(snapshot.optimization_result.incumbent)
        self.assertNotEqual(
            snapshot.experiment_state.verification_report.status,
            VerificationStatus.NEEDS_MORE_HF,
        )
        successful_hf_anchor_count = len(
            [
                result
                for result in snapshot.experiment_state.high_fidelity_anchor_results
                if result.polar_point is not None
            ]
        )
        self.assertLess(successful_hf_anchor_count, len(snapshot.experiment_state.corrected_polar.points))
        self.assertEqual(
            [iteration.iteration_index for iteration in snapshot.optimization_result.history],
            sorted(iteration.iteration_index for iteration in snapshot.optimization_result.history),
        )
