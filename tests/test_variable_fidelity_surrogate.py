"""Focused tests for the pluggable variable-fidelity surrogate module."""

from __future__ import annotations

from math import sqrt
import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    SolverSpec,
    VerificationPolicy,
)
from cfd_agent.fusion import (
    AdditiveDiscrepancyGaussianProcessSurrogate,
    CorrectionModelService,
    VariableFidelitySurrogate,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.solvers.synthetic import hf_coefficients


def make_request() -> AnalysisRequest:
    """Create a representative request for surrogate tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_aoa_deg=-6.0, stop_aoa_deg=18.0, step_aoa_deg=1.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(),
        verification_policy=VerificationPolicy(),
    )


def build_anchor_requests(request: AnalysisRequest, analysis_id: str) -> list[HFAnchorRequest]:
    """Create sparse HF anchors spanning linear, nonlinear, and stalled AoA regions."""
    return [
        HFAnchorRequest(
            analysis_id=analysis_id,
            condition=request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
            selection_reason="surrogate_benchmark",
            iteration_index=0,
        )
        for aoa_deg in (-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0)
    ]


def rmse(values: list[float], truth: list[float]) -> float:
    """Compute root-mean-square error for aligned numeric sequences."""
    squared_error = [(value - expected) ** 2 for value, expected in zip(values, truth, strict=True)]
    return sqrt(sum(squared_error) / len(squared_error))


class VariableFidelitySurrogateTests(unittest.TestCase):
    """Verify the new pluggable surrogate interface and first GP implementation."""

    def test_additive_gp_surrogate_exposes_variable_fidelity_interface(self) -> None:
        """The first surrogate implementation should satisfy the generic fused interface."""
        surrogate = AdditiveDiscrepancyGaussianProcessSurrogate()

        self.assertIsInstance(surrogate, VariableFidelitySurrogate)
        self.assertEqual(surrogate.model_name, "additive_gp_discrepancy_v1")

    def test_additive_gp_surrogate_returns_mean_and_uncertainty_per_prediction(self) -> None:
        """The surrogate should emit fused mean coefficients and per-point uncertainty."""
        analysis_id = "analysis-vf-surrogate"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        high_fidelity_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=build_anchor_requests(request, analysis_id),
        )
        service = CorrectionModelService()
        training_points = service.build_training_points(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=high_fidelity_result.anchor_results,
            anchor_pairing_tolerance_deg=0.25,
        )
        prediction_points = service.build_prediction_points(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
        )

        surrogate = AdditiveDiscrepancyGaussianProcessSurrogate().fit(training_points)
        prediction_batch = surrogate.predict_batch(prediction_points)

        self.assertEqual(prediction_batch.model_name, surrogate.model_name)
        self.assertEqual(prediction_batch.training_sample_count, len(training_points))
        self.assertEqual(len(prediction_batch.points), len(prediction_points))
        self.assertTrue(all(point.uncertainty.cl_std >= 0.0 for point in prediction_batch.points))
        self.assertTrue(all(point.uncertainty.cd_std >= 0.0 for point in prediction_batch.points))
        self.assertTrue(all(point.uncertainty.cm_std >= 0.0 for point in prediction_batch.points))

    def test_additive_gp_surrogate_improves_over_raw_lf_on_synthetic_truth(self) -> None:
        """The fused surrogate should outperform the raw LF baseline on deterministic synthetic data."""
        analysis_id = "analysis-vf-benchmark"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        high_fidelity_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=build_anchor_requests(request, analysis_id),
        )
        service = CorrectionModelService()
        training_points = service.build_training_points(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=high_fidelity_result.anchor_results,
            anchor_pairing_tolerance_deg=0.25,
        )
        prediction_points = service.build_prediction_points(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
        )
        surrogate = AdditiveDiscrepancyGaussianProcessSurrogate().fit(training_points)
        prediction_batch = surrogate.predict_batch(prediction_points)

        truth_coefficients = [
            hf_coefficients(request.geometry, point.condition)
            for point in low_fidelity_result.raw_polar_curve.points
        ]

        baseline_cl = [point.coefficients.cl for point in low_fidelity_result.raw_polar_curve.points]
        baseline_cd = [point.coefficients.cd for point in low_fidelity_result.raw_polar_curve.points]
        baseline_cm = [point.coefficients.cm for point in low_fidelity_result.raw_polar_curve.points]

        fused_cl = [point.mean_coefficients.cl for point in prediction_batch.points]
        fused_cd = [point.mean_coefficients.cd for point in prediction_batch.points]
        fused_cm = [point.mean_coefficients.cm for point in prediction_batch.points]

        truth_cl = [coeff.cl for coeff in truth_coefficients]
        truth_cd = [coeff.cd for coeff in truth_coefficients]
        truth_cm = [coeff.cm for coeff in truth_coefficients]

        baseline_rmse = {
            "cl": rmse(baseline_cl, truth_cl),
            "cd": rmse(baseline_cd, truth_cd),
            "cm": rmse(baseline_cm, truth_cm),
        }
        fused_rmse = {
            "cl": rmse(fused_cl, truth_cl),
            "cd": rmse(fused_cd, truth_cd),
            "cm": rmse(fused_cm, truth_cm),
        }

        self.assertLess(fused_rmse["cl"], baseline_rmse["cl"])
        self.assertLess(fused_rmse["cd"], baseline_rmse["cd"])
        self.assertLess(fused_rmse["cm"], baseline_rmse["cm"])
        self.assertLess(
            sum(fused_rmse.values()) / 3.0,
            (sum(baseline_rmse.values()) / 3.0) * 0.75,
        )
