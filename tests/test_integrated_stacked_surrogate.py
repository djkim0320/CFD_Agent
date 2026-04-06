"""Focused tests for the integrated stacked variable-fidelity surrogate."""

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
    AdditiveBridgeDiscrepancyModel,
    CorrectionModelService,
    HighFidelityTrainingPoint,
    IntegratedStackedVariableFidelitySurrogate,
    VFKrigingREIModel,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.solvers.synthetic import hf_coefficients


def make_request() -> AnalysisRequest:
    """Create a representative request for stacked-surrogate tests."""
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


def rmse(values: list[float], truth: list[float]) -> float:
    """Compute root-mean-square error for aligned numeric sequences."""
    squared_error = [(value - expected) ** 2 for value, expected in zip(values, truth, strict=True)]
    return sqrt(sum(squared_error) / len(squared_error))


class IntegratedStackedSurrogateTests(unittest.TestCase):
    """Verify the reusable stacked surrogate layers and compatibility seams."""

    def test_vf_kriging_backbone_supports_non_collocated_samples(self) -> None:
        """The global backbone should fit from separate LF/HF sample sets and improve on raw LF."""
        analysis_id = "analysis-vf-backbone"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        service = CorrectionModelService()
        prediction_points = service.build_prediction_points(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
        )
        high_fidelity_samples = [
            HighFidelityTrainingPoint(
                geometry=request.geometry,
                condition=request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
                high_fidelity_coefficients=hf_coefficients(
                    request.geometry,
                    request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
                ),
            )
            for aoa_deg in (-5.5, -1.5, 2.5, 6.5, 10.5, 12.5, 16.5)
        ]

        model = VFKrigingREIModel().fit_variable_fidelity(
            low_fidelity_samples=prediction_points,
            high_fidelity_samples=high_fidelity_samples,
        )
        prediction_batch = model.predict_batch(prediction_points)

        self.assertEqual(prediction_batch.model_name, model.model_name)
        self.assertEqual(prediction_batch.training_sample_count, len(high_fidelity_samples))
        self.assertTrue(all(point.discrepancy_mean is not None for point in prediction_batch.points))
        self.assertTrue(all(point.discrepancy_uncertainty is not None for point in prediction_batch.points))

        truth_coefficients = [
            hf_coefficients(request.geometry, point.condition)
            for point in low_fidelity_result.raw_polar_curve.points
        ]
        baseline_rmse = sum(
            [
                rmse(
                    [point.coefficients.cl for point in low_fidelity_result.raw_polar_curve.points],
                    [coeff.cl for coeff in truth_coefficients],
                ),
                rmse(
                    [point.coefficients.cd for point in low_fidelity_result.raw_polar_curve.points],
                    [coeff.cd for coeff in truth_coefficients],
                ),
                rmse(
                    [point.coefficients.cm for point in low_fidelity_result.raw_polar_curve.points],
                    [coeff.cm for coeff in truth_coefficients],
                ),
            ]
        ) / 3.0
        fused_rmse = sum(
            [
                rmse(
                    [point.mean_coefficients.cl for point in prediction_batch.points],
                    [coeff.cl for coeff in truth_coefficients],
                ),
                rmse(
                    [point.mean_coefficients.cd for point in prediction_batch.points],
                    [coeff.cd for coeff in truth_coefficients],
                ),
                rmse(
                    [point.mean_coefficients.cm for point in prediction_batch.points],
                    [coeff.cm for coeff in truth_coefficients],
                ),
            ]
        ) / 3.0

        self.assertLess(fused_rmse, baseline_rmse)

    def test_additive_bridge_requires_collocated_samples(self) -> None:
        """The local bridge should reject attempts to fit without collocated anchors."""
        with self.assertRaisesRegex(ValueError, "collocated LF/HF samples are required"):
            AdditiveBridgeDiscrepancyModel().fit([])

    def test_integrated_stack_preserves_correction_service_compatibility(self) -> None:
        """The stacked surrogate should work through the existing correction service seam."""
        analysis_id = "analysis-vf-integrated"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        anchor_requests = [
            HFAnchorRequest(
                analysis_id=analysis_id,
                condition=request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
                selection_reason="integrated_stack_benchmark",
                iteration_index=0,
            )
            for aoa_deg in (-5.5, -2.0, 0.0, 4.5, 8.0, 11.5, 13.0, 15.5, 18.0)
        ]
        high_fidelity_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
        )
        service = CorrectionModelService()

        model, corrected_polar = service.fit_and_predict(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=high_fidelity_result.anchor_results,
            model=IntegratedStackedVariableFidelitySurrogate(),
        )
        prediction_points = service.build_prediction_points(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
        )
        prediction_batch = model.predict_batch(prediction_points)
        metadata = model.serialize_metadata()

        self.assertEqual(corrected_polar.model_name, model.model_name)
        self.assertEqual(corrected_polar.training_anchor_count, len(anchor_requests))
        self.assertEqual(metadata["training_sample_count"], len(anchor_requests))
        self.assertEqual(metadata["bridge_training_sample_count"], 5)
        self.assertEqual(metadata["backbone"]["training_sample_count"], len(anchor_requests))
        self.assertEqual(len(prediction_batch.points), len(prediction_points))
        self.assertTrue(all(point.discrepancy_mean is not None for point in prediction_batch.points))
        self.assertTrue(all(point.discrepancy_uncertainty is not None for point in prediction_batch.points))
        self.assertTrue(all(point.uncertainty.cl_std >= 0.0 for point in prediction_batch.points))

        truth_coefficients = [
            hf_coefficients(request.geometry, point.condition)
            for point in low_fidelity_result.raw_polar_curve.points
        ]
        baseline_rmse = sum(
            [
                rmse(
                    [point.coefficients.cl for point in low_fidelity_result.raw_polar_curve.points],
                    [coeff.cl for coeff in truth_coefficients],
                ),
                rmse(
                    [point.coefficients.cd for point in low_fidelity_result.raw_polar_curve.points],
                    [coeff.cd for coeff in truth_coefficients],
                ),
                rmse(
                    [point.coefficients.cm for point in low_fidelity_result.raw_polar_curve.points],
                    [coeff.cm for coeff in truth_coefficients],
                ),
            ]
        ) / 3.0
        corrected_rmse = sum(
            [
                rmse(
                    [point.corrected_coefficients.cl for point in corrected_polar.points],
                    [coeff.cl for coeff in truth_coefficients],
                ),
                rmse(
                    [point.corrected_coefficients.cd for point in corrected_polar.points],
                    [coeff.cd for coeff in truth_coefficients],
                ),
                rmse(
                    [point.corrected_coefficients.cm for point in corrected_polar.points],
                    [coeff.cm for coeff in truth_coefficients],
                ),
            ]
        ) / 3.0

        self.assertLess(corrected_rmse, baseline_rmse)
