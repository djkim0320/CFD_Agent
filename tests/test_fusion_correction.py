"""Tests for the initial additive multi-fidelity correction model."""

from __future__ import annotations

import json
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
    AdditiveDiscrepancyCorrectionModel,
    CCFTrackingConfig,
    CorrectionModelConfig,
    CorrectionModelService,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.solvers.synthetic import hf_coefficients


def make_request() -> AnalysisRequest:
    """Create a representative request for correction-model tests."""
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


def build_anchor_requests(
    request: AnalysisRequest,
    analysis_id: str,
    *,
    aoa_offset_deg: float = 0.0,
) -> list[HFAnchorRequest]:
    """Create a deterministic sparse HF anchor set spanning linear and stalled regimes."""
    anchor_aoa_deg = [-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0]
    return [
        HFAnchorRequest(
            analysis_id=analysis_id,
            condition=request.operating_point.model_copy(update={"aoa_deg": aoa_deg + aoa_offset_deg}),
            selection_reason="synthetic_benchmark",
            iteration_index=0,
        )
        for aoa_deg in anchor_aoa_deg
    ]


def rmse(values: list[float], truth: list[float]) -> float:
    """Compute root-mean-square error for aligned numeric sequences."""
    squared_error = [(value - expected) ** 2 for value, expected in zip(values, truth, strict=True)]
    return sqrt(sum(squared_error) / len(squared_error))


class FusionCorrectionTests(unittest.TestCase):
    """Verify the additive discrepancy model improves on the LF baseline."""

    def test_correction_model_outputs_full_corrected_polar_with_uncertainty(self) -> None:
        """The fusion service should fit on paired anchors and return a full corrected polar."""
        analysis_id = "analysis-fusion"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        anchor_requests = build_anchor_requests(request, analysis_id)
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
            model=AdditiveDiscrepancyCorrectionModel(),
        )
        metadata = model.serialize_metadata()

        self.assertEqual(corrected_polar.model_name, model.model_name)
        self.assertEqual(corrected_polar.training_anchor_count, len(anchor_requests))
        self.assertEqual(len(corrected_polar.points), len(low_fidelity_result.raw_polar_curve.points))
        self.assertEqual(metadata["training_anchor_count"], len(anchor_requests))
        self.assertIn("targets", metadata)
        self.assertIn("cl", metadata["targets"])
        self.assertIn("aoa_rad", metadata["targets"]["cl"]["feature_names"])
        self.assertIn("reynolds_log10", metadata["targets"]["cl"]["feature_names"])
        json.dumps(metadata)

        for point in corrected_polar.points:
            self.assertGreaterEqual(point.uncertainty.cl_std, 0.0)
            self.assertGreaterEqual(point.uncertainty.cd_std, 0.0)
            self.assertGreaterEqual(point.uncertainty.cm_std, 0.0)

    def test_correction_model_improves_rmse_against_full_sweep_hf_truth(self) -> None:
        """Corrected predictions should measurably improve over the raw LF baseline."""
        analysis_id = "analysis-fusion"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        anchor_requests = build_anchor_requests(request, analysis_id)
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
            model=AdditiveDiscrepancyCorrectionModel(),
        )
        self.assertEqual(model.training_anchor_count, len(anchor_requests))

        truth_coefficients = [
            hf_coefficients(request.geometry, point.condition)
            for point in low_fidelity_result.raw_polar_curve.points
        ]

        baseline_cl = [point.coefficients.cl for point in low_fidelity_result.raw_polar_curve.points]
        baseline_cd = [point.coefficients.cd for point in low_fidelity_result.raw_polar_curve.points]
        baseline_cm = [point.coefficients.cm for point in low_fidelity_result.raw_polar_curve.points]

        corrected_cl = [point.corrected_coefficients.cl for point in corrected_polar.points]
        corrected_cd = [point.corrected_coefficients.cd for point in corrected_polar.points]
        corrected_cm = [point.corrected_coefficients.cm for point in corrected_polar.points]

        truth_cl = [coeff.cl for coeff in truth_coefficients]
        truth_cd = [coeff.cd for coeff in truth_coefficients]
        truth_cm = [coeff.cm for coeff in truth_coefficients]

        baseline_rmse = {
            "cl": rmse(baseline_cl, truth_cl),
            "cd": rmse(baseline_cd, truth_cd),
            "cm": rmse(baseline_cm, truth_cm),
        }
        corrected_rmse = {
            "cl": rmse(corrected_cl, truth_cl),
            "cd": rmse(corrected_cd, truth_cd),
            "cm": rmse(corrected_cm, truth_cm),
        }

        self.assertLess(corrected_rmse["cl"], baseline_rmse["cl"])
        self.assertLess(corrected_rmse["cd"], baseline_rmse["cd"])
        self.assertLess(corrected_rmse["cm"], baseline_rmse["cm"])

        mean_baseline_rmse = sum(baseline_rmse.values()) / 3.0
        mean_corrected_rmse = sum(corrected_rmse.values()) / 3.0
        self.assertLess(mean_corrected_rmse, mean_baseline_rmse * 0.75)

    def test_correction_model_pairs_nearby_hf_anchors_within_tolerance(self) -> None:
        """Slightly offset HF anchors should still train against the nearest LF grid point."""
        analysis_id = "analysis-fusion-offset"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        anchor_requests = build_anchor_requests(request, analysis_id, aoa_offset_deg=0.12)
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
            model=AdditiveDiscrepancyCorrectionModel(),
        )

        self.assertEqual(model.training_anchor_count, len(anchor_requests))
        self.assertEqual(len(corrected_polar.points), len(low_fidelity_result.raw_polar_curve.points))
        self.assertTrue(all(point.uncertainty.cl_std >= 0.0 for point in corrected_polar.points))

    def test_service_config_is_propagated_to_default_correction_model(self) -> None:
        """Service-level config should be applied when no explicit model instance is passed."""
        analysis_id = "analysis-fusion-config"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        anchor_requests = build_anchor_requests(request, analysis_id)
        high_fidelity_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
        )
        service = CorrectionModelService(
            config=CorrectionModelConfig(
                scale_features=False,
                gp_alpha=1e-4,
                kernel_scale=2.5,
                anchor_pairing_tolerance_deg=0.4,
                ccf_tracking=CCFTrackingConfig(
                    hf_function_weight=0.6,
                    hf_gradient_weight=0.2,
                    lf_function_weight=0.1,
                    lf_gradient_weight=0.1,
                ),
            )
        )

        model = service.fit_model(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=high_fidelity_result.anchor_results,
        )
        metadata = model.serialize_metadata()

        self.assertFalse(metadata["config"]["scale_features"])
        self.assertEqual(metadata["config"]["gp_alpha"], 1e-4)
        self.assertEqual(metadata["config"]["kernel_scale"], 2.5)
        self.assertEqual(metadata["config"]["anchor_pairing_tolerance_deg"], 0.4)
        self.assertEqual(metadata["config"]["ccf_tracking"]["hf_function_weight"], 0.6)
        self.assertEqual(metadata["config"]["ccf_tracking"]["lf_gradient_weight"], 0.1)
        self.assertFalse(metadata["targets"]["cl"]["scale_features"])

    def test_duplicate_successful_hf_anchor_results_raise_explicit_error(self) -> None:
        """Duplicate successful HF anchors at the same AoA should not be silently overwritten."""
        analysis_id = "analysis-fusion-duplicate"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        anchor_requests = build_anchor_requests(request, analysis_id)
        high_fidelity_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
        )
        duplicated_anchor_result = high_fidelity_result.anchor_results[0].model_copy(
            deep=True,
            update={
                "anchor_request": high_fidelity_result.anchor_results[0].anchor_request.model_copy(
                    update={"anchor_id": "anchor-duplicate"}
                ),
                "run_metadata": high_fidelity_result.anchor_results[0].run_metadata.model_copy(
                    update={"run_id": "solver-duplicate"}
                ),
            },
        )
        service = CorrectionModelService()

        with self.assertRaisesRegex(
            ValueError,
            "duplicate successful HF anchor results were provided",
        ):
            service.fit_model(
                request=request,
                low_fidelity_polar=low_fidelity_result.raw_polar_curve,
                high_fidelity_anchor_results=[
                    *high_fidelity_result.anchor_results,
                    duplicated_anchor_result,
                ],
            )
