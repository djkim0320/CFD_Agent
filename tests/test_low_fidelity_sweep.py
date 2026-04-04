"""Tests for the low-fidelity sweep pipeline and regime detection."""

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
from cfd_agent.low_fidelity import LowFidelityRegimeLabel, LowFidelitySweepService, RegimeDetectionConfig
from cfd_agent.solvers import MockLowFidelitySolver


def make_request(
    *,
    start_aoa_deg: float = -6.0,
    stop_aoa_deg: float = 18.0,
    step_aoa_deg: float = 1.0,
) -> AnalysisRequest:
    """Create a representative analysis request for LF sweep tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(
            start_aoa_deg=start_aoa_deg,
            stop_aoa_deg=stop_aoa_deg,
            step_aoa_deg=step_aoa_deg,
        ),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(),
        verification_policy=VerificationPolicy(),
    )


class LowFidelitySweepTests(unittest.TestCase):
    """Verify LF sweep execution and derivative-based regime annotations."""

    def test_mock_low_fidelity_sweep_runs_end_to_end(self) -> None:
        """The LF sweep service should return raw solver output plus derived features."""
        request = make_request(start_aoa_deg=-4.0, stop_aoa_deg=12.0, step_aoa_deg=2.0)
        service = LowFidelitySweepService(MockLowFidelitySolver())

        result = service.run("analysis-test", request)

        self.assertEqual(result.analysis_id, "analysis-test")
        self.assertEqual(result.requested_aoa_deg, request.aoa_sweep.values())
        self.assertEqual(len(result.raw_polar_curve.points), len(result.requested_aoa_deg))
        self.assertEqual(len(result.feature_points), len(result.requested_aoa_deg))
        self.assertEqual(result.raw_solver_result.solver_name, "mock-lf")
        self.assertGreater(result.regime_summary.reference_cl_slope_per_deg, 0.05)
        self.assertIn(
            result.regime_summary.linear_region_start_aoa_deg,
            result.requested_aoa_deg,
        )

        payload = result.model_dump(mode="json")
        self.assertEqual(payload["raw_solver_result"]["solver_name"], "mock-lf")
        self.assertEqual(len(payload["feature_points"]), len(result.feature_points))

    def test_regime_detection_finds_sensible_nonlinear_and_stall_candidates(self) -> None:
        """A broader mock sweep should identify plausible nonlinear and stall regions."""
        request = make_request(start_aoa_deg=-6.0, stop_aoa_deg=18.0, step_aoa_deg=1.0)
        service = LowFidelitySweepService(MockLowFidelitySolver())

        result = service.run("analysis-test", request)
        summary = result.regime_summary

        self.assertLessEqual(summary.linear_region_start_aoa_deg, 0.0)
        self.assertGreaterEqual(summary.linear_region_end_aoa_deg, 0.0)
        self.assertIsNotNone(summary.positive_nonlinear_onset_aoa_deg)
        self.assertIsNotNone(summary.positive_stall_onset_aoa_deg)
        self.assertGreater(summary.positive_nonlinear_onset_aoa_deg or 0.0, summary.linear_region_end_aoa_deg)
        self.assertGreater(summary.positive_stall_onset_aoa_deg or 0.0, summary.positive_nonlinear_onset_aoa_deg or 0.0)
        self.assertGreaterEqual(summary.positive_nonlinear_onset_aoa_deg or 0.0, 4.0)
        self.assertLessEqual(summary.positive_nonlinear_onset_aoa_deg or 0.0, 8.0)
        self.assertGreaterEqual(summary.positive_stall_onset_aoa_deg or 0.0, 10.0)
        self.assertLessEqual(summary.positive_stall_onset_aoa_deg or 0.0, 14.0)
        self.assertIn(summary.positive_stall_onset_aoa_deg, summary.anchor_seed_candidates_aoa_deg)

        zero_aoa_point = next(point for point in result.feature_points if point.aoa_deg == 0.0)
        self.assertEqual(zero_aoa_point.regime_label, LowFidelityRegimeLabel.LINEAR)

    def test_regime_detection_thresholds_are_configurable(self) -> None:
        """Stricter linearity thresholds should shrink the detected linear region."""
        request = make_request(start_aoa_deg=-6.0, stop_aoa_deg=18.0, step_aoa_deg=1.0)
        default_result = LowFidelitySweepService(MockLowFidelitySolver()).run("analysis-default", request)
        strict_service = LowFidelitySweepService(
            MockLowFidelitySolver(),
            detection_config=RegimeDetectionConfig(
                linear_slope_deviation_ratio_limit=0.08,
                nonlinear_slope_deviation_ratio_limit=0.16,
                stall_slope_ratio_limit=0.65,
            ),
        )

        strict_result = strict_service.run("analysis-strict", request)

        self.assertLessEqual(
            strict_result.regime_summary.linear_region_end_aoa_deg,
            default_result.regime_summary.linear_region_end_aoa_deg,
        )
        self.assertGreaterEqual(
            len(strict_result.regime_summary.anchor_seed_candidates_aoa_deg),
            1,
        )
