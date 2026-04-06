"""Tests for verification policy evaluation and adaptive HF refinement."""

from __future__ import annotations

from math import sqrt
import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    CoefficientThresholds,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    SolverRunStatus,
    SolverSpec,
    VerificationThresholds,
)
from cfd_agent.fusion import CorrectionModelService
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.verification import (
    AssessmentVerificationService,
    AdaptiveAnchorScoringConfig,
    VerificationDecision,
    VerificationPolicyConfig,
)


def make_request(*, verification_policy: VerificationThresholds | None = None) -> AnalysisRequest:
    """Create a representative analysis request for verification tests."""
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
        anchor_policy=AnchorPolicy(design_aoa_deg=6.0),
        verification_policy=verification_policy or VerificationThresholds(),
    )


def build_anchor_requests(
    request: AnalysisRequest,
    analysis_id: str,
    *,
    aoa_values: list[float],
    reason: str = "verification_test",
) -> list[HFAnchorRequest]:
    """Create deterministic HF anchor requests for training or holdout use."""
    return [
        HFAnchorRequest(
            analysis_id=analysis_id,
            condition=request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
            selection_reason=reason,
            iteration_index=0,
        )
        for aoa_deg in aoa_values
    ]


def compute_expected_rmse(corrected_polar, hf_results) -> tuple[float, float, float]:
    """Compute RMSE by pairing HF results to the nearest corrected prediction."""
    matched_results = [result for result in hf_results if result.polar_point is not None]
    squared_error = {"cl": 0.0, "cd": 0.0, "cm": 0.0}
    for result in matched_results:
        corrected_point = min(
            corrected_polar.points,
            key=lambda point: abs(point.condition.aoa_deg - result.polar_point.condition.aoa_deg),
        )
        squared_error["cl"] += (
            corrected_point.corrected_coefficients.cl - result.polar_point.coefficients.cl
        ) ** 2
        squared_error["cd"] += (
            corrected_point.corrected_coefficients.cd - result.polar_point.coefficients.cd
        ) ** 2
        squared_error["cm"] += (
            corrected_point.corrected_coefficients.cm - result.polar_point.coefficients.cm
        ) ** 2
    return (
        sqrt(squared_error["cl"] / len(matched_results)),
        sqrt(squared_error["cd"] / len(matched_results)),
        sqrt(squared_error["cm"] / len(matched_results)),
    )


class VerificationServiceTests(unittest.TestCase):
    """Verify the explicit stopping policy and adaptive anchor proposal logic."""

    def test_verification_passes_when_all_thresholds_are_satisfied(self) -> None:
        """A well-trained corrected polar should pass verification."""
        analysis_id = "analysis-verification-pass"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        training_requests = build_anchor_requests(
            request,
            analysis_id,
            aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
        )
        holdout_requests = build_anchor_requests(
            request,
            analysis_id,
            aoa_values=[1.0, 6.0, 10.0],
            reason="verification_holdout",
        )

        hf_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=training_requests,
        )
        holdout_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=holdout_requests,
        )
        _, corrected_polar = CorrectionModelService().fit_and_predict(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=hf_result.anchor_results,
        )

        assessment = AssessmentVerificationService(
            policy=VerificationPolicyConfig(min_interval_coverage=0.6),
        ).evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            solver_runs=[
                *low_fidelity_result.raw_solver_result.solver_runs,
                *(result.run_metadata for result in hf_result.anchor_results),
                *(result.run_metadata for result in holdout_result.anchor_results),
            ],
            hf_anchor_results=hf_result.anchor_results,
            holdout_hf_results=holdout_result.anchor_results,
        )

        self.assertEqual(assessment.decision, VerificationDecision.PASS)
        self.assertTrue(assessment.solver_converged)
        self.assertTrue(assessment.physical_sanity_passed)
        self.assertTrue(assessment.uncertainty_passed)
        self.assertEqual(assessment.failed_checks, [])
        self.assertEqual(assessment.recommended_next_anchor_requests, [])
        self.assertIsNotNone(assessment.rmse)
        self.assertIsNotNone(assessment.holdout_rmse)
        expected_training_rmse = compute_expected_rmse(corrected_polar, hf_result.anchor_results)
        expected_holdout_rmse = compute_expected_rmse(corrected_polar, holdout_result.anchor_results)
        self.assertAlmostEqual(assessment.rmse.cl, expected_training_rmse[0], places=12)
        self.assertAlmostEqual(assessment.rmse.cd, expected_training_rmse[1], places=12)
        self.assertAlmostEqual(assessment.rmse.cm, expected_training_rmse[2], places=12)
        self.assertAlmostEqual(assessment.holdout_rmse.cl, expected_holdout_rmse[0], places=12)
        self.assertAlmostEqual(assessment.holdout_rmse.cd, expected_holdout_rmse[1], places=12)
        self.assertAlmostEqual(assessment.holdout_rmse.cm, expected_holdout_rmse[2], places=12)
        self.assertNotEqual(assessment.rmse.model_dump(), assessment.holdout_rmse.model_dump())

    def test_verification_requests_more_hf_when_uncertainty_is_too_high(self) -> None:
        """Strict uncertainty thresholds should trigger adaptive HF proposals."""
        analysis_id = "analysis-verification-needs-more-hf"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        training_requests = build_anchor_requests(
            request,
            analysis_id,
            aoa_values=[-6.0, 0.0, 6.0, 12.0, 18.0],
        )

        hf_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=training_requests,
        )
        _, corrected_polar = CorrectionModelService().fit_and_predict(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=hf_result.anchor_results,
        )

        assessment = AssessmentVerificationService(
            policy=VerificationPolicyConfig(
                min_interval_coverage=1.0,
                max_prediction_std=CoefficientThresholds(cl=1e-6, cd=1e-6, cm=1e-6),
                max_iterations=5,
            ),
            scoring=AdaptiveAnchorScoringConfig(
                max_proposed_anchors=3,
                min_spacing_deg=1.0,
                active_constraint_aoa_deg=[7.0],
            ),
        ).evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            solver_runs=[
                *low_fidelity_result.raw_solver_result.solver_runs,
                *(result.run_metadata for result in hf_result.anchor_results),
            ],
            hf_anchor_results=hf_result.anchor_results,
            iteration_index=2,
        )

        self.assertEqual(assessment.decision, VerificationDecision.NEEDS_MORE_HF)
        self.assertFalse(assessment.uncertainty_passed)
        self.assertGreater(len(assessment.recommended_next_anchor_requests), 0)
        self.assertGreater(len(assessment.candidate_scores), 0)
        self.assertTrue(
            all(anchor.iteration_index == 3 for anchor in assessment.recommended_next_anchor_requests)
        )
        self.assertEqual(
            assessment.recommended_next_anchor_aoa_deg,
            [candidate.aoa_deg for candidate in assessment.candidate_scores[: len(assessment.recommended_next_anchor_aoa_deg)]],
        )
        self.assertTrue(any(candidate.constraint_score > 0.0 for candidate in assessment.candidate_scores))

    def test_verification_fails_when_solver_convergence_is_bad(self) -> None:
        """A failed solver run should force the verification outcome to fail."""
        analysis_id = "analysis-verification-fail"
        request = make_request()
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        training_requests = build_anchor_requests(
            request,
            analysis_id,
            aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
        )
        hf_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=training_requests,
        )
        _, corrected_polar = CorrectionModelService().fit_and_predict(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=hf_result.anchor_results,
        )

        failed_run = low_fidelity_result.raw_solver_result.solver_runs[0].model_copy(
            update={"status": SolverRunStatus.FAILED, "error_message": "synthetic convergence failure"}
        )
        assessment = AssessmentVerificationService().evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            solver_runs=[
                failed_run,
                *(result.run_metadata for result in hf_result.anchor_results),
            ],
            hf_anchor_results=hf_result.anchor_results,
        )

        self.assertEqual(assessment.decision, VerificationDecision.FAIL)
        self.assertFalse(assessment.solver_converged)
        self.assertIn("solver_convergence", assessment.failed_checks)
