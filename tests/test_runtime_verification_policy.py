"""Direct tests for the runtime verification path used by orchestration."""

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
    SolverSpec,
    VerificationStatus,
    VerificationThresholds,
)
from cfd_agent.fusion import CorrectionModelService
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.verification import RuntimeVerificationService


def make_request(*, verification_policy: VerificationThresholds | None = None) -> AnalysisRequest:
    """Create a representative analysis request for runtime verification tests."""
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
    reason: str = "runtime_verification_test",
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


class RuntimeVerificationPolicyTests(unittest.TestCase):
    """Lock down runtime verification semantics used by orchestration."""

    def _build_reference_case(
        self,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        training_aoa_values: list[float],
        holdout_aoa_values: list[float] | None = None,
    ):
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        training_requests = build_anchor_requests(
            request,
            analysis_id,
            aoa_values=training_aoa_values,
            reason="training_anchor",
        )
        training_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=training_requests,
        )
        holdout_result = None
        if holdout_aoa_values:
            holdout_requests = build_anchor_requests(
                request,
                analysis_id,
                aoa_values=holdout_aoa_values,
                reason="holdout_anchor",
            )
            holdout_result = MockHighFidelitySolver().run_anchor_points(
                analysis_id=analysis_id,
                request=request,
                anchor_requests=holdout_requests,
            )
        _, corrected_polar = CorrectionModelService().fit_and_predict(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=training_result.anchor_results,
        )
        return low_fidelity_result, training_result, holdout_result, corrected_polar

    def test_runtime_verifier_reports_distinct_training_and_holdout_rmse(self) -> None:
        """Runtime report should separate training-anchor RMSE from holdout-only RMSE."""
        analysis_id = "analysis-runtime-report"
        request = make_request(
            verification_policy=VerificationThresholds(min_interval_coverage=0.6)
        )
        low_fidelity_result, training_result, holdout_result, corrected_polar = self._build_reference_case(
            analysis_id=analysis_id,
            request=request,
            training_aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
            holdout_aoa_values=[2.0, 10.0, 17.0],
        )

        report, proposal = RuntimeVerificationService().evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=training_result.anchor_results,
            holdout_anchor_results=holdout_result.anchor_results if holdout_result is not None else None,
            current_iteration=0,
        )

        expected_training_rmse = compute_expected_rmse(corrected_polar, training_result.anchor_results)
        expected_holdout_rmse = compute_expected_rmse(corrected_polar, holdout_result.anchor_results)

        self.assertEqual(report.status, VerificationStatus.PASS)
        self.assertIsNone(proposal)
        self.assertIsNotNone(report.rmse)
        self.assertIsNotNone(report.holdout_rmse)
        self.assertEqual(report.recommended_candidate_regions, [])
        self.assertAlmostEqual(report.rmse.cl, expected_training_rmse[0], places=12)
        self.assertAlmostEqual(report.rmse.cd, expected_training_rmse[1], places=12)
        self.assertAlmostEqual(report.rmse.cm, expected_training_rmse[2], places=12)
        self.assertAlmostEqual(report.holdout_rmse.cl, expected_holdout_rmse[0], places=12)
        self.assertAlmostEqual(report.holdout_rmse.cd, expected_holdout_rmse[1], places=12)
        self.assertAlmostEqual(report.holdout_rmse.cm, expected_holdout_rmse[2], places=12)
        self.assertNotEqual(report.rmse.model_dump(), report.holdout_rmse.model_dump())

    def test_runtime_verifier_uses_holdout_specific_rmse_limit_when_provided(self) -> None:
        """Holdout gating should use holdout_rmse_limit instead of the training rmse_limit."""
        analysis_id = "analysis-runtime-holdout-limit"
        request = make_request(
            verification_policy=VerificationThresholds(
                max_iterations=5,
                min_interval_coverage=0.0,
                rmse_limit=CoefficientThresholds(cl=1.0, cd=1.0, cm=1.0),
                holdout_rmse_limit=CoefficientThresholds(cl=1e-4, cd=1e-4, cm=1e-4),
            )
        )
        low_fidelity_result, training_result, holdout_result, corrected_polar = self._build_reference_case(
            analysis_id=analysis_id,
            request=request,
            training_aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
            holdout_aoa_values=[2.0, 10.0, 17.0],
        )

        report, proposal = RuntimeVerificationService().evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=training_result.anchor_results,
            holdout_anchor_results=holdout_result.anchor_results if holdout_result is not None else None,
            current_iteration=1,
        )

        self.assertEqual(report.status, VerificationStatus.NEEDS_MORE_HF)
        self.assertFalse(report.holdout_error_ok)
        self.assertNotIn("training_rmse_threshold_exceeded", report.failed_checks)
        self.assertIn("holdout_error_threshold_exceeded", report.failed_checks)
        self.assertIsNotNone(report.rmse)
        self.assertLess(report.rmse.cl, request.verification_policy.rmse_limit.cl)
        self.assertIsNotNone(proposal)
        self.assertGreater(len(proposal.selected_anchor_requests), 0)
        self.assertEqual(report.recommended_next_anchor_aoa_deg, [anchor.condition.aoa_deg for anchor in proposal.selected_anchor_requests])
        self.assertTrue(all(anchor.iteration_index == 2 for anchor in proposal.selected_anchor_requests))
        self.assertTrue(all(anchor.selection_score > 0.0 for anchor in proposal.selected_anchor_requests))
        self.assertTrue(all(anchor.selection_rationale for anchor in proposal.selected_anchor_requests))
        self.assertTrue(
            all(anchor.source_policy_name == "dynamic_fidelity_indicator" for anchor in proposal.selected_anchor_requests)
        )
        self.assertGreater(len(report.candidate_scores), 0)
        self.assertGreater(len(report.suspicious_regions), 0)
        self.assertGreater(len(report.recommended_candidate_regions), 0)
        self.assertTrue(any(region.region_kind in {"nonlinear_transition", "stall_transition"} for region in report.suspicious_regions))
        self.assertTrue(all(region.reasons for region in report.recommended_candidate_regions))
        self.assertTrue(all(region.recommended_for_hf for region in report.recommended_candidate_regions))
        self.assertEqual(
            [region.aoa_deg for region in report.recommended_candidate_regions],
            [anchor.condition.aoa_deg for anchor in proposal.selected_anchor_requests],
        )
        self.assertTrue(all(candidate.reasons for candidate in report.candidate_scores[:3]))
        self.assertTrue(all(isinstance(candidate.total_score, float) for candidate in report.candidate_scores[:3]))

    def test_runtime_verifier_reports_uncertainty_driven_suspicious_regions(self) -> None:
        """Strict uncertainty thresholds should surface suspicious transition regions with reasons."""
        analysis_id = "analysis-runtime-uncertainty-regions"
        request = make_request(
            verification_policy=VerificationThresholds(
                max_iterations=5,
                min_interval_coverage=1.0,
                max_prediction_std=CoefficientThresholds(cl=1e-6, cd=1e-6, cm=1e-6),
            )
        )
        low_fidelity_result, training_result, _, corrected_polar = self._build_reference_case(
            analysis_id=analysis_id,
            request=request,
            training_aoa_values=[-6.0, 0.0, 6.0, 12.0, 18.0],
        )

        report, proposal = RuntimeVerificationService().evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=training_result.anchor_results,
            current_iteration=2,
        )

        self.assertEqual(report.status, VerificationStatus.NEEDS_MORE_HF)
        self.assertFalse(report.uncertainty_ok)
        self.assertIsNotNone(proposal)
        self.assertGreater(len(report.suspicious_regions), 0)
        self.assertTrue(
            any(
                "uncertainty" in " ".join(region.reasons).lower()
                for region in report.suspicious_regions
            )
        )
        self.assertTrue(
            any(region.region_kind in {"nonlinear_transition", "stall_transition"} for region in report.suspicious_regions)
        )

    def test_runtime_verifier_falls_back_to_rmse_limit_for_holdouts(self) -> None:
        """Holdout gating should explicitly fall back to rmse_limit when no holdout limit is set."""
        analysis_id = "analysis-runtime-holdout-fallback"
        request = make_request(
            verification_policy=VerificationThresholds(
                max_iterations=5,
                min_interval_coverage=0.0,
                rmse_limit=CoefficientThresholds(cl=1e-4, cd=1e-4, cm=1e-4),
                holdout_rmse_limit=None,
            )
        )
        low_fidelity_result, training_result, holdout_result, corrected_polar = self._build_reference_case(
            analysis_id=analysis_id,
            request=request,
            training_aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
            holdout_aoa_values=[2.0, 10.0, 17.0],
        )

        report, proposal = RuntimeVerificationService().evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=training_result.anchor_results,
            holdout_anchor_results=holdout_result.anchor_results if holdout_result is not None else None,
            current_iteration=0,
        )

        self.assertEqual(report.status, VerificationStatus.NEEDS_MORE_HF)
        self.assertFalse(report.holdout_error_ok)
        self.assertIn("holdout_error_threshold_exceeded", report.failed_checks)
        self.assertNotIn("training_rmse_threshold_exceeded", report.failed_checks)
        self.assertIsNotNone(proposal)
        self.assertGreater(len(proposal.selected_anchor_requests), 0)
        self.assertTrue(all(anchor.selection_rationale for anchor in proposal.selected_anchor_requests))
        self.assertTrue(
            all(anchor.source_policy_name == "dynamic_fidelity_indicator" for anchor in proposal.selected_anchor_requests)
        )

    def test_runtime_verifier_uses_training_rmse_in_decision_logic(self) -> None:
        """Training-anchor RMSE should participate in runtime refinement decisions."""
        analysis_id = "analysis-runtime-training-rmse"
        request = make_request(
            verification_policy=VerificationThresholds(
                max_iterations=5,
                min_interval_coverage=0.0,
                rmse_limit=CoefficientThresholds(cl=1e-12, cd=1e-12, cm=1e-12),
            )
        )
        low_fidelity_result, training_result, _, corrected_polar = self._build_reference_case(
            analysis_id=analysis_id,
            request=request,
            training_aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
        )

        report, proposal = RuntimeVerificationService().evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=training_result.anchor_results,
            current_iteration=0,
        )

        self.assertEqual(report.status, VerificationStatus.NEEDS_MORE_HF)
        self.assertIn("training_rmse_threshold_exceeded", report.failed_checks)
        self.assertIsNone(report.holdout_rmse)
        self.assertIsNone(report.holdout_error_ok)
        self.assertIsNotNone(proposal)
        self.assertGreater(len(proposal.selected_anchor_requests), 0)
        self.assertTrue(all(anchor.selection_score > 0.0 for anchor in proposal.selected_anchor_requests))

    def test_runtime_verifier_fails_when_physical_sanity_is_violated(self) -> None:
        """Runtime verification should fail when corrected polar sanity checks are violated."""
        analysis_id = "analysis-runtime-physical-fail"
        request = make_request()
        low_fidelity_result, training_result, _, corrected_polar = self._build_reference_case(
            analysis_id=analysis_id,
            request=request,
            training_aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
        )
        mutated_points = list(corrected_polar.points)
        mutated_points[-1] = mutated_points[-1].model_copy(
            update={
                "corrected_coefficients": mutated_points[-1].corrected_coefficients.model_copy(
                    update={"cl": 3.2}
                )
            }
        )
        invalid_corrected_polar = corrected_polar.model_copy(update={"points": mutated_points})

        report, proposal = RuntimeVerificationService().evaluate(
            analysis_id=analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=invalid_corrected_polar,
            high_fidelity_anchor_results=training_result.anchor_results,
            current_iteration=0,
        )

        self.assertEqual(report.status, VerificationStatus.FAIL)
        self.assertFalse(report.physical_sanity_ok)
        self.assertIn("corrected_cl_out_of_bounds", report.failed_checks)
        self.assertIsNone(proposal)
        self.assertEqual(report.recommended_candidate_regions, [])
