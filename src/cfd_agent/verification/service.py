"""Compatibility assessment-oriented verification facade.

Application orchestration uses the canonical runtime verifier in
`cfd_agent.verification.policy_impl`. This module remains available for
tests and callers that need the `VerificationAssessment` response shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from cfd_agent.domain import (
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    AnalysisRequest,
    CoefficientThresholds,
    CorrectedPolarCurve,
    CorrectedPolarPoint,
    HFAnchorRequest,
    HFAnchorResult,
    SolverRunMetadata,
    SolverRunStatus,
    WorkflowPlan,
)
from cfd_agent.low_fidelity import LowFidelityFeaturePoint, LowFidelitySweepResult
from cfd_agent.verification.models import (
    AdaptiveAnchorCandidateScore,
    AdaptiveAnchorScoringConfig,
    VerificationAssessment,
    VerificationDecision,
    VerificationPolicyConfig,
)


@dataclass(slots=True)
class _Metrics:
    solver_converged: bool
    physical_sanity_passed: bool
    uncertainty_passed: bool
    rmse_passed: bool | None
    holdout_passed: bool | None
    interval_coverage: float | None
    rmse: tuple[float, float, float] | None
    holdout_rmse: tuple[float, float, float] | None
    max_prediction_std: AerodynamicCoefficientUncertainty | None
    failed_checks: list[str]


class VerificationService:
    """Compatibility verifier returning `VerificationAssessment` for non-runtime callers."""

    def __init__(
        self,
        *,
        policy: VerificationPolicyConfig | None = None,
        scoring: AdaptiveAnchorScoringConfig | None = None,
    ) -> None:
        self._policy = policy or VerificationPolicyConfig()
        self._scoring = scoring or AdaptiveAnchorScoringConfig()

    def evaluate(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_polar: CorrectedPolarCurve,
        solver_runs: list[SolverRunMetadata],
        *,
        iteration_index: int = 0,
        hf_anchor_results: list[HFAnchorResult] | None = None,
        holdout_hf_results: list[HFAnchorResult] | None = None,
    ) -> VerificationAssessment:
        """Return verification metrics.

        `rmse` measures fit error on the HF anchors used in the current iteration.
        `holdout_rmse` measures optional generalization error on separate holdout HF points.
        """
        hf_anchor_results = hf_anchor_results or []
        holdout_hf_results = holdout_hf_results or []
        metrics = self._compute_metrics(
            corrected_polar,
            solver_runs,
            hf_anchor_results,
            holdout_hf_results,
        )
        decision = self._decide(metrics, iteration_index)
        candidate_scores: list[AdaptiveAnchorCandidateScore] = []
        proposed_anchors: list[HFAnchorRequest] = []
        if decision == VerificationDecision.NEEDS_MORE_HF:
            candidate_scores, proposed_anchors = self.propose_next_anchors(
                analysis_id=analysis_id,
                request=request,
                low_fidelity_result=low_fidelity_result,
                corrected_polar=corrected_polar,
                hf_anchor_results=hf_anchor_results,
                current_iteration=iteration_index,
            )
        return VerificationAssessment(
            analysis_id=analysis_id,
            decision=decision,
            iteration_index=iteration_index,
            solver_converged=metrics.solver_converged,
            physical_sanity_passed=metrics.physical_sanity_passed,
            uncertainty_passed=metrics.uncertainty_passed,
            holdout_passed=metrics.holdout_passed,
            interval_coverage=metrics.interval_coverage,
            rmse=self._tuple_to_coefficients(metrics.rmse),
            holdout_rmse=self._tuple_to_coefficients(metrics.holdout_rmse),
            max_prediction_std=metrics.max_prediction_std,
            failed_checks=metrics.failed_checks,
            recommended_next_anchor_aoa_deg=[anchor.condition.aoa_deg for anchor in proposed_anchors],
            recommended_next_anchor_requests=proposed_anchors,
            candidate_scores=candidate_scores,
            summary=self._summarize(decision, metrics, proposed_anchors),
        )

    def propose_next_anchors(
        self,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_polar: CorrectedPolarCurve,
        hf_anchor_results: list[HFAnchorResult] | None = None,
        current_iteration: int = 0,
    ) -> tuple[list[AdaptiveAnchorCandidateScore], list[HFAnchorRequest]]:
        """Score adaptive candidates and mark them for the next HF iteration."""
        hf_anchor_results = hf_anchor_results or []
        existing_anchor_aoa_deg = {
            round(result.polar_point.condition.aoa_deg, 8)
            for result in hf_anchor_results
            if result.polar_point is not None
        }
        lf_feature_by_aoa = {round(item.aoa_deg, 8): item for item in low_fidelity_result.feature_points}
        lf_point_by_aoa = {
            round(point.condition.aoa_deg, 8): point for point in low_fidelity_result.raw_polar_curve.points
        }
        ranked: list[AdaptiveAnchorCandidateScore] = []
        for point in corrected_polar.points:
            aoa_key = round(point.condition.aoa_deg, 8)
            if any(abs(aoa_key - selected) < self._scoring.min_spacing_deg for selected in existing_anchor_aoa_deg):
                continue
            lf_point = lf_point_by_aoa.get(aoa_key)
            if lf_point is None:
                continue
            ranked.append(
                self._score_candidate(
                    point=point,
                    lf_point=lf_point,
                    lf_feature=lf_feature_by_aoa.get(aoa_key),
                    low_fidelity_result=low_fidelity_result,
                )
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        selected = ranked[: self._scoring.max_proposed_anchors]
        selected_requests = [
            HFAnchorRequest(
                analysis_id=analysis_id,
                condition=request.operating_point.model_copy(update={"aoa_deg": item.aoa_deg}),
                selection_reason=item.selection_reason,
                iteration_index=current_iteration + 1,
            )
            for item in selected
        ]
        return selected, selected_requests

    def _compute_metrics(
        self,
        corrected_polar: CorrectedPolarCurve,
        solver_runs: list[SolverRunMetadata],
        hf_anchor_results: list[HFAnchorResult],
        holdout_hf_results: list[HFAnchorResult],
    ) -> _Metrics:
        solver_converged = bool(solver_runs) and all(run.status == SolverRunStatus.SUCCEEDED for run in solver_runs)
        physical_sanity_passed, physical_failures = self._physical_sanity(corrected_polar)
        max_prediction_std, interval_coverage, uncertainty_passed, uncertainty_failures = self._uncertainty_metrics(
            corrected_polar
        )
        rmse, rmse_passed, rmse_failures = self._hf_result_rmse_metrics(
            corrected_polar=corrected_polar,
            hf_results=hf_anchor_results,
            thresholds=self._policy.rmse_limit,
            failure_label="rmse",
        )
        holdout_threshold = self._policy.holdout_rmse_limit or self._policy.rmse_limit
        holdout_rmse, holdout_passed, holdout_failures = self._hf_result_rmse_metrics(
            corrected_polar=corrected_polar,
            hf_results=holdout_hf_results,
            thresholds=holdout_threshold,
            failure_label="holdout_rmse",
        )
        failed_checks: list[str] = []
        if not solver_converged:
            failed_checks.append("solver_convergence")
        failed_checks.extend(physical_failures)
        failed_checks.extend(uncertainty_failures)
        failed_checks.extend(rmse_failures)
        failed_checks.extend(holdout_failures)
        return _Metrics(
            solver_converged=solver_converged,
            physical_sanity_passed=physical_sanity_passed,
            uncertainty_passed=uncertainty_passed,
            rmse_passed=rmse_passed,
            holdout_passed=holdout_passed,
            interval_coverage=interval_coverage,
            rmse=rmse,
            holdout_rmse=holdout_rmse,
            max_prediction_std=max_prediction_std,
            failed_checks=failed_checks,
        )

    def _decide(self, metrics: _Metrics, iteration_index: int) -> VerificationDecision:
        if self._policy.solver_must_converge and not metrics.solver_converged:
            return VerificationDecision.FAIL
        if not metrics.physical_sanity_passed:
            return VerificationDecision.FAIL
        unmet: list[str] = []
        if metrics.interval_coverage is None or metrics.interval_coverage < self._policy.min_interval_coverage:
            unmet.append("interval_coverage")
        if metrics.max_prediction_std is None or not self._within_limits(metrics.max_prediction_std, self._policy.max_prediction_std):
            unmet.append("prediction_std")
        if metrics.rmse_passed is False:
            unmet.append("rmse")
        if metrics.holdout_passed is False:
            unmet.append("holdout_rmse")
        if not unmet:
            return VerificationDecision.PASS
        if iteration_index >= self._policy.max_iterations - 1:
            return VerificationDecision.FAIL
        return VerificationDecision.NEEDS_MORE_HF

    def _physical_sanity(self, corrected_polar: CorrectedPolarCurve) -> tuple[bool, list[str]]:
        if not corrected_polar.points:
            return False, ["empty_corrected_polar"]
        ordered = sorted(corrected_polar.points, key=lambda item: item.condition.aoa_deg)
        failures: list[str] = []
        cl_values: list[float] = []
        for point in ordered:
            coeffs = point.corrected_coefficients
            if not all(isfinite(value) for value in (coeffs.cl, coeffs.cd, coeffs.cm)):
                failures.append("non_finite_coefficients")
                break
            if coeffs.cd < self._policy.physical_sanity_min_cd:
                failures.append("negative_drag")
                break
            cl_values.append(coeffs.cl)
        if self._count_turning_points(cl_values, self._policy.polar_shape_slope_tolerance) > self._policy.physical_sanity_max_turning_points:
            failures.append("excessive_cl_turning_points")
        return not failures, failures

    def _uncertainty_metrics(
        self,
        corrected_polar: CorrectedPolarCurve,
    ) -> tuple[AerodynamicCoefficientUncertainty | None, float | None, bool, list[str]]:
        if not corrected_polar.points:
            return None, None, False, ["empty_corrected_polar"]
        max_std = AerodynamicCoefficientUncertainty(
            cl_std=max(point.uncertainty.cl_std for point in corrected_polar.points),
            cd_std=max(point.uncertainty.cd_std for point in corrected_polar.points),
            cm_std=max(point.uncertainty.cm_std for point in corrected_polar.points),
        )
        coverage_count = sum(
            1 for point in corrected_polar.points if self._within_limits(point.uncertainty, self._policy.max_prediction_std)
        )
        interval_coverage = coverage_count / len(corrected_polar.points)
        failures = []
        if interval_coverage < self._policy.min_interval_coverage:
            failures.append("uncertainty_coverage")
        if not self._within_limits(max_std, self._policy.max_prediction_std):
            failures.append("uncertainty_limit")
        return max_std, interval_coverage, not failures, failures

    def _hf_result_rmse_metrics(
        self,
        corrected_polar: CorrectedPolarCurve,
        hf_results: list[HFAnchorResult],
        thresholds: CoefficientThresholds,
        failure_label: str,
    ) -> tuple[tuple[float, float, float] | None, bool | None, list[str]]:
        """Compute paired corrected-vs-HF RMSE for anchors or optional holdouts."""
        if not hf_results:
            return None, None, []
        diffs: list[tuple[float, float, float]] = []
        for hf_result in hf_results:
            if hf_result.run_metadata.status != SolverRunStatus.SUCCEEDED or hf_result.polar_point is None:
                continue
            nearest = self._nearest_corrected_point(
                corrected_polar=corrected_polar,
                target_aoa_deg=hf_result.polar_point.condition.aoa_deg,
            )
            if nearest is None:
                return None, False, [f"{failure_label}_aoa_mismatch"]
            diffs.append(
                (
                    nearest.corrected_coefficients.cl - hf_result.polar_point.coefficients.cl,
                    nearest.corrected_coefficients.cd - hf_result.polar_point.coefficients.cd,
                    nearest.corrected_coefficients.cm - hf_result.polar_point.coefficients.cm,
                )
            )
        if not diffs:
            return None, False, [f"{failure_label}_missing_polar_points"]
        rmse = self._rmse(diffs)
        passed = self._within_limits(rmse, thresholds)
        return rmse, passed, [] if passed else [failure_label]

    def _score_candidate(
        self,
        *,
        point: CorrectedPolarPoint,
        lf_point,
        lf_feature: LowFidelityFeaturePoint | None,
        low_fidelity_result: LowFidelitySweepResult,
    ) -> AdaptiveAnchorCandidateScore:
        uncertainty_score = self._normalize(
            fmean(
                [
                    point.uncertainty.cl_std / max(self._policy.max_prediction_std.cl, 1e-12),
                    point.uncertainty.cd_std / max(self._policy.max_prediction_std.cd, 1e-12),
                    point.uncertainty.cm_std / max(self._policy.max_prediction_std.cm, 1e-12),
                ]
            )
        )
        discrepancy_score = self._normalize(
            fmean(
                [
                    abs(point.corrected_coefficients.cl - lf_point.coefficients.cl),
                    abs(point.corrected_coefficients.cd - lf_point.coefficients.cd),
                    abs(point.corrected_coefficients.cm - lf_point.coefficients.cm),
                ]
            )
        )
        regime_score = self._regime_importance(lf_feature, low_fidelity_result)
        constraint_score = self._constraint_proximity_score(point.condition.aoa_deg)
        total_score = (
            self._scoring.uncertainty_weight * uncertainty_score
            + self._scoring.discrepancy_weight * discrepancy_score
            + self._scoring.regime_weight * regime_score
            + self._scoring.constraint_proximity_weight * constraint_score
        )
        return AdaptiveAnchorCandidateScore(
            aoa_deg=point.condition.aoa_deg,
            score=total_score,
            uncertainty_score=uncertainty_score,
            discrepancy_score=discrepancy_score,
            regime_score=regime_score,
            constraint_score=constraint_score,
            selection_reason=(
                f"score={total_score:.3f}; uncertainty={uncertainty_score:.3f}; discrepancy={discrepancy_score:.3f}; "
                f"regime={regime_score:.3f}; constraint={constraint_score:.3f}"
            ),
        )

    def _regime_importance(self, feature_point: LowFidelityFeaturePoint | None, low_fidelity_result: LowFidelitySweepResult) -> float:
        if feature_point is None:
            return 0.0
        if feature_point.is_stall_candidate:
            return 1.0
        if feature_point.is_nonlinear_candidate:
            return 0.8
        if feature_point.is_linear_region:
            distance = min(
                abs(feature_point.aoa_deg - low_fidelity_result.regime_summary.linear_region_start_aoa_deg),
                abs(feature_point.aoa_deg - low_fidelity_result.regime_summary.linear_region_end_aoa_deg),
            )
            return self._normalize(1.0 / (1.0 + distance))
        return 0.25

    def _constraint_proximity_score(self, aoa_deg: float) -> float:
        if not self._scoring.active_constraint_aoa_deg:
            return 0.0
        distance = min(abs(aoa_deg - value) for value in self._scoring.active_constraint_aoa_deg)
        return self._normalize(1.0 / (1.0 + distance))

    def _nearest_corrected_point(self, *, corrected_polar: CorrectedPolarCurve, target_aoa_deg: float) -> CorrectedPolarPoint | None:
        if not corrected_polar.points:
            return None
        nearest = min(corrected_polar.points, key=lambda point: abs(point.condition.aoa_deg - target_aoa_deg))
        if abs(nearest.condition.aoa_deg - target_aoa_deg) > self._policy.holdout_match_tolerance_deg:
            return None
        return nearest

    @staticmethod
    def _rmse(diffs: list[tuple[float, float, float]]) -> tuple[float, float, float]:
        return (
            (sum(item[0] ** 2 for item in diffs) / len(diffs)) ** 0.5,
            (sum(item[1] ** 2 for item in diffs) / len(diffs)) ** 0.5,
            (sum(item[2] ** 2 for item in diffs) / len(diffs)) ** 0.5,
        )

    @staticmethod
    def _within_limits(values: tuple[float, float, float] | AerodynamicCoefficientUncertainty, thresholds) -> bool:
        if isinstance(values, AerodynamicCoefficientUncertainty):
            return values.cl_std <= thresholds.cl and values.cd_std <= thresholds.cd and values.cm_std <= thresholds.cm
        return values[0] <= thresholds.cl and values[1] <= thresholds.cd and values[2] <= thresholds.cm

    @staticmethod
    def _tuple_to_coefficients(values: tuple[float, float, float] | None) -> AerodynamicCoefficients | None:
        if values is None:
            return None
        return AerodynamicCoefficients(cl=values[0], cd=values[1], cm=values[2])

    @staticmethod
    def _count_turning_points(values: list[float], slope_tolerance: float) -> int:
        if len(values) < 3:
            return 0
        signs: list[int] = []
        for left, right in zip(values, values[1:], strict=False):
            slope = right - left
            if abs(slope) <= slope_tolerance:
                continue
            signs.append(1 if slope > 0 else -1)
        return sum(1 for current, nxt in zip(signs, signs[1:], strict=False) if current != nxt)

    @staticmethod
    def _normalize(value: float) -> float:
        return max(0.0, min(1.0, value))

    def _summarize(self, decision: VerificationDecision, metrics: _Metrics, proposed_anchors: list[HFAnchorRequest]) -> str:
        if decision == VerificationDecision.PASS:
            return (
                "Verification passed: solver convergence, polar shape, uncertainty, "
                "training-anchor RMSE, and holdout checks satisfied."
            )
        if decision == VerificationDecision.NEEDS_MORE_HF:
            return f"Verification requires more HF anchors: proposed {len(proposed_anchors)} next anchors."
        reasons = ", ".join(metrics.failed_checks) if metrics.failed_checks else "policy failure"
        return f"Verification failed: {reasons}."


class VerificationWorkflow:
    """Compatibility planning surface for the assessment-oriented verifier."""

    def build_plan(self, request: AnalysisRequest) -> WorkflowPlan:
        return WorkflowPlan(
            stages=["verify_fused_results", "decide_refinement_or_finalize"],
            notes=[
                f"Verification loop max iterations: {request.verification_policy.max_iterations}",
                "Verification service evaluates solver convergence, polar shape, uncertainty, and holdout error.",
                "Adaptive refinement proposes the next HF anchors when thresholds are not satisfied.",
            ],
        )
