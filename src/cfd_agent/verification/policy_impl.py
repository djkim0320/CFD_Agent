"""Canonical runtime verification policy and adaptive refinement services.

This module is the application execution path used by orchestration.
"""

from __future__ import annotations

from math import sqrt
from statistics import mean
from typing import Sequence

from cfd_agent.domain import (
    ActiveCoefficientConstraint,
    AdaptiveAnchorCandidate,
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    AnalysisRequest,
    CoefficientThresholds,
    CorrectedPolarCurve,
    CorrectedPolarPoint,
    HFAnchorRequest,
    HFAnchorResult,
    PolarPoint,
    SolverRunStatus,
    VerificationReport,
    VerificationStatus,
    WorkflowPlan,
)
from cfd_agent.low_fidelity import LowFidelityFeaturePoint, LowFidelitySweepResult
from cfd_agent.verification.models import AdaptiveRefinementResult


class AdaptiveHighFidelityRefinementService:
    """Score AoA candidates and propose the next HF anchor evaluations."""

    def propose(
        self,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_polar: CorrectedPolarCurve,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        current_iteration: int = 0,
        active_constraints: Sequence[ActiveCoefficientConstraint] | None = None,
        budget_remaining: int | None = None,
    ) -> AdaptiveRefinementResult:
        """Return ranked candidates and the next adaptive HF anchor proposals."""
        policy = request.verification_policy
        refinement_policy = policy.adaptive_refinement
        active_constraint_list = list(active_constraints or policy.active_constraints)
        existing_anchor_aoa_deg = sorted(
            {
                round(result.anchor_request.condition.aoa_deg, 8)
                for result in high_fidelity_anchor_results
                if result.run_metadata.status == SolverRunStatus.SUCCEEDED
            }
        )
        selection_limit = refinement_policy.proposal_count
        if budget_remaining is not None:
            selection_limit = min(selection_limit, max(budget_remaining, 0))

        low_fidelity_by_aoa = {
            round(point.condition.aoa_deg, 8): point for point in low_fidelity_result.raw_polar_curve.points
        }
        low_fidelity_feature_by_aoa = {
            round(feature_point.aoa_deg, 8): feature_point for feature_point in low_fidelity_result.feature_points
        }

        ranked_candidates: list[AdaptiveAnchorCandidate] = []
        for corrected_point in sorted(corrected_polar.points, key=lambda item: item.condition.aoa_deg):
            aoa_value = round(corrected_point.condition.aoa_deg, 8)
            if self._is_too_close(
                aoa_deg=aoa_value,
                occupied_aoa_deg=existing_anchor_aoa_deg,
                min_spacing_deg=refinement_policy.min_spacing_deg,
            ):
                continue

            low_fidelity_point = low_fidelity_by_aoa.get(aoa_value)
            feature_point = low_fidelity_feature_by_aoa.get(aoa_value)
            if low_fidelity_point is None or feature_point is None:
                continue

            ranked_candidates.append(
                self._build_candidate(
                    corrected_point=corrected_point,
                    low_fidelity_point=low_fidelity_point,
                    feature_point=feature_point,
                    request=request,
                    active_constraints=active_constraint_list,
                )
            )

        ranked_candidates.sort(
            key=lambda candidate: (
                candidate.total_score,
                candidate.uncertainty_score,
                candidate.estimated_discrepancy_score,
                candidate.regime_transition_score,
                candidate.constraint_score,
                abs(candidate.aoa_deg),
            ),
            reverse=True,
        )

        selected_anchor_requests: list[HFAnchorRequest] = []
        occupied_aoa_deg = [*existing_anchor_aoa_deg]
        for candidate in ranked_candidates:
            if len(selected_anchor_requests) >= selection_limit:
                break
            if self._is_too_close(
                aoa_deg=candidate.aoa_deg,
                occupied_aoa_deg=occupied_aoa_deg,
                min_spacing_deg=refinement_policy.min_spacing_deg,
            ):
                continue

            occupied_aoa_deg.append(candidate.aoa_deg)
            selected_anchor_requests.append(
                HFAnchorRequest(
                    analysis_id=analysis_id,
                    condition=request.operating_point.model_copy(update={"aoa_deg": candidate.aoa_deg}),
                    iteration_index=current_iteration + 1,
                    selection_reason="adaptive_refinement:" + ",".join(candidate.reasons),
                )
            )

        return AdaptiveRefinementResult(
            analysis_id=analysis_id,
            selected_anchor_requests=selected_anchor_requests,
            ranked_candidates=ranked_candidates,
            selection_notes=[
                f"Ranked {len(ranked_candidates)} adaptive candidates.",
                f"Selected {len(selected_anchor_requests)} adaptive HF anchors.",
            ],
        )

    def _build_candidate(
        self,
        *,
        corrected_point: CorrectedPolarPoint,
        low_fidelity_point: PolarPoint,
        feature_point: LowFidelityFeaturePoint,
        request: AnalysisRequest,
        active_constraints: Sequence[ActiveCoefficientConstraint],
    ) -> AdaptiveAnchorCandidate:
        """Score one candidate AoA using uncertainty, discrepancy, regime, and constraint signals."""
        policy = request.verification_policy
        refinement_policy = policy.adaptive_refinement
        uncertainty_score = self._uncertainty_score(
            uncertainty=corrected_point.uncertainty,
            thresholds=policy.max_prediction_std,
        )
        discrepancy_score = self._discrepancy_score(
            corrected_coefficients=corrected_point.corrected_coefficients,
            low_fidelity_coefficients=low_fidelity_point.coefficients,
            thresholds=policy.rmse_limit,
        )
        regime_transition_score = self._regime_transition_score(feature_point)
        constraint_score = self._constraint_score(
            corrected_point=corrected_point,
            active_constraints=active_constraints,
        )
        total_score = (
            refinement_policy.uncertainty_weight * uncertainty_score
            + refinement_policy.discrepancy_weight * discrepancy_score
            + refinement_policy.regime_transition_weight * regime_transition_score
            + refinement_policy.constraint_weight * constraint_score
        )

        reasons: list[str] = []
        if uncertainty_score > 1.0:
            reasons.append("uncertainty")
        if discrepancy_score > 1.0:
            reasons.append("estimated_discrepancy")
        if regime_transition_score > 0.0:
            reasons.append("regime_transition")
        if constraint_score > 0.0:
            reasons.append("active_constraint")
        if not reasons:
            reasons.append("adaptive_priority")

        return AdaptiveAnchorCandidate(
            aoa_deg=corrected_point.condition.aoa_deg,
            total_score=max(total_score, 0.0),
            uncertainty_score=max(uncertainty_score, 0.0),
            estimated_discrepancy_score=max(discrepancy_score, 0.0),
            regime_transition_score=max(regime_transition_score, 0.0),
            constraint_score=max(constraint_score, 0.0),
            reasons=reasons,
        )

    @staticmethod
    def _uncertainty_score(
        *,
        uncertainty: AerodynamicCoefficientUncertainty,
        thresholds: CoefficientThresholds,
    ) -> float:
        """Normalize predictive uncertainty against the configured thresholds."""
        return mean(
            [
                uncertainty.cl_std / max(thresholds.cl, 1e-6),
                uncertainty.cd_std / max(thresholds.cd, 1e-6),
                uncertainty.cm_std / max(thresholds.cm, 1e-6),
            ]
        )

    @staticmethod
    def _discrepancy_score(
        *,
        corrected_coefficients: AerodynamicCoefficients,
        low_fidelity_coefficients: AerodynamicCoefficients,
        thresholds: CoefficientThresholds,
    ) -> float:
        """Estimate LF/HF discrepancy magnitude from the fitted correction signal."""
        return mean(
            [
                abs(corrected_coefficients.cl - low_fidelity_coefficients.cl) / max(thresholds.cl, 1e-6),
                abs(corrected_coefficients.cd - low_fidelity_coefficients.cd) / max(thresholds.cd, 1e-6),
                abs(corrected_coefficients.cm - low_fidelity_coefficients.cm) / max(thresholds.cm, 1e-6),
            ]
        )

    @staticmethod
    def _regime_transition_score(feature_point: LowFidelityFeaturePoint) -> float:
        """Prioritize candidate points near nonlinear or stall transitions."""
        if feature_point.is_stall_candidate:
            return 1.0
        if feature_point.is_nonlinear_candidate:
            return 0.75
        if not feature_point.is_linear_region:
            return 0.25
        return 0.0

    @staticmethod
    def _constraint_score(
        *,
        corrected_point: CorrectedPolarPoint,
        active_constraints: Sequence[ActiveCoefficientConstraint],
    ) -> float:
        """Bias candidate ranking toward active constraints when provided."""
        if not active_constraints:
            return 0.0

        aoa_value = corrected_point.condition.aoa_deg
        corrected_coefficients = corrected_point.corrected_coefficients
        scores: list[float] = []
        for constraint in active_constraints:
            coefficient_value = float(getattr(corrected_coefficients, constraint.coefficient.value))
            value_score = max(
                0.0,
                1.0 - abs(coefficient_value - constraint.target_value) / max(constraint.tolerance, 1e-6),
            )
            if constraint.aoa_deg is None:
                scores.append(constraint.weight * value_score)
                continue

            aoa_score = max(
                0.0,
                1.0 - abs(aoa_value - constraint.aoa_deg) / max(constraint.tolerance, 1e-6),
            )
            scores.append(constraint.weight * max(value_score, aoa_score))
        return max(scores, default=0.0)

    @staticmethod
    def _is_too_close(
        *,
        aoa_deg: float,
        occupied_aoa_deg: Sequence[float],
        min_spacing_deg: float,
    ) -> bool:
        """Return whether the candidate AoA is too close to existing or selected anchors."""
        return any(abs(aoa_deg - occupied) < min_spacing_deg for occupied in occupied_aoa_deg)


class VerificationService:
    """Canonical runtime verifier used by the orchestration workflow."""

    def __init__(
        self,
        refinement_service: AdaptiveHighFidelityRefinementService | None = None,
    ) -> None:
        self._refinement_service = refinement_service or AdaptiveHighFidelityRefinementService()

    def evaluate(
        self,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_polar: CorrectedPolarCurve,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        holdout_anchor_results: Sequence[HFAnchorResult] | None = None,
        current_iteration: int = 0,
        active_constraints: Sequence[ActiveCoefficientConstraint] | None = None,
    ) -> tuple[VerificationReport, AdaptiveRefinementResult | None]:
        """Return the verification report and any adaptive refinement proposal.

        `rmse` measures corrected-vs-HF error on successful training anchors.
        `holdout_rmse` measures corrected-vs-HF error on successful holdout HF points.
        When `holdout_rmse_limit` is not configured, holdout gating falls back to
        `rmse_limit`.
        """
        policy = request.verification_policy
        holdout_results = list(holdout_anchor_results or [])
        all_results = [*high_fidelity_anchor_results, *holdout_results]
        successful_results = [
            result for result in all_results if result.run_metadata.status == SolverRunStatus.SUCCEEDED
        ]
        successful_training_results = [
            result
            for result in high_fidelity_anchor_results
            if result.run_metadata.status == SolverRunStatus.SUCCEEDED
        ]
        failed_solver_run_count = len(all_results) - len(successful_results)
        solver_convergence_ok = failed_solver_run_count <= policy.max_failed_solver_runs

        physical_sanity_ok, physical_failed_checks = self._evaluate_physical_sanity(
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            request=request,
        )
        max_prediction_std = self._max_prediction_std(corrected_polar)
        uncertainty_violation_aoa_deg = self._uncertainty_violation_aoa_deg(
            corrected_polar=corrected_polar,
            request=request,
        )
        uncertainty_fraction = len(uncertainty_violation_aoa_deg) / max(len(corrected_polar.points), 1)
        uncertainty_ok = uncertainty_fraction <= policy.max_uncertainty_violation_fraction

        training_rmse, training_error_ok, training_failed_checks = self._evaluate_paired_rmse(
            corrected_polar=corrected_polar,
            hf_anchor_results=successful_training_results,
            tolerance_deg=policy.holdout_match_tolerance_deg,
            thresholds=policy.rmse_limit,
            failure_label="training_rmse_threshold_exceeded",
        )
        holdout_thresholds = policy.holdout_rmse_limit or policy.rmse_limit
        holdout_rmse, interval_coverage, holdout_evaluated_count = self._evaluate_holdouts(
            corrected_polar=corrected_polar,
            holdout_anchor_results=holdout_results,
            tolerance_deg=policy.holdout_match_tolerance_deg,
        )
        holdout_error_ok = None
        if holdout_evaluated_count > 0 and holdout_rmse is not None:
            holdout_error_ok = self._coefficients_within_thresholds(
                coefficients=holdout_rmse,
                thresholds=holdout_thresholds,
            ) and (interval_coverage is None or interval_coverage >= policy.min_interval_coverage)

        successful_training_anchor_aoa_deg = {
            round(result.anchor_request.condition.aoa_deg, 8) for result in successful_training_results
        }
        refinement_budget_remaining = max(
            request.anchor_policy.max_hf_points - len(successful_training_anchor_aoa_deg),
            0,
        )

        failed_checks: list[str] = []
        if not solver_convergence_ok:
            failed_checks.append("solver_convergence")
        failed_checks.extend(physical_failed_checks)
        if not uncertainty_ok:
            failed_checks.append("uncertainty_threshold_exceeded")
        failed_checks.extend(training_failed_checks)
        if holdout_error_ok is False:
            failed_checks.append("holdout_error_threshold_exceeded")

        proposal: AdaptiveRefinementResult | None = None
        if not solver_convergence_ok or not physical_sanity_ok:
            status = VerificationStatus.FAIL
        elif uncertainty_ok and training_error_ok is not False and holdout_error_ok is not False:
            status = VerificationStatus.PASS
        else:
            can_refine = current_iteration < policy.max_iterations and refinement_budget_remaining > 0
            if can_refine:
                proposal = self._refinement_service.propose(
                    analysis_id=analysis_id,
                    request=request,
                    low_fidelity_result=low_fidelity_result,
                    corrected_polar=corrected_polar,
                    high_fidelity_anchor_results=high_fidelity_anchor_results,
                    current_iteration=current_iteration,
                    active_constraints=active_constraints,
                    budget_remaining=refinement_budget_remaining,
                )
                if proposal.selected_anchor_requests:
                    status = VerificationStatus.NEEDS_MORE_HF
                else:
                    failed_checks.append("no_refinement_candidates_available")
                    status = VerificationStatus.FAIL
            else:
                failed_checks.append("refinement_budget_exhausted")
                status = VerificationStatus.FAIL

        report = VerificationReport(
            status=status,
            evaluated_anchor_count=len(all_results),
            rmse=training_rmse,
            holdout_rmse=holdout_rmse,
            max_prediction_std=max_prediction_std,
            interval_coverage=interval_coverage,
            solver_convergence_ok=solver_convergence_ok,
            physical_sanity_ok=physical_sanity_ok,
            uncertainty_ok=uncertainty_ok,
            holdout_error_ok=holdout_error_ok,
            holdout_evaluated_count=holdout_evaluated_count,
            uncertainty_violation_aoa_deg=uncertainty_violation_aoa_deg,
            refinement_budget_remaining=refinement_budget_remaining,
            failed_checks=failed_checks,
            recommended_next_anchor_aoa_deg=[
                anchor.condition.aoa_deg for anchor in (proposal.selected_anchor_requests if proposal else [])
            ],
            candidate_scores=proposal.ranked_candidates if proposal else [],
            summary=self._build_summary(
                status=status,
                failed_checks=failed_checks,
                recommended_count=len(proposal.selected_anchor_requests) if proposal else 0,
            ),
        )
        return report, proposal

    def verify(
        self,
        *,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_polar: CorrectedPolarCurve,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        holdout_anchor_results: Sequence[HFAnchorResult] | None = None,
        current_iteration: int = 0,
        analysis_id: str | None = None,
        active_constraints: Sequence[ActiveCoefficientConstraint] | None = None,
    ) -> VerificationReport:
        """Return only the structured verification report for MVP callers and tests."""
        resolved_analysis_id = analysis_id or self._resolve_analysis_id(
            high_fidelity_anchor_results,
            holdout_anchor_results,
        )
        report, _ = self.evaluate(
            analysis_id=resolved_analysis_id,
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=high_fidelity_anchor_results,
            holdout_anchor_results=holdout_anchor_results,
            current_iteration=current_iteration,
            active_constraints=active_constraints,
        )
        return report

    @staticmethod
    def _resolve_analysis_id(
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        holdout_anchor_results: Sequence[HFAnchorResult] | None,
    ) -> str:
        """Infer the analysis ID from HF results when the caller does not supply it."""
        for result in [*high_fidelity_anchor_results, *(holdout_anchor_results or [])]:
            if result.anchor_request.analysis_id:
                return result.anchor_request.analysis_id
            if result.run_metadata.analysis_id:
                return result.run_metadata.analysis_id
        return "analysis-unknown"

    def _evaluate_physical_sanity(
        self,
        *,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_polar: CorrectedPolarCurve,
        request: AnalysisRequest,
    ) -> tuple[bool, list[str]]:
        """Check basic corrected-polar sanity conditions."""
        thresholds = request.verification_policy.physical_sanity
        points = sorted(corrected_polar.points, key=lambda point: point.condition.aoa_deg)
        if not points:
            return False, ["corrected_polar_missing"]

        failed_checks: list[str] = []
        if any(abs(point.corrected_coefficients.cl) > thresholds.max_abs_cl for point in points):
            failed_checks.append("corrected_cl_out_of_bounds")
        if any(abs(point.corrected_coefficients.cm) > thresholds.max_abs_cm for point in points):
            failed_checks.append("corrected_cm_out_of_bounds")

        drag_violations = self._count_drag_shape_violations(
            points=points,
            tolerance=thresholds.drag_monotonicity_tolerance,
        )
        if drag_violations > thresholds.max_drag_shape_violations:
            failed_checks.append(f"drag_shape_violations:{drag_violations}")

        linear_slope_violations = self._count_linear_region_slope_violations(
            low_fidelity_result=low_fidelity_result,
            corrected_points=points,
            minimum_cl_slope_per_deg=thresholds.minimum_centerline_cl_slope_per_deg,
        )
        if linear_slope_violations > thresholds.max_linear_region_slope_violations:
            failed_checks.append(f"linear_region_slope_violations:{linear_slope_violations}")

        return not failed_checks, failed_checks

    @staticmethod
    def _count_drag_shape_violations(
        *,
        points: Sequence[CorrectedPolarPoint],
        tolerance: float,
    ) -> int:
        """Count deviations from a simple U-shaped drag polar."""
        if len(points) < 3:
            return 0

        cd_values = [point.corrected_coefficients.cd for point in points]
        min_index = min(range(len(cd_values)), key=cd_values.__getitem__)
        violation_count = 0

        for index in range(min_index):
            if cd_values[index + 1] > cd_values[index] + tolerance:
                violation_count += 1
        for index in range(min_index, len(cd_values) - 1):
            if cd_values[index + 1] < cd_values[index] - tolerance:
                violation_count += 1

        return violation_count

    @staticmethod
    def _count_linear_region_slope_violations(
        *,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_points: Sequence[CorrectedPolarPoint],
        minimum_cl_slope_per_deg: float,
    ) -> int:
        """Count corrected CL slope reversals in the LF-detected linear regime."""
        linear_start = low_fidelity_result.regime_summary.linear_region_start_aoa_deg
        linear_end = low_fidelity_result.regime_summary.linear_region_end_aoa_deg
        linear_points = [
            point
            for point in corrected_points
            if linear_start <= point.condition.aoa_deg <= linear_end
        ]
        if len(linear_points) < 2:
            return 0

        violation_count = 0
        for left_point, right_point in zip(linear_points, linear_points[1:]):
            delta_aoa = right_point.condition.aoa_deg - left_point.condition.aoa_deg
            if abs(delta_aoa) < 1e-9:
                continue
            slope = (
                right_point.corrected_coefficients.cl - left_point.corrected_coefficients.cl
            ) / delta_aoa
            if slope < minimum_cl_slope_per_deg:
                violation_count += 1
        return violation_count

    @staticmethod
    def _max_prediction_std(corrected_polar: CorrectedPolarCurve) -> AerodynamicCoefficientUncertainty | None:
        """Return the maximum predicted uncertainty observed across the corrected sweep."""
        if not corrected_polar.points:
            return None
        return AerodynamicCoefficientUncertainty(
            cl_std=max(point.uncertainty.cl_std for point in corrected_polar.points),
            cd_std=max(point.uncertainty.cd_std for point in corrected_polar.points),
            cm_std=max(point.uncertainty.cm_std for point in corrected_polar.points),
        )

    @staticmethod
    def _uncertainty_violation_aoa_deg(
        *,
        corrected_polar: CorrectedPolarCurve,
        request: AnalysisRequest,
    ) -> list[float]:
        """Return AoA points where any uncertainty component exceeds its threshold."""
        thresholds = request.verification_policy.max_prediction_std
        return [
            point.condition.aoa_deg
            for point in corrected_polar.points
            if (
                point.uncertainty.cl_std > thresholds.cl
                or point.uncertainty.cd_std > thresholds.cd
                or point.uncertainty.cm_std > thresholds.cm
            )
        ]

    def _evaluate_holdouts(
        self,
        *,
        corrected_polar: CorrectedPolarCurve,
        holdout_anchor_results: Sequence[HFAnchorResult],
        tolerance_deg: float,
    ) -> tuple[AerodynamicCoefficients | None, float | None, int]:
        """Evaluate holdout HF points against corrected predictions."""
        successful_holdouts = [
            result
            for result in holdout_anchor_results
            if result.run_metadata.status == SolverRunStatus.SUCCEEDED and result.polar_point is not None
        ]
        if not successful_holdouts:
            return None, None, 0

        squared_error = {"cl": 0.0, "cd": 0.0, "cm": 0.0}
        interval_hits = 0
        interval_total = 0
        matched_count = 0

        for holdout_result in successful_holdouts:
            holdout_point = holdout_result.polar_point
            if holdout_point is None:
                continue
            corrected_point = self._nearest_corrected_point(
                corrected_polar=corrected_polar,
                aoa_deg=holdout_point.condition.aoa_deg,
                tolerance_deg=tolerance_deg,
            )
            matched_count += 1
            squared_error["cl"] += (
                corrected_point.corrected_coefficients.cl - holdout_point.coefficients.cl
            ) ** 2
            squared_error["cd"] += (
                corrected_point.corrected_coefficients.cd - holdout_point.coefficients.cd
            ) ** 2
            squared_error["cm"] += (
                corrected_point.corrected_coefficients.cm - holdout_point.coefficients.cm
            ) ** 2

            for coefficient_name, std_name in (
                ("cl", "cl_std"),
                ("cd", "cd_std"),
                ("cm", "cm_std"),
            ):
                prediction = float(getattr(corrected_point.corrected_coefficients, coefficient_name))
                truth = float(getattr(holdout_point.coefficients, coefficient_name))
                std_value = float(getattr(corrected_point.uncertainty, std_name))
                if abs(prediction - truth) <= 2.0 * std_value:
                    interval_hits += 1
                interval_total += 1

        rmse = AerodynamicCoefficients(
            cl=sqrt(squared_error["cl"] / matched_count),
            cd=sqrt(squared_error["cd"] / matched_count),
            cm=sqrt(squared_error["cm"] / matched_count),
        )
        interval_coverage = interval_hits / interval_total if interval_total else None
        return rmse, interval_coverage, matched_count

    def _evaluate_paired_rmse(
        self,
        *,
        corrected_polar: CorrectedPolarCurve,
        hf_anchor_results: Sequence[HFAnchorResult],
        tolerance_deg: float,
        thresholds: CoefficientThresholds,
        failure_label: str,
    ) -> tuple[AerodynamicCoefficients | None, bool | None, list[str]]:
        """Evaluate paired corrected-vs-HF RMSE for training anchors or holdouts."""
        successful_results = [
            result
            for result in hf_anchor_results
            if result.run_metadata.status == SolverRunStatus.SUCCEEDED and result.polar_point is not None
        ]
        if not successful_results:
            return None, None, []

        squared_error = {"cl": 0.0, "cd": 0.0, "cm": 0.0}
        matched_count = 0
        for hf_result in successful_results:
            polar_point = hf_result.polar_point
            if polar_point is None:
                continue
            corrected_point = self._nearest_corrected_point(
                corrected_polar=corrected_polar,
                aoa_deg=polar_point.condition.aoa_deg,
                tolerance_deg=tolerance_deg,
            )
            matched_count += 1
            squared_error["cl"] += (
                corrected_point.corrected_coefficients.cl - polar_point.coefficients.cl
            ) ** 2
            squared_error["cd"] += (
                corrected_point.corrected_coefficients.cd - polar_point.coefficients.cd
            ) ** 2
            squared_error["cm"] += (
                corrected_point.corrected_coefficients.cm - polar_point.coefficients.cm
            ) ** 2

        rmse = AerodynamicCoefficients(
            cl=sqrt(squared_error["cl"] / matched_count),
            cd=sqrt(squared_error["cd"] / matched_count),
            cm=sqrt(squared_error["cm"] / matched_count),
        )
        passed = self._coefficients_within_thresholds(coefficients=rmse, thresholds=thresholds)
        return rmse, passed, [] if passed else [failure_label]

    @staticmethod
    def _nearest_corrected_point(
        *,
        corrected_polar: CorrectedPolarCurve,
        aoa_deg: float,
        tolerance_deg: float,
    ) -> CorrectedPolarPoint:
        """Return the nearest corrected point within the configured holdout tolerance."""
        if not corrected_polar.points:
            msg = "corrected_polar must contain points"
            raise ValueError(msg)

        nearest_point = min(
            corrected_polar.points,
            key=lambda point: abs(point.condition.aoa_deg - aoa_deg),
        )
        if abs(nearest_point.condition.aoa_deg - aoa_deg) > tolerance_deg:
            msg = f"missing corrected prediction near holdout AoA {aoa_deg}"
            raise ValueError(msg)
        return nearest_point

    @staticmethod
    def _coefficients_within_thresholds(
        *,
        coefficients: AerodynamicCoefficients,
        thresholds: CoefficientThresholds,
    ) -> bool:
        """Return whether every coefficient magnitude is within its configured threshold."""
        return (
            abs(coefficients.cl) <= thresholds.cl
            and coefficients.cd <= thresholds.cd
            and abs(coefficients.cm) <= thresholds.cm
        )

    @staticmethod
    def _build_summary(
        *,
        status: VerificationStatus,
        failed_checks: Sequence[str],
        recommended_count: int,
    ) -> str:
        """Build a concise human-readable verification summary."""
        if status == VerificationStatus.PASS:
            return "Verification passed and no additional HF anchors are required."
        if status == VerificationStatus.NEEDS_MORE_HF:
            return f"Verification recommends {recommended_count} additional HF anchors."
        if failed_checks:
            return "Verification failed: " + ", ".join(failed_checks)
        return "Verification failed."


class VerificationWorkflow:
    """Describe the verification and adaptive-refinement stages."""

    def build_plan(self, request: AnalysisRequest) -> WorkflowPlan:
        """Return scaffold stages for verification and adaptive refinement."""
        max_iterations = request.verification_policy.max_iterations
        return WorkflowPlan(
            stages=[
                "verify_correction_model_outputs",
                "score_adaptive_hf_refinement_candidates",
                "finalize_or_request_more_hf",
            ],
            notes=[
                f"Verification loop max iterations: {max_iterations}",
                "Verification checks solver convergence, physical sanity, uncertainty, and holdout error.",
            ],
        )
