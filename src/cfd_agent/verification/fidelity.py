"""Explainable fidelity-indicator services for adaptive HF candidate ranking."""

from __future__ import annotations

from statistics import mean
from typing import Sequence

from cfd_agent.domain import (
    ActiveCoefficientConstraint,
    AdaptiveRefinementPolicy,
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    AnalysisRequest,
    CoefficientThresholds,
    CorrectedPolarCurve,
    CorrectedPolarPoint,
    PolarPoint,
)
from cfd_agent.low_fidelity import LowFidelityFeaturePoint, LowFidelitySweepResult
from cfd_agent.verification.models import AnchorSelectionDecision, CandidatePoint


class FidelityIndicatorService:
    """Score and rank candidate HF points using transparent weighted signals."""

    def rank_candidates(
        self,
        *,
        candidates: Sequence[CandidatePoint],
        policy: AdaptiveRefinementPolicy,
        uncertainty_thresholds: CoefficientThresholds,
        discrepancy_thresholds: CoefficientThresholds,
        occupied_aoa_deg: Sequence[float] | None = None,
        selection_limit: int | None = None,
    ) -> list[AnchorSelectionDecision]:
        """Return ranked candidate decisions with selected flags and rationale."""
        limit = policy.proposal_count if selection_limit is None else max(selection_limit, 0)
        occupied = list(occupied_aoa_deg or [])
        ranked = sorted(
            [
                self.score_candidate(
                    candidate=candidate,
                    policy=policy,
                    uncertainty_thresholds=uncertainty_thresholds,
                    discrepancy_thresholds=discrepancy_thresholds,
                )
                for candidate in candidates
            ],
            key=lambda decision: (
                -decision.total_score,
                -decision.uncertainty_score,
                -decision.estimated_discrepancy_score,
                -decision.regime_transition_score,
                -decision.constraint_proximity_score,
                decision.evaluation_cost_penalty,
                abs(decision.candidate.condition.aoa_deg),
                decision.candidate.condition.aoa_deg,
            ),
        )

        finalized: list[AnchorSelectionDecision] = []
        selected_count = 0
        for rank, decision in enumerate(ranked, start=1):
            aoa_deg = decision.candidate.condition.aoa_deg
            rationale = list(decision.rationale)
            selected = False
            if selected_count >= limit:
                rationale.append("not selected because the proposal budget was exhausted")
            elif self._is_too_close(
                aoa_deg=aoa_deg,
                occupied_aoa_deg=occupied,
                min_spacing_deg=policy.min_spacing_deg,
            ):
                rationale.append("not selected because it is too close to an existing or higher-ranked anchor")
            else:
                selected = True
                selected_count += 1
                occupied.append(aoa_deg)
                rationale.append("selected for high-fidelity evaluation")

            finalized.append(
                decision.model_copy(
                    update={
                        "rank": rank,
                        "selected": selected,
                        "rationale": rationale,
                        "rationale_summary": "; ".join(rationale),
                    }
                )
            )
        return finalized

    def score_candidate(
        self,
        *,
        candidate: CandidatePoint,
        policy: AdaptiveRefinementPolicy,
        uncertainty_thresholds: CoefficientThresholds,
        discrepancy_thresholds: CoefficientThresholds,
    ) -> AnchorSelectionDecision:
        """Return one scored decision for a candidate point."""
        uncertainty_score = self._uncertainty_score(
            uncertainty=candidate.predictive_uncertainty,
            thresholds=uncertainty_thresholds,
        )
        discrepancy_score = self._discrepancy_score(
            discrepancy=candidate.estimated_discrepancy,
            thresholds=discrepancy_thresholds,
        )
        regime_score = max(candidate.regime_transition_importance, 0.0)
        constraint_score = max(candidate.constraint_proximity, 0.0)
        cost_penalty = policy.evaluation_cost_weight * candidate.normalized_evaluation_cost
        total_score = max(
            policy.uncertainty_weight * uncertainty_score
            + policy.discrepancy_weight * discrepancy_score
            + policy.regime_transition_weight * regime_score
            + policy.constraint_weight * constraint_score
            - cost_penalty,
            0.0,
        )

        rationale = list(candidate.rationale_inputs)
        if uncertainty_score > 0.0:
            rationale.append(f"predictive uncertainty contributes {uncertainty_score:.3f}")
        if discrepancy_score > 0.0:
            rationale.append(f"predicted LF/HF discrepancy contributes {discrepancy_score:.3f}")
        if regime_score > 0.0:
            rationale.append(f"regime-transition importance contributes {regime_score:.3f}")
        if constraint_score > 0.0:
            rationale.append(f"constraint proximity contributes {constraint_score:.3f}")
        if cost_penalty > 0.0:
            rationale.append(
                f"normalized evaluation cost {candidate.normalized_evaluation_cost:.3f} applies a {cost_penalty:.3f} penalty"
            )
        if not rationale:
            rationale.append("baseline adaptive priority")

        return AnchorSelectionDecision(
            candidate=candidate,
            total_score=total_score,
            uncertainty_score=max(uncertainty_score, 0.0),
            estimated_discrepancy_score=max(discrepancy_score, 0.0),
            regime_transition_score=max(regime_score, 0.0),
            constraint_proximity_score=max(constraint_score, 0.0),
            evaluation_cost_penalty=max(cost_penalty, 0.0),
            rationale=rationale,
            rationale_summary="; ".join(rationale),
        )

    @staticmethod
    def _uncertainty_score(
        *,
        uncertainty: AerodynamicCoefficientUncertainty | None,
        thresholds: CoefficientThresholds,
    ) -> float:
        """Normalize predictive uncertainty against configured thresholds."""
        if uncertainty is None:
            return 0.0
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
        discrepancy: AerodynamicCoefficients | None,
        thresholds: CoefficientThresholds,
    ) -> float:
        """Normalize estimated LF/HF discrepancy against configured thresholds."""
        if discrepancy is None:
            return 0.0
        return mean(
            [
                abs(discrepancy.cl) / max(thresholds.cl, 1e-6),
                abs(discrepancy.cd) / max(thresholds.cd, 1e-6),
                abs(discrepancy.cm) / max(thresholds.cm, 1e-6),
            ]
        )

    @staticmethod
    def _is_too_close(
        *,
        aoa_deg: float,
        occupied_aoa_deg: Sequence[float],
        min_spacing_deg: float,
    ) -> bool:
        """Return whether a candidate AoA violates the spacing rule."""
        return any(abs(aoa_deg - occupied) < min_spacing_deg for occupied in occupied_aoa_deg)


class DynamicFidelityIndicatorService:
    """Build candidate points from runtime artifacts and rank them for HF follow-up."""

    def __init__(
        self,
        scoring_service: FidelityIndicatorService | None = None,
    ) -> None:
        self._scoring_service = scoring_service or FidelityIndicatorService()

    def rank_candidates(
        self,
        *,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_polar: CorrectedPolarCurve,
        occupied_aoa_deg: Sequence[float] | None = None,
        active_constraints: Sequence[ActiveCoefficientConstraint] | None = None,
        selection_limit: int | None = None,
    ) -> list[AnchorSelectionDecision]:
        """Return ranked adaptive-fidelity decisions from LF and corrected data."""
        active_constraint_list = list(active_constraints or request.verification_policy.active_constraints)
        low_fidelity_by_aoa = {
            round(point.condition.aoa_deg, 8): point for point in low_fidelity_result.raw_polar_curve.points
        }
        low_fidelity_feature_by_aoa = {
            round(feature_point.aoa_deg, 8): feature_point for feature_point in low_fidelity_result.feature_points
        }

        candidates: list[CandidatePoint] = []
        for corrected_point in sorted(corrected_polar.points, key=lambda item: item.condition.aoa_deg):
            aoa_value = round(corrected_point.condition.aoa_deg, 8)
            low_fidelity_point = low_fidelity_by_aoa.get(aoa_value)
            feature_point = low_fidelity_feature_by_aoa.get(aoa_value)
            if low_fidelity_point is None or feature_point is None:
                continue
            candidates.append(
                self._build_candidate_point(
                    corrected_point=corrected_point,
                    low_fidelity_point=low_fidelity_point,
                    feature_point=feature_point,
                    request=request,
                    low_fidelity_result=low_fidelity_result,
                    active_constraints=active_constraint_list,
                )
            )

        return self._scoring_service.rank_candidates(
            candidates=candidates,
            policy=request.verification_policy.adaptive_refinement,
            uncertainty_thresholds=request.verification_policy.max_prediction_std,
            discrepancy_thresholds=request.verification_policy.rmse_limit,
            occupied_aoa_deg=occupied_aoa_deg,
            selection_limit=selection_limit,
        )

    def _build_candidate_point(
        self,
        *,
        corrected_point: CorrectedPolarPoint,
        low_fidelity_point: PolarPoint,
        feature_point: LowFidelityFeaturePoint,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
        active_constraints: Sequence[ActiveCoefficientConstraint],
    ) -> CandidatePoint:
        """Build one explainable candidate from LF and corrected runtime artifacts."""
        discrepancy = AerodynamicCoefficients(
            cl=abs(corrected_point.corrected_coefficients.cl - low_fidelity_point.coefficients.cl),
            cd=abs(corrected_point.corrected_coefficients.cd - low_fidelity_point.coefficients.cd),
            cm=abs(corrected_point.corrected_coefficients.cm - low_fidelity_point.coefficients.cm),
        )
        regime_importance = self._regime_transition_importance(feature_point)
        constraint_proximity = self._constraint_proximity(
            corrected_point=corrected_point,
            active_constraints=active_constraints,
        )
        normalized_cost = self._normalized_evaluation_cost(
            aoa_deg=corrected_point.condition.aoa_deg,
            request=request,
            low_fidelity_result=low_fidelity_result,
        )

        rationale_inputs: list[str] = []
        if feature_point.is_stall_candidate:
            rationale_inputs.append("near a likely stall-onset region")
        elif feature_point.is_nonlinear_candidate:
            rationale_inputs.append("near a nonlinear regime transition")
        elif not feature_point.is_linear_region:
            rationale_inputs.append("outside the linear lift regime")
        if constraint_proximity > 0.0:
            rationale_inputs.append("close to an active design constraint")

        return CandidatePoint(
            condition=corrected_point.condition,
            predictive_uncertainty=corrected_point.uncertainty,
            estimated_discrepancy=discrepancy,
            regime_transition_importance=regime_importance,
            constraint_proximity=constraint_proximity,
            normalized_evaluation_cost=normalized_cost,
            rationale_inputs=rationale_inputs,
        )

    @staticmethod
    def _regime_transition_importance(feature_point: LowFidelityFeaturePoint) -> float:
        """Return a normalized regime-transition importance score."""
        if feature_point.is_stall_candidate:
            return 1.0
        if feature_point.is_nonlinear_candidate:
            return 0.75
        if not feature_point.is_linear_region:
            return 0.25
        return 0.0

    @staticmethod
    def _constraint_proximity(
        *,
        corrected_point: CorrectedPolarPoint,
        active_constraints: Sequence[ActiveCoefficientConstraint],
    ) -> float:
        """Return a proximity score for active constraints, if any are present."""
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
    def _normalized_evaluation_cost(
        *,
        aoa_deg: float,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
    ) -> float:
        """Estimate a normalized evaluation cost from AoA distance over the sweep."""
        reference_aoa = request.operating_point.aoa_deg
        max_distance = max(
            (abs(requested_aoa - reference_aoa) for requested_aoa in low_fidelity_result.requested_aoa_deg),
            default=0.0,
        )
        if max_distance <= 1e-9:
            return 0.0
        return min(abs(aoa_deg - reference_aoa) / max_distance, 1.0)
