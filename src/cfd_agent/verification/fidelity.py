"""Explainable unified DFI services for adaptive HF candidate ranking."""

from __future__ import annotations

from math import erf, sqrt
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
    HFAnchorResult,
    PolarPoint,
    SolverRunStatus,
)
from cfd_agent.low_fidelity import LowFidelityFeaturePoint, LowFidelitySweepResult
from cfd_agent.verification.models import (
    AnchorSelectionDecision,
    BoundaryDFIConfig,
    CandidatePoint,
    DFIIndicatorName,
    DiscrepancyDFIConfig,
    DynamicFidelityIndicatorConfig,
)


class FidelityIndicatorService:
    """Boundary-style B-DFI scorer used when discrepancy collocation is unavailable."""

    def __init__(self, config: BoundaryDFIConfig | None = None) -> None:
        self._config = config or BoundaryDFIConfig()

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
        """Return ranked B-DFI decisions with selection flags and rationale."""
        return _rank_and_select_decisions(
            [
                self.score_candidate(
                    candidate=candidate,
                    policy=policy,
                    uncertainty_thresholds=uncertainty_thresholds,
                    discrepancy_thresholds=discrepancy_thresholds,
                )
                for candidate in candidates
            ],
            policy=policy,
            occupied_aoa_deg=occupied_aoa_deg,
            selection_limit=selection_limit,
        )

    def score_candidate(
        self,
        *,
        candidate: CandidatePoint,
        policy: AdaptiveRefinementPolicy,
        uncertainty_thresholds: CoefficientThresholds,
        discrepancy_thresholds: CoefficientThresholds,
    ) -> AnchorSelectionDecision:
        """Return one scored B-DFI decision for a candidate point."""
        component_scores = _component_scores(
            candidate=candidate,
            policy=policy,
            uncertainty_thresholds=uncertainty_thresholds,
            discrepancy_thresholds=discrepancy_thresholds,
        )
        probability = _b_dfi_probability(
            total_score=component_scores["total_score"],
            epsilon=self._config.score_epsilon,
        )
        rationale = list(candidate.rationale_inputs)
        rationale.append(
            f"B-DFI probability {probability:.3f} from boundary score {component_scores['total_score']:.3f}"
        )
        if candidate.collocated_discrepancy_sample_count <= 0:
            rationale.append("no collocated discrepancy samples are available, so B-DFI is used")

        return AnchorSelectionDecision(
            candidate=candidate,
            indicator_name=DFIIndicatorName.B_DFI,
            indicator_probability=probability,
            indicator_probability_threshold=self._config.hf_probability_threshold,
            meets_indicator_threshold=probability >= self._config.hf_probability_threshold,
            total_score=max(component_scores["total_score"], 0.0),
            uncertainty_score=max(component_scores["uncertainty_score"], 0.0),
            estimated_discrepancy_score=max(component_scores["discrepancy_score"], 0.0),
            regime_transition_score=max(component_scores["regime_score"], 0.0),
            constraint_proximity_score=max(component_scores["constraint_score"], 0.0),
            evaluation_cost_penalty=max(component_scores["cost_penalty"], 0.0),
            rationale=rationale,
            rationale_summary="; ".join(rationale),
        )


class DiscrepancyFidelityIndicatorService:
    """Discrepancy-driven D-DFI scorer used when collocated discrepancy data exists."""

    def __init__(self, config: DiscrepancyDFIConfig | None = None) -> None:
        self._config = config or DiscrepancyDFIConfig()

    def score_candidate(
        self,
        *,
        candidate: CandidatePoint,
        policy: AdaptiveRefinementPolicy,
        uncertainty_thresholds: CoefficientThresholds,
        discrepancy_thresholds: CoefficientThresholds,
    ) -> AnchorSelectionDecision:
        """Return one scored D-DFI decision for a candidate point."""
        component_scores = _component_scores(
            candidate=candidate,
            policy=policy,
            uncertainty_thresholds=uncertainty_thresholds,
            discrepancy_thresholds=discrepancy_thresholds,
        )
        discrepancy_uncertainty = candidate.discrepancy_uncertainty or candidate.predictive_uncertainty
        if candidate.estimated_discrepancy is None or discrepancy_uncertainty is None:
            msg = "D-DFI requires discrepancy mean and uncertainty inputs"
            raise ValueError(msg)

        probability = _d_dfi_probability(
            discrepancy=candidate.estimated_discrepancy,
            discrepancy_uncertainty=discrepancy_uncertainty,
            epsilon=self._config.epsilon,
            minimum_std=self._config.minimum_std,
        )
        total_score = max(component_scores["total_score"] * probability, 0.0)
        rationale = list(candidate.rationale_inputs)
        rationale.append(
            f"D-DFI discrepancy-exceedance probability {probability:.3f} from collocated discrepancy support"
        )
        rationale.append(
            f"collocated discrepancy sample count: {candidate.collocated_discrepancy_sample_count}"
        )

        return AnchorSelectionDecision(
            candidate=candidate,
            indicator_name=DFIIndicatorName.D_DFI,
            indicator_probability=probability,
            indicator_probability_threshold=self._config.hf_probability_threshold,
            meets_indicator_threshold=probability >= self._config.hf_probability_threshold,
            total_score=total_score,
            uncertainty_score=max(component_scores["uncertainty_score"], 0.0),
            estimated_discrepancy_score=max(component_scores["discrepancy_score"], 0.0),
            regime_transition_score=max(component_scores["regime_score"], 0.0),
            constraint_proximity_score=max(component_scores["constraint_score"], 0.0),
            evaluation_cost_penalty=max(component_scores["cost_penalty"], 0.0),
            rationale=rationale,
            rationale_summary="; ".join(rationale),
        )


class FidelityIndicatorRouter:
    """Choose D-DFI or B-DFI per candidate point and return explainable decisions."""

    def __init__(
        self,
        *,
        boundary_service: FidelityIndicatorService | None = None,
        discrepancy_service: DiscrepancyFidelityIndicatorService | None = None,
    ) -> None:
        self._boundary_service = boundary_service or FidelityIndicatorService()
        self._discrepancy_service = discrepancy_service or DiscrepancyFidelityIndicatorService()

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
        """Return ranked routed DFI decisions with selection flags and rationale."""
        return _rank_and_select_decisions(
            [
                self.score_candidate(
                    candidate=candidate,
                    policy=policy,
                    uncertainty_thresholds=uncertainty_thresholds,
                    discrepancy_thresholds=discrepancy_thresholds,
                )
                for candidate in candidates
            ],
            policy=policy,
            occupied_aoa_deg=occupied_aoa_deg,
            selection_limit=selection_limit,
        )

    def score_candidate(
        self,
        *,
        candidate: CandidatePoint,
        policy: AdaptiveRefinementPolicy,
        uncertainty_thresholds: CoefficientThresholds,
        discrepancy_thresholds: CoefficientThresholds,
    ) -> AnchorSelectionDecision:
        """Route one candidate through D-DFI or B-DFI."""
        if self._supports_discrepancy_indicator(candidate):
            return self._discrepancy_service.score_candidate(
                candidate=candidate,
                policy=policy,
                uncertainty_thresholds=uncertainty_thresholds,
                discrepancy_thresholds=discrepancy_thresholds,
            )
        return self._boundary_service.score_candidate(
            candidate=candidate,
            policy=policy,
            uncertainty_thresholds=uncertainty_thresholds,
            discrepancy_thresholds=discrepancy_thresholds,
        )

    @staticmethod
    def _supports_discrepancy_indicator(candidate: CandidatePoint) -> bool:
        """Return whether the candidate has enough collocated discrepancy support for D-DFI."""
        return (
            candidate.collocated_discrepancy_sample_count > 0
            and candidate.estimated_discrepancy is not None
            and (candidate.discrepancy_uncertainty is not None or candidate.predictive_uncertainty is not None)
        )


class DynamicFidelityIndicatorService:
    """Build candidate points from runtime artifacts and rank them through the DFI router."""

    def __init__(
        self,
        config: DynamicFidelityIndicatorConfig | None = None,
        router: FidelityIndicatorRouter | None = None,
    ) -> None:
        self._config = config or DynamicFidelityIndicatorConfig()
        self._router = router or FidelityIndicatorRouter(
            boundary_service=FidelityIndicatorService(config=self._config.b_dfi),
            discrepancy_service=DiscrepancyFidelityIndicatorService(config=self._config.d_dfi),
        )

    def rank_candidates(
        self,
        *,
        request: AnalysisRequest,
        low_fidelity_result: LowFidelitySweepResult,
        corrected_polar: CorrectedPolarCurve,
        high_fidelity_anchor_results: Sequence[HFAnchorResult] | None = None,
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
        collocated_sample_count = self._collocated_discrepancy_sample_count(
            low_fidelity_result=low_fidelity_result,
            high_fidelity_anchor_results=high_fidelity_anchor_results or [],
            tolerance_deg=request.verification_policy.holdout_pairing_tolerance_deg,
        )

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
                    collocated_sample_count=collocated_sample_count,
                )
            )

        return self._router.rank_candidates(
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
        collocated_sample_count: int,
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
            discrepancy_uncertainty=corrected_point.uncertainty,
            collocated_discrepancy_sample_count=max(collocated_sample_count, 0),
            regime_transition_importance=regime_importance,
            constraint_proximity=constraint_proximity,
            normalized_evaluation_cost=normalized_cost,
            rationale_inputs=rationale_inputs,
        )

    @staticmethod
    def _collocated_discrepancy_sample_count(
        *,
        low_fidelity_result: LowFidelitySweepResult,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        tolerance_deg: float,
    ) -> int:
        """Count successful HF anchors that are collocated with the LF sweep grid."""
        if not high_fidelity_anchor_results:
            return 0
        low_fidelity_aoa_deg = [
            point.condition.aoa_deg for point in low_fidelity_result.raw_polar_curve.points
        ]
        count = 0
        for result in high_fidelity_anchor_results:
            if result.run_metadata.status != SolverRunStatus.SUCCEEDED or result.polar_point is None:
                continue
            if any(
                abs(result.polar_point.condition.aoa_deg - aoa_deg) <= tolerance_deg
                for aoa_deg in low_fidelity_aoa_deg
            ):
                count += 1
        return count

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


def _component_scores(
    *,
    candidate: CandidatePoint,
    policy: AdaptiveRefinementPolicy,
    uncertainty_thresholds: CoefficientThresholds,
    discrepancy_thresholds: CoefficientThresholds,
) -> dict[str, float]:
    """Return the weighted component scores shared by D-DFI and B-DFI."""
    uncertainty_score = _uncertainty_score(
        uncertainty=candidate.predictive_uncertainty,
        thresholds=uncertainty_thresholds,
    )
    discrepancy_score = _discrepancy_score(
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
    return {
        "uncertainty_score": uncertainty_score,
        "discrepancy_score": discrepancy_score,
        "regime_score": regime_score,
        "constraint_score": constraint_score,
        "cost_penalty": cost_penalty,
        "total_score": total_score,
    }


def _rank_and_select_decisions(
    decisions: Sequence[AnchorSelectionDecision],
    *,
    policy: AdaptiveRefinementPolicy,
    occupied_aoa_deg: Sequence[float] | None,
    selection_limit: int | None,
) -> list[AnchorSelectionDecision]:
    """Sort decisions deterministically and apply threshold, spacing, and budget gates."""
    limit = policy.proposal_count if selection_limit is None else max(selection_limit, 0)
    occupied = list(occupied_aoa_deg or [])
    ranked = sorted(
        decisions,
        key=lambda decision: (
            -decision.total_score,
            -decision.indicator_probability,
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
        if not decision.meets_indicator_threshold:
            rationale.append(
                f"not selected because {decision.indicator_name.value} probability "
                f"{decision.indicator_probability:.3f} is below the HF threshold "
                f"{decision.indicator_probability_threshold:.3f}"
            )
        elif selected_count >= limit:
            rationale.append("not selected because the proposal budget was exhausted")
        elif _is_too_close(
            aoa_deg=aoa_deg,
            occupied_aoa_deg=occupied,
            min_spacing_deg=policy.min_spacing_deg,
        ):
            rationale.append("not selected because it is too close to an existing or higher-ranked anchor")
        else:
            selected = True
            selected_count += 1
            occupied.append(aoa_deg)
            rationale.append(
                f"selected for high-fidelity evaluation via {decision.indicator_name.value}"
            )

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


def _b_dfi_probability(*, total_score: float, epsilon: float) -> float:
    """Return a bounded HF-worthiness probability from the B-DFI score."""
    if total_score <= 0.0:
        return 0.0
    return min(total_score / (total_score + max(epsilon, 1e-6)), 1.0)


def _d_dfi_probability(
    *,
    discrepancy: AerodynamicCoefficients,
    discrepancy_uncertainty: AerodynamicCoefficientUncertainty,
    epsilon: CoefficientThresholds,
    minimum_std: float,
) -> float:
    """Return the average probability that discrepancy magnitude exceeds epsilon."""
    return mean(
        [
            _gaussian_exceedance_probability(
                mean_value=abs(discrepancy.cl),
                std_value=max(discrepancy_uncertainty.cl_std, minimum_std),
                epsilon_value=epsilon.cl,
            ),
            _gaussian_exceedance_probability(
                mean_value=abs(discrepancy.cd),
                std_value=max(discrepancy_uncertainty.cd_std, minimum_std),
                epsilon_value=epsilon.cd,
            ),
            _gaussian_exceedance_probability(
                mean_value=abs(discrepancy.cm),
                std_value=max(discrepancy_uncertainty.cm_std, minimum_std),
                epsilon_value=epsilon.cm,
            ),
        ]
    )


def _gaussian_exceedance_probability(
    *,
    mean_value: float,
    std_value: float,
    epsilon_value: float,
) -> float:
    """Return P(X > epsilon) for a normal magnitude proxy with mean and std."""
    if std_value <= 1e-12:
        return 1.0 if mean_value > epsilon_value else 0.0
    z_score = (epsilon_value - mean_value) / std_value
    return max(0.0, min(1.0, 1.0 - _normal_cdf(z_score)))


def _normal_cdf(value: float) -> float:
    """Return the standard normal cumulative distribution value."""
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _is_too_close(
    *,
    aoa_deg: float,
    occupied_aoa_deg: Sequence[float],
    min_spacing_deg: float,
) -> bool:
    """Return whether a candidate AoA violates the spacing rule."""
    return any(abs(aoa_deg - occupied) < min_spacing_deg for occupied in occupied_aoa_deg)
