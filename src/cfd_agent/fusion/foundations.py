"""Shared variable-fidelity assessment and sampling foundations.

These helpers stay below the workflow layer so future surrogate families can
reuse LF/HF trend diagnostics, sample augmentation, and CCF tracking without
changing the mock-first public API.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import log10, sqrt
from typing import TypeVar

from cfd_agent.fusion.models import (
    CCFComponents,
    CCFTrackingConfig,
    CCFTrackingSnapshot,
    CorrectionPredictionPoint,
    CorrectionTrainingPoint,
    SampleAugmentationConfig,
    TrendAdequacyAssessment,
    TrendAdequacyClass,
    TrendAdequacyConfig,
)


SamplePointT = TypeVar("SamplePointT", bound=CorrectionPredictionPoint)


class TrendAdequacyAssessor:
    """Assess whether LF trends are adequate to support HF discrepancy learning."""

    def __init__(self, config: TrendAdequacyConfig | None = None) -> None:
        self._config = config or TrendAdequacyConfig()

    def assess(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
        *,
        reference_transition_aoa_deg: Sequence[float] = (),
    ) -> TrendAdequacyAssessment:
        """Classify LF/HF trend adequacy using agreement, discrepancy, and regime coverage."""
        ordered_points = sorted(training_points, key=lambda point: point.condition.aoa_deg)
        if not ordered_points:
            msg = "at least one LF/HF training point is required for trend adequacy assessment"
            raise ValueError(msg)

        rank_agreement_score = self._rank_agreement_score(ordered_points)
        normalized_discrepancy_value = self._normalized_discrepancy_value(ordered_points)
        normalized_discrepancy_score = 1.0 / (1.0 + normalized_discrepancy_value)
        regime_alignment_score = self._regime_alignment_score(
            ordered_points,
            reference_transition_aoa_deg=reference_transition_aoa_deg,
        )
        aggregate_score = self._weighted_average(
            rank_agreement_score=rank_agreement_score,
            normalized_discrepancy_score=normalized_discrepancy_score,
            regime_alignment_score=regime_alignment_score,
        )
        classification = self._classify(aggregate_score)
        rationale = self._build_rationale(
            classification=classification,
            rank_agreement_score=rank_agreement_score,
            normalized_discrepancy_value=normalized_discrepancy_value,
            regime_alignment_score=regime_alignment_score,
            reference_transition_count=len(reference_transition_aoa_deg),
        )
        return TrendAdequacyAssessment(
            classification=classification,
            aggregate_score=aggregate_score,
            rank_agreement_score=rank_agreement_score,
            normalized_discrepancy_score=normalized_discrepancy_score,
            normalized_discrepancy_value=normalized_discrepancy_value,
            regime_alignment_score=regime_alignment_score,
            training_sample_count=len(ordered_points),
            reference_transition_count=len(reference_transition_aoa_deg),
            rationale=rationale,
            summary=self._build_summary(classification, aggregate_score),
        )

    def _weighted_average(
        self,
        *,
        rank_agreement_score: float,
        normalized_discrepancy_score: float,
        regime_alignment_score: float,
    ) -> float:
        """Combine the component scores into one normalized adequacy score."""
        total_weight = (
            self._config.rank_agreement_weight
            + self._config.normalized_discrepancy_weight
            + self._config.regime_alignment_weight
        )
        weighted_sum = (
            rank_agreement_score * self._config.rank_agreement_weight
            + normalized_discrepancy_score * self._config.normalized_discrepancy_weight
            + regime_alignment_score * self._config.regime_alignment_weight
        )
        return weighted_sum / total_weight

    def _classify(self, aggregate_score: float) -> TrendAdequacyClass:
        """Map one aggregate adequacy score into a qualitative class."""
        if aggregate_score >= self._config.good_threshold:
            return TrendAdequacyClass.GOOD
        if aggregate_score >= self._config.uncertain_threshold:
            return TrendAdequacyClass.UNCERTAIN
        return TrendAdequacyClass.POOR

    @staticmethod
    def _rank_agreement_score(training_points: Sequence[CorrectionTrainingPoint]) -> float:
        """Measure whether LF and HF preserve relative coefficient ordering."""
        scores = [
            TrendAdequacyAssessor._pairwise_order_agreement(
                [point.low_fidelity_coefficients.cl for point in training_points],
                [point.high_fidelity_coefficients.cl for point in training_points],
            ),
            TrendAdequacyAssessor._pairwise_order_agreement(
                [point.low_fidelity_coefficients.cd for point in training_points],
                [point.high_fidelity_coefficients.cd for point in training_points],
            ),
            TrendAdequacyAssessor._pairwise_order_agreement(
                [point.low_fidelity_coefficients.cm for point in training_points],
                [point.high_fidelity_coefficients.cm for point in training_points],
            ),
        ]
        return sum(scores) / len(scores)

    @staticmethod
    def _pairwise_order_agreement(low_values: Sequence[float], high_values: Sequence[float]) -> float:
        """Return the fraction of pairwise orderings that LF and HF agree on."""
        if len(low_values) < 2:
            return 1.0

        total_pairs = 0
        agreement = 0.0
        for left_index in range(len(low_values) - 1):
            for right_index in range(left_index + 1, len(low_values)):
                low_delta = low_values[right_index] - low_values[left_index]
                high_delta = high_values[right_index] - high_values[left_index]
                total_pairs += 1
                if abs(low_delta) <= 1e-12 and abs(high_delta) <= 1e-12:
                    agreement += 1.0
                elif abs(low_delta) <= 1e-12 or abs(high_delta) <= 1e-12:
                    agreement += 0.5
                elif low_delta * high_delta > 0.0:
                    agreement += 1.0

        return agreement / total_pairs if total_pairs else 1.0

    @staticmethod
    def _normalized_discrepancy_value(training_points: Sequence[CorrectionTrainingPoint]) -> float:
        """Compute a scale-aware LF/HF discrepancy value across CL, CD, and CM."""
        discrepancy_values = []
        for coefficient_name in ("cl", "cd", "cm"):
            hf_values = [
                float(getattr(point.high_fidelity_coefficients, coefficient_name))
                for point in training_points
            ]
            lf_values = [
                float(getattr(point.low_fidelity_coefficients, coefficient_name))
                for point in training_points
            ]
            squared_error = sum(
                (high_value - low_value) ** 2
                for high_value, low_value in zip(hf_values, lf_values, strict=True)
            )
            rmse = sqrt(squared_error / len(training_points))
            scale = max(max(hf_values) - min(hf_values), abs(sum(hf_values) / len(hf_values)), 1e-6)
            discrepancy_values.append(rmse / scale)

        return sum(discrepancy_values) / len(discrepancy_values)

    def _regime_alignment_score(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
        *,
        reference_transition_aoa_deg: Sequence[float],
    ) -> float:
        """Measure whether LF/HF paired samples cover important regime transitions."""
        if not reference_transition_aoa_deg:
            return 0.5

        sample_aoa_deg = [point.condition.aoa_deg for point in training_points]
        scores = []
        for transition_aoa_deg in reference_transition_aoa_deg:
            nearest_distance = min(abs(sample_aoa - transition_aoa_deg) for sample_aoa in sample_aoa_deg)
            alignment = max(
                0.0,
                1.0 - nearest_distance / self._config.regime_alignment_tolerance_deg,
            )
            scores.append(alignment)
        return sum(scores) / len(scores)

    @staticmethod
    def _build_summary(classification: TrendAdequacyClass, aggregate_score: float) -> str:
        """Build one short human-readable assessment summary."""
        return (
            f"LF/HF trend adequacy is {classification.value} "
            f"(aggregate_score={aggregate_score:.3f})."
        )

    @staticmethod
    def _build_rationale(
        *,
        classification: TrendAdequacyClass,
        rank_agreement_score: float,
        normalized_discrepancy_value: float,
        regime_alignment_score: float,
        reference_transition_count: int,
    ) -> list[str]:
        """Preserve transparent rationale for the adequacy classification."""
        rationale = [
            f"classified_as={classification.value}",
            f"rank_agreement_score={rank_agreement_score:.3f}",
            f"normalized_discrepancy={normalized_discrepancy_value:.3f}",
        ]
        if reference_transition_count == 0:
            rationale.append("no reference regime transitions provided; using neutral regime alignment")
        else:
            rationale.append(f"regime_alignment_score={regime_alignment_score:.3f}")
        return rationale


def augment_samples_for_coverage(
    existing_samples: Sequence[SamplePointT],
    candidate_samples: Sequence[SamplePointT],
    *,
    additional_sample_count: int,
    config: SampleAugmentationConfig | None = None,
) -> list[SamplePointT]:
    """Select additional samples that maximize coverage relative to existing samples."""
    if additional_sample_count <= 0:
        return []

    resolved_config = config or SampleAugmentationConfig()
    existing_list = list(existing_samples)
    unique_candidates = _filter_duplicate_candidates(
        existing_list,
        candidate_samples,
        duplicate_tolerance=resolved_config.duplicate_tolerance,
    )
    if not unique_candidates:
        return []

    all_points = [*existing_list, *unique_candidates]
    normalized_vectors = _normalized_coverage_vectors(all_points)
    existing_count = len(existing_list)
    selected_indices: list[int] = []
    remaining_indices = list(range(len(unique_candidates)))

    while remaining_indices and len(selected_indices) < additional_sample_count:
        best_local_index = max(
            remaining_indices,
            key=lambda candidate_index: (
                _minimum_distance_to_selected(
                    normalized_vectors[existing_count + candidate_index],
                    normalized_vectors,
                    occupied_indices=[*range(existing_count), *(existing_count + index for index in selected_indices)],
                ),
                -candidate_index,
            ),
        )
        selected_indices.append(best_local_index)
        remaining_indices.remove(best_local_index)

    return [unique_candidates[index] for index in selected_indices]


class CCFTracker:
    """Track weighted CCF snapshots while preserving component-level explainability."""

    def __init__(self, config: CCFTrackingConfig | None = None) -> None:
        self._config = config or CCFTrackingConfig()
        self._history: list[CCFTrackingSnapshot] = []

    @property
    def history(self) -> list[CCFTrackingSnapshot]:
        """Return the recorded CCF snapshots."""
        return list(self._history)

    def track(self, components: CCFComponents) -> CCFTrackingSnapshot:
        """Record one weighted CCF snapshot."""
        weighted_total = (
            components.hf_function * self._config.hf_function_weight
            + components.hf_gradient * self._config.hf_gradient_weight
            + components.lf_function * self._config.lf_function_weight
            + components.lf_gradient * self._config.lf_gradient_weight
        )
        total_weight = (
            self._config.hf_function_weight
            + self._config.hf_gradient_weight
            + self._config.lf_function_weight
            + self._config.lf_gradient_weight
        )
        normalized_total = weighted_total / total_weight if self._config.normalize_total and total_weight > 0.0 else weighted_total
        snapshot = CCFTrackingSnapshot(
            components=components,
            config=self._config,
            weighted_total=weighted_total,
            normalized_total=normalized_total,
        )
        self._history.append(snapshot)
        return snapshot


def _filter_duplicate_candidates(
    existing_samples: Sequence[SamplePointT],
    candidate_samples: Sequence[SamplePointT],
    *,
    duplicate_tolerance: float,
) -> list[SamplePointT]:
    """Skip candidates that are already represented by the existing sample set."""
    existing_vectors = [_coverage_vector(sample) for sample in existing_samples]
    filtered_candidates: list[SamplePointT] = []
    accepted_vectors: list[list[float]] = []
    for candidate in candidate_samples:
        candidate_vector = _coverage_vector(candidate)
        if any(_euclidean_distance(candidate_vector, vector) <= duplicate_tolerance for vector in existing_vectors):
            continue
        if any(_euclidean_distance(candidate_vector, vector) <= duplicate_tolerance for vector in accepted_vectors):
            continue
        filtered_candidates.append(candidate)
        accepted_vectors.append(candidate_vector)
    return filtered_candidates


def _normalized_coverage_vectors(points: Sequence[CorrectionPredictionPoint]) -> list[list[float]]:
    """Normalize coverage vectors across one combined existing + candidate sample set."""
    raw_vectors = [_coverage_vector(point) for point in points]
    if not raw_vectors:
        return []
    dimensions = len(raw_vectors[0])
    min_values = [min(vector[index] for vector in raw_vectors) for index in range(dimensions)]
    max_values = [max(vector[index] for vector in raw_vectors) for index in range(dimensions)]

    normalized_vectors: list[list[float]] = []
    for vector in raw_vectors:
        normalized_vectors.append(
            [
                (value - min_value) / (max_value - min_value) if max_value > min_value else 0.0
                for value, min_value, max_value in zip(vector, min_values, max_values, strict=True)
            ]
        )
    return normalized_vectors


def _coverage_vector(point: CorrectionPredictionPoint) -> list[float]:
    """Build a geometry-and-condition coverage vector for sample selection."""
    geometry = point.geometry
    condition = point.condition
    return [
        0.0 if geometry.geometry_kind.value == "airfoil_2d" else 1.0,
        float(geometry.chord_m),
        float(geometry.reference_span_m),
        float(geometry.reference_area_m2),
        float(geometry.max_thickness_ratio or 0.0),
        float(geometry.max_camber_ratio or 0.0),
        float(condition.aoa_deg),
        float(condition.mach),
        log10(max(float(condition.reynolds), 1.0)),
        float(condition.sideslip_deg),
        float(condition.ncrit),
    ]


def _minimum_distance_to_selected(
    candidate_vector: Sequence[float],
    all_vectors: Sequence[Sequence[float]],
    *,
    occupied_indices: Sequence[int],
) -> float:
    """Return the smallest distance between one candidate and the occupied set."""
    if not occupied_indices:
        return 0.0
    return min(
        _euclidean_distance(candidate_vector, all_vectors[index])
        for index in occupied_indices
    )


def _euclidean_distance(left: Sequence[float], right: Sequence[float]) -> float:
    """Return Euclidean distance between two same-length numeric vectors."""
    return sqrt(sum((left_value - right_value) ** 2 for left_value, right_value in zip(left, right, strict=True)))
