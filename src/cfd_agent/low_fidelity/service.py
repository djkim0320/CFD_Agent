"""Low-fidelity sweep service and derivative-based regime analysis."""

from __future__ import annotations

from statistics import median

from cfd_agent.domain import AnalysisRequest, PolarPoint
from cfd_agent.low_fidelity.models import (
    LowFidelityCandidatePoint,
    LowFidelityFeaturePoint,
    LowFidelityRegimeLabel,
    LowFidelityRegimeSummary,
    LowFidelitySweepResult,
    RegimeDetectionConfig,
)
from cfd_agent.solvers.base import LowFidelitySolver


class LowFidelitySweepService:
    """Runs a full LF sweep and annotates usable aerodynamic regimes."""

    def __init__(
        self,
        solver: LowFidelitySolver,
        detection_config: RegimeDetectionConfig | None = None,
    ) -> None:
        self._solver = solver
        self._detection_config = detection_config or RegimeDetectionConfig()

    def run(self, analysis_id: str, request: AnalysisRequest) -> LowFidelitySweepResult:
        """Execute the LF sweep end to end and derive regime annotations."""
        requested_aoa_deg = request.aoa_sweep.values()
        solver_result = self._solver.run_sweep(analysis_id, request)
        self._validate_requested_grid(requested_aoa_deg, solver_result.requested_aoa_deg)

        raw_points = sorted(
            solver_result.polar_curve.points,
            key=lambda point: point.condition.aoa_deg,
        )
        feature_points, candidate_pool, regime_summary = self._build_feature_points(
            request=request,
            raw_points=raw_points,
        )

        return LowFidelitySweepResult(
            analysis_id=analysis_id,
            requested_aoa_deg=requested_aoa_deg,
            raw_solver_result=solver_result,
            raw_polar_curve=solver_result.polar_curve,
            feature_points=feature_points,
            candidate_pool=candidate_pool,
            regime_summary=regime_summary,
            detection_config=self._detection_config,
        )

    @staticmethod
    def _validate_requested_grid(requested_aoa_deg: list[float], returned_aoa_deg: list[float]) -> None:
        """Ensure the solver returned the full requested AoA grid."""
        requested = [round(value, 8) for value in requested_aoa_deg]
        returned = [round(value, 8) for value in returned_aoa_deg]
        if requested != returned:
            msg = "LF solver output AoA grid does not match the requested sweep"
            raise ValueError(msg)

    def _build_feature_points(
        self,
        *,
        request: AnalysisRequest,
        raw_points: list[PolarPoint],
    ) -> tuple[list[LowFidelityFeaturePoint], list[LowFidelityCandidatePoint], LowFidelityRegimeSummary]:
        """Compute derivative features and regime annotations for the raw sweep."""
        aoa_deg = [point.condition.aoa_deg for point in raw_points]
        cl_values = [point.coefficients.cl for point in raw_points]
        cd_values = [point.coefficients.cd for point in raw_points]
        cm_values = [point.coefficients.cm for point in raw_points]

        dcl_daoa = self._first_derivative(aoa_deg, cl_values)
        d2cl_daoa2 = self._second_derivative(aoa_deg, cl_values)
        dcd_daoa = self._first_derivative(aoa_deg, cd_values)
        d2cd_daoa2 = self._second_derivative(aoa_deg, cd_values)
        dcm_daoa = self._first_derivative(aoa_deg, cm_values)
        d2cm_daoa2 = self._second_derivative(aoa_deg, cm_values)

        reference_indices = self._select_reference_indices(
            aoa_deg=aoa_deg,
            reference_center_aoa_deg=request.operating_point.aoa_deg,
        )
        reference_cl_slope = max(
            float(median(dcl_daoa[index] for index in reference_indices)),
            1e-6,
        )

        slope_deviation_ratio = [
            abs(value - reference_cl_slope) / reference_cl_slope for value in dcl_daoa
        ]

        linear_mask = [
            deviation <= self._detection_config.linear_slope_deviation_ratio_limit
            and abs(curvature) <= self._detection_config.linear_curvature_limit
            for deviation, curvature in zip(slope_deviation_ratio, d2cl_daoa2, strict=True)
        ]
        linear_start_index, linear_end_index = self._select_linear_region(
            aoa_deg=aoa_deg,
            linear_mask=linear_mask,
            reference_center_aoa_deg=request.operating_point.aoa_deg,
            fallback_indices=reference_indices,
        )

        nonlinear_candidate_indices = self._collect_nonlinear_candidates(
            aoa_deg=aoa_deg,
            slope_deviation_ratio=slope_deviation_ratio,
            d2cl_daoa2=d2cl_daoa2,
            linear_start_index=linear_start_index,
            linear_end_index=linear_end_index,
        )
        stall_candidate_indices = self._collect_stall_candidates(
            aoa_deg=aoa_deg,
            dcl_daoa=dcl_daoa,
            d2cl_daoa2=d2cl_daoa2,
            dcd_daoa=dcd_daoa,
            d2cd_daoa2=d2cd_daoa2,
            reference_cl_slope=reference_cl_slope,
            linear_start_index=linear_start_index,
            linear_end_index=linear_end_index,
        )

        filtered_nonlinear_candidates = self._enforce_candidate_spacing(
            aoa_deg=aoa_deg,
            candidate_indices=nonlinear_candidate_indices,
        )
        filtered_stall_candidates = self._enforce_candidate_spacing(
            aoa_deg=aoa_deg,
            candidate_indices=stall_candidate_indices,
        )

        feature_points: list[LowFidelityFeaturePoint] = []
        for index, raw_point in enumerate(raw_points):
            in_linear_region = linear_start_index <= index <= linear_end_index
            is_stall_candidate = index in filtered_stall_candidates
            is_nonlinear_candidate = index in filtered_nonlinear_candidates

            if in_linear_region:
                label = LowFidelityRegimeLabel.LINEAR
            elif is_stall_candidate:
                label = LowFidelityRegimeLabel.STALL_CANDIDATE
            elif is_nonlinear_candidate:
                label = LowFidelityRegimeLabel.NONLINEAR
            else:
                label = LowFidelityRegimeLabel.OFF_DESIGN

            feature_points.append(
                LowFidelityFeaturePoint(
                    raw_point=raw_point,
                    dcl_daoa=dcl_daoa[index],
                    d2cl_daoa2=d2cl_daoa2[index],
                    dcd_daoa=dcd_daoa[index],
                    d2cd_daoa2=d2cd_daoa2[index],
                    dcm_daoa=dcm_daoa[index],
                    d2cm_daoa2=d2cm_daoa2[index],
                    cl_slope_deviation_ratio=slope_deviation_ratio[index],
                    regime_label=label,
                    is_linear_region=in_linear_region,
                    is_nonlinear_candidate=is_nonlinear_candidate,
                    is_stall_candidate=is_stall_candidate,
                )
            )

        nonlinear_candidates_aoa_deg = [aoa_deg[index] for index in filtered_nonlinear_candidates]
        stall_candidates_aoa_deg = [aoa_deg[index] for index in filtered_stall_candidates]
        candidate_pool, nonlinear_region_aoa_deg, near_stall_region_aoa_deg = self._build_candidate_pool(
            aoa_deg=aoa_deg,
            feature_points=feature_points,
            filtered_nonlinear_candidates=filtered_nonlinear_candidates,
            filtered_stall_candidates=filtered_stall_candidates,
            linear_start_index=linear_start_index,
            linear_end_index=linear_end_index,
        )
        candidate_pool_aoa_deg = [candidate.aoa_deg for candidate in candidate_pool]
        anchor_seed_candidates_aoa_deg = sorted(
            {
                round(value, 8)
                for value in [*nonlinear_candidates_aoa_deg, *stall_candidates_aoa_deg, *candidate_pool_aoa_deg]
            }
        )

        regime_summary = LowFidelityRegimeSummary(
            reference_cl_slope_per_deg=reference_cl_slope,
            linear_region_start_aoa_deg=aoa_deg[linear_start_index],
            linear_region_end_aoa_deg=aoa_deg[linear_end_index],
            nonlinear_onset_candidates_aoa_deg=nonlinear_candidates_aoa_deg,
            nonlinear_region_aoa_deg=nonlinear_region_aoa_deg,
            stall_onset_candidates_aoa_deg=stall_candidates_aoa_deg,
            near_stall_region_aoa_deg=near_stall_region_aoa_deg,
            anchor_seed_candidates_aoa_deg=anchor_seed_candidates_aoa_deg,
            candidate_pool_aoa_deg=candidate_pool_aoa_deg,
            positive_nonlinear_onset_aoa_deg=self._nearest_positive_candidate(
                candidates_aoa_deg=nonlinear_candidates_aoa_deg,
                threshold_aoa_deg=aoa_deg[linear_end_index],
            ),
            negative_nonlinear_onset_aoa_deg=self._nearest_negative_candidate(
                candidates_aoa_deg=nonlinear_candidates_aoa_deg,
                threshold_aoa_deg=aoa_deg[linear_start_index],
            ),
            positive_stall_onset_aoa_deg=self._nearest_positive_candidate(
                candidates_aoa_deg=stall_candidates_aoa_deg,
                threshold_aoa_deg=aoa_deg[linear_end_index],
            ),
            negative_stall_onset_aoa_deg=self._nearest_negative_candidate(
                candidates_aoa_deg=stall_candidates_aoa_deg,
                threshold_aoa_deg=aoa_deg[linear_start_index],
            ),
        )

        return feature_points, candidate_pool, regime_summary

    def _build_candidate_pool(
        self,
        *,
        aoa_deg: list[float],
        feature_points: list[LowFidelityFeaturePoint],
        filtered_nonlinear_candidates: list[int],
        filtered_stall_candidates: list[int],
        linear_start_index: int,
        linear_end_index: int,
    ) -> tuple[list[LowFidelityCandidatePoint], list[float], list[float]]:
        """Build a reusable LF candidate pool for downstream fidelity scoring."""
        candidate_reasons_by_index: dict[int, list[str]] = {}
        nonlinear_region_indices: set[int] = set()
        near_stall_region_indices: set[int] = set()

        def add_reason(index: int, reason: str) -> None:
            if not 0 <= index < len(feature_points):
                return
            reasons = candidate_reasons_by_index.setdefault(index, [])
            if reason not in reasons:
                reasons.append(reason)

        if self._detection_config.include_linear_region_boundary_candidates:
            add_reason(linear_start_index, "linear_region_boundary")
            add_reason(linear_end_index, "linear_region_boundary")

        for index in filtered_nonlinear_candidates:
            add_reason(index, "nonlinear_onset_candidate")
            nonlinear_region_indices.add(index)
            for neighbor_index in self._neighbor_indices(index=index, item_count=len(feature_points)):
                if linear_start_index <= neighbor_index <= linear_end_index:
                    continue
                nonlinear_region_indices.add(neighbor_index)
                add_reason(neighbor_index, "nonlinear_region")

        for index in filtered_stall_candidates:
            add_reason(index, "stall_onset_candidate")
            near_stall_region_indices.add(index)
            for neighbor_index in self._neighbor_indices(index=index, item_count=len(feature_points)):
                near_stall_region_indices.add(neighbor_index)
                add_reason(neighbor_index, "near_stall_region")

        candidate_pool = [
            LowFidelityCandidatePoint(
                feature_point=feature_points[index],
                lf_priority_hint=self._candidate_priority_hint(candidate_reasons_by_index[index]),
                reasons=candidate_reasons_by_index[index],
            )
            for index in sorted(candidate_reasons_by_index)
        ]
        nonlinear_region_aoa_deg = [aoa_deg[index] for index in sorted(nonlinear_region_indices)]
        near_stall_region_aoa_deg = [aoa_deg[index] for index in sorted(near_stall_region_indices)]
        return candidate_pool, nonlinear_region_aoa_deg, near_stall_region_aoa_deg

    def _neighbor_indices(self, *, index: int, item_count: int) -> list[int]:
        """Return nearby indices used to expand transition regions into candidate pools."""
        neighbors: list[int] = []
        for offset in range(
            -self._detection_config.transition_region_neighbor_count_each_side,
            self._detection_config.transition_region_neighbor_count_each_side + 1,
        ):
            if offset == 0:
                continue
            neighbor_index = index + offset
            if 0 <= neighbor_index < item_count:
                neighbors.append(neighbor_index)
        return neighbors

    @staticmethod
    def _candidate_priority_hint(reasons: list[str]) -> float:
        """Return an LF-only priority hint for downstream DFI-style ranking."""
        priority_by_reason = {
            "stall_onset_candidate": 1.0,
            "near_stall_region": 0.85,
            "nonlinear_onset_candidate": 0.75,
            "nonlinear_region": 0.6,
            "linear_region_boundary": 0.35,
        }
        return max((priority_by_reason.get(reason, 0.1) for reason in reasons), default=0.0)

    def _select_reference_indices(
        self,
        *,
        aoa_deg: list[float],
        reference_center_aoa_deg: float,
    ) -> list[int]:
        """Choose AoA indices used to estimate the local linear CL slope."""
        indices = [
            index
            for index, aoa_value in enumerate(aoa_deg)
            if abs(aoa_value - reference_center_aoa_deg)
            <= self._detection_config.reference_window_half_width_deg
        ]
        if len(indices) >= self._detection_config.minimum_reference_points:
            return indices

        count = min(self._detection_config.minimum_reference_points, len(aoa_deg))
        nearest = sorted(
            range(len(aoa_deg)),
            key=lambda index: (abs(aoa_deg[index] - reference_center_aoa_deg), aoa_deg[index]),
        )[:count]
        return sorted(nearest)

    def _select_linear_region(
        self,
        *,
        aoa_deg: list[float],
        linear_mask: list[bool],
        reference_center_aoa_deg: float,
        fallback_indices: list[int],
    ) -> tuple[int, int]:
        """Return the contiguous linear region nearest the reference center AoA."""
        center_index = min(
            range(len(aoa_deg)),
            key=lambda index: abs(aoa_deg[index] - reference_center_aoa_deg),
        )

        if not linear_mask[center_index]:
            candidate_indices = [index for index, is_linear in enumerate(linear_mask) if is_linear]
            if candidate_indices:
                center_index = min(candidate_indices, key=lambda index: abs(index - center_index))
            else:
                return min(fallback_indices), max(fallback_indices)

        left_index = center_index
        right_index = center_index
        while left_index - 1 >= 0 and linear_mask[left_index - 1]:
            left_index -= 1
        while right_index + 1 < len(linear_mask) and linear_mask[right_index + 1]:
            right_index += 1

        return left_index, right_index

    def _collect_nonlinear_candidates(
        self,
        *,
        aoa_deg: list[float],
        slope_deviation_ratio: list[float],
        d2cl_daoa2: list[float],
        linear_start_index: int,
        linear_end_index: int,
    ) -> list[int]:
        """Find points that are likely entering a nonlinear lift regime."""
        candidate_indices: list[int] = []
        for index, aoa_value in enumerate(aoa_deg):
            if linear_start_index <= index <= linear_end_index:
                continue
            if (
                slope_deviation_ratio[index] >= self._detection_config.nonlinear_slope_deviation_ratio_limit
                or abs(d2cl_daoa2[index]) >= self._detection_config.nonlinear_curvature_limit
            ):
                candidate_indices.append(index)
        return candidate_indices

    def _collect_stall_candidates(
        self,
        *,
        aoa_deg: list[float],
        dcl_daoa: list[float],
        d2cl_daoa2: list[float],
        dcd_daoa: list[float],
        d2cd_daoa2: list[float],
        reference_cl_slope: float,
        linear_start_index: int,
        linear_end_index: int,
    ) -> list[int]:
        """Find points that are plausible stall-onset candidates."""
        candidate_indices: list[int] = []
        for index, _ in enumerate(aoa_deg):
            if linear_start_index <= index <= linear_end_index:
                continue

            slope_ratio = abs(dcl_daoa[index]) / max(reference_cl_slope, 1e-6)
            drag_rise = abs(dcd_daoa[index]) >= self._detection_config.stall_drag_slope_limit
            curvature_trigger = (
                abs(d2cl_daoa2[index]) >= self._detection_config.stall_curvature_limit
                or abs(d2cd_daoa2[index]) >= self._detection_config.stall_curvature_limit
            )

            if slope_ratio <= self._detection_config.stall_slope_ratio_limit and (
                drag_rise or curvature_trigger
            ):
                candidate_indices.append(index)

        return candidate_indices

    def _enforce_candidate_spacing(
        self,
        *,
        aoa_deg: list[float],
        candidate_indices: list[int],
    ) -> list[int]:
        """Deduplicate nearby candidate points while preserving sweep order."""
        filtered: list[int] = []
        last_aoa_deg: float | None = None
        for index in candidate_indices:
            aoa_value = aoa_deg[index]
            if last_aoa_deg is None or abs(aoa_value - last_aoa_deg) >= self._detection_config.min_candidate_separation_deg:
                filtered.append(index)
                last_aoa_deg = aoa_value
        return filtered

    @staticmethod
    def _nearest_positive_candidate(
        *,
        candidates_aoa_deg: list[float],
        threshold_aoa_deg: float,
    ) -> float | None:
        """Return the first candidate above the positive linear-region bound."""
        positives = [value for value in candidates_aoa_deg if value > threshold_aoa_deg]
        return min(positives) if positives else None

    @staticmethod
    def _nearest_negative_candidate(
        *,
        candidates_aoa_deg: list[float],
        threshold_aoa_deg: float,
    ) -> float | None:
        """Return the candidate nearest the negative linear-region bound."""
        negatives = [value for value in candidates_aoa_deg if value < threshold_aoa_deg]
        return max(negatives) if negatives else None

    @staticmethod
    def _first_derivative(x_values: list[float], y_values: list[float]) -> list[float]:
        """Compute first derivatives using central differences on the AoA grid."""
        if len(x_values) != len(y_values):
            msg = "x_values and y_values must have the same length"
            raise ValueError(msg)
        if len(x_values) == 1:
            return [0.0]

        derivatives: list[float] = []
        last_index = len(x_values) - 1
        for index in range(len(x_values)):
            if index == 0:
                delta_x = x_values[1] - x_values[0]
                derivatives.append((y_values[1] - y_values[0]) / delta_x)
            elif index == last_index:
                delta_x = x_values[last_index] - x_values[last_index - 1]
                derivatives.append((y_values[last_index] - y_values[last_index - 1]) / delta_x)
            else:
                delta_x = x_values[index + 1] - x_values[index - 1]
                derivatives.append((y_values[index + 1] - y_values[index - 1]) / delta_x)
        return derivatives

    @staticmethod
    def _second_derivative(x_values: list[float], y_values: list[float]) -> list[float]:
        """Compute second derivatives on a potentially nonuniform AoA grid."""
        if len(x_values) != len(y_values):
            msg = "x_values and y_values must have the same length"
            raise ValueError(msg)
        if len(x_values) < 3:
            return [0.0 for _ in x_values]

        second_derivatives = [0.0 for _ in x_values]
        for index in range(1, len(x_values) - 1):
            delta_x_backward = x_values[index] - x_values[index - 1]
            delta_x_forward = x_values[index + 1] - x_values[index]
            backward_slope = (y_values[index] - y_values[index - 1]) / delta_x_backward
            forward_slope = (y_values[index + 1] - y_values[index]) / delta_x_forward
            second_derivatives[index] = 2.0 * (forward_slope - backward_slope) / (
                delta_x_forward + delta_x_backward
            )

        second_derivatives[0] = second_derivatives[1]
        second_derivatives[-1] = second_derivatives[-2]
        return second_derivatives
