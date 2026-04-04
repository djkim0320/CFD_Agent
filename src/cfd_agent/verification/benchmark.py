"""Holdout benchmark utilities for comparing LF, corrected, and HF results."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from cfd_agent.domain import (
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    CorrectedPolarCurve,
    ExperimentState,
    HFAnchorRequest,
    PolarCurve,
)
from cfd_agent.solvers import HighFidelitySolver


MODEL_CONFIG = ConfigDict(extra="forbid")


class HoldoutBenchmarkPoint(BaseModel):
    """One holdout comparison row across LF, corrected, and HF values."""

    model_config = MODEL_CONFIG

    aoa_deg: float
    hf: AerodynamicCoefficients
    lf: AerodynamicCoefficients
    corrected: AerodynamicCoefficients
    uncertainty: AerodynamicCoefficientUncertainty
    lf_abs_error: AerodynamicCoefficients
    corrected_abs_error: AerodynamicCoefficients


class HoldoutBenchmarkReport(BaseModel):
    """Aggregate holdout benchmark metrics and a human-readable markdown summary."""

    model_config = MODEL_CONFIG

    analysis_id: str
    holdout_aoa_deg: list[float] = Field(default_factory=list)
    training_anchor_aoa_deg: list[float] = Field(default_factory=list)
    evaluated_holdout_count: NonNegativeInt = 0
    baseline_rmse: AerodynamicCoefficients
    corrected_rmse: AerodynamicCoefficients
    corrected_beats_lf: bool
    markdown: str
    points: list[HoldoutBenchmarkPoint] = Field(default_factory=list)


class HoldoutBenchmarkService:
    """Evaluate HF holdouts against LF baseline and corrected predictions."""

    def __init__(self, hf_solver: HighFidelitySolver, pairing_tolerance_deg: float = 0.5) -> None:
        self._hf_solver = hf_solver
        self._pairing_tolerance_deg = pairing_tolerance_deg

    def evaluate(
        self,
        state: ExperimentState,
        *,
        holdout_aoa_deg: list[float],
    ) -> HoldoutBenchmarkReport:
        """Run HF holdout evaluations and compare LF and corrected errors."""
        if state.low_fidelity_polar is None:
            msg = "low_fidelity_polar is required for holdout benchmarking"
            raise ValueError(msg)
        if state.corrected_polar is None:
            msg = "corrected_polar is required for holdout benchmarking"
            raise ValueError(msg)

        unique_holdouts = sorted({round(value, 8) for value in holdout_aoa_deg})
        if not unique_holdouts:
            msg = "holdout_aoa_deg must contain at least one AoA value"
            raise ValueError(msg)

        training_anchor_aoa_deg = sorted(
            {round(result.anchor_request.condition.aoa_deg, 8) for result in state.high_fidelity_anchor_results}
        )
        overlapping = sorted(set(unique_holdouts) & set(training_anchor_aoa_deg))
        if overlapping:
            msg = f"holdout AoA values overlap training anchors: {overlapping}"
            raise ValueError(msg)

        anchor_requests = [
            HFAnchorRequest(
                analysis_id=state.analysis_id,
                condition=state.request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
                iteration_index=state.current_iteration + 1,
                selection_reason="holdout_benchmark",
            )
            for aoa_deg in unique_holdouts
        ]
        solver_result = self._hf_solver.run_anchor_points(
            f"{state.analysis_id}-benchmark",
            state.request,
            anchor_requests,
        )

        points: list[HoldoutBenchmarkPoint] = []
        for anchor_result in solver_result.anchor_results:
            if anchor_result.polar_point is None:
                continue
            aoa_deg = anchor_result.anchor_request.condition.aoa_deg
            lf_point = self._match_lf_point(state.low_fidelity_polar, aoa_deg)
            corrected_point = self._match_corrected_point(state.corrected_polar, aoa_deg)
            hf_coefficients = anchor_result.polar_point.coefficients
            lf_coefficients = lf_point.coefficients
            corrected_coefficients = corrected_point.corrected_coefficients
            points.append(
                HoldoutBenchmarkPoint(
                    aoa_deg=aoa_deg,
                    hf=hf_coefficients,
                    lf=lf_coefficients,
                    corrected=corrected_coefficients,
                    uncertainty=corrected_point.uncertainty,
                    lf_abs_error=self._absolute_error(hf_coefficients, lf_coefficients),
                    corrected_abs_error=self._absolute_error(hf_coefficients, corrected_coefficients),
                )
            )

        baseline_rmse = self._rmse(points, mode="lf")
        corrected_rmse = self._rmse(points, mode="corrected")
        corrected_beats_lf = (
            corrected_rmse.cl < baseline_rmse.cl
            and corrected_rmse.cd < baseline_rmse.cd
            and corrected_rmse.cm < baseline_rmse.cm
        )
        markdown = self._render_markdown(
            analysis_id=state.analysis_id,
            baseline_rmse=baseline_rmse,
            corrected_rmse=corrected_rmse,
            corrected_beats_lf=corrected_beats_lf,
            points=points,
        )
        return HoldoutBenchmarkReport(
            analysis_id=state.analysis_id,
            holdout_aoa_deg=unique_holdouts,
            training_anchor_aoa_deg=training_anchor_aoa_deg,
            evaluated_holdout_count=len(points),
            baseline_rmse=baseline_rmse,
            corrected_rmse=corrected_rmse,
            corrected_beats_lf=corrected_beats_lf,
            markdown=markdown,
            points=points,
        )

    @staticmethod
    def select_default_holdouts(state: ExperimentState, count: int = 3) -> list[float]:
        """Pick deterministic holdout AoA values from the remaining LF sweep grid."""
        if state.low_fidelity_polar is None:
            msg = "low_fidelity_polar is required to choose default holdouts"
            raise ValueError(msg)

        training_anchor_aoa_deg = {
            round(result.anchor_request.condition.aoa_deg, 8) for result in state.high_fidelity_anchor_results
        }
        candidate_aoa_deg = [
            round(point.condition.aoa_deg, 8)
            for point in state.low_fidelity_polar.points
            if round(point.condition.aoa_deg, 8) not in training_anchor_aoa_deg
        ]
        if not candidate_aoa_deg:
            msg = "no LF AoA values remain after excluding training anchors"
            raise ValueError(msg)

        if count >= len(candidate_aoa_deg):
            return candidate_aoa_deg

        selected: list[float] = []
        last_index = len(candidate_aoa_deg) - 1
        for slot in range(count):
            raw_index = round(slot * last_index / max(count - 1, 1))
            aoa_deg = candidate_aoa_deg[raw_index]
            if aoa_deg not in selected:
                selected.append(aoa_deg)
        for aoa_deg in candidate_aoa_deg:
            if len(selected) >= count:
                break
            if aoa_deg not in selected:
                selected.append(aoa_deg)
        return selected

    def _match_lf_point(self, polar: PolarCurve, aoa_deg: float):
        """Return the LF point nearest the requested AoA."""
        return self._nearest_by_aoa(
            polar.points,
            aoa_deg=aoa_deg,
            point_aoa=lambda point: point.condition.aoa_deg,
        )

    def _match_corrected_point(self, polar: CorrectedPolarCurve, aoa_deg: float):
        """Return the corrected point nearest the requested AoA."""
        return self._nearest_by_aoa(
            polar.points,
            aoa_deg=aoa_deg,
            point_aoa=lambda point: point.condition.aoa_deg,
        )

    def _nearest_by_aoa(self, points, *, aoa_deg: float, point_aoa):
        """Return the nearest point, enforcing a configured AoA pairing tolerance."""
        if not points:
            msg = "points must not be empty"
            raise ValueError(msg)
        nearest = min(points, key=lambda point: abs(point_aoa(point) - aoa_deg))
        if abs(point_aoa(nearest) - aoa_deg) > self._pairing_tolerance_deg:
            msg = f"no prediction available within {self._pairing_tolerance_deg} deg of AoA {aoa_deg}"
            raise ValueError(msg)
        return nearest

    @staticmethod
    def _absolute_error(
        reference: AerodynamicCoefficients,
        prediction: AerodynamicCoefficients,
    ) -> AerodynamicCoefficients:
        """Return componentwise absolute error."""
        return AerodynamicCoefficients(
            cl=abs(reference.cl - prediction.cl),
            cd=abs(reference.cd - prediction.cd),
            cm=abs(reference.cm - prediction.cm),
        )

    @staticmethod
    def _rmse(points: list[HoldoutBenchmarkPoint], *, mode: str) -> AerodynamicCoefficients:
        """Compute RMSE across the requested comparison mode."""
        if not points:
            return AerodynamicCoefficients(cl=0.0, cd=0.0, cm=0.0)
        if mode == "lf":
            errors = [point.lf_abs_error for point in points]
        else:
            errors = [point.corrected_abs_error for point in points]
        return AerodynamicCoefficients(
            cl=math.sqrt(sum(error.cl ** 2 for error in errors) / len(errors)),
            cd=math.sqrt(sum(error.cd ** 2 for error in errors) / len(errors)),
            cm=math.sqrt(sum(error.cm ** 2 for error in errors) / len(errors)),
        )

    @staticmethod
    def _render_markdown(
        *,
        analysis_id: str,
        baseline_rmse: AerodynamicCoefficients,
        corrected_rmse: AerodynamicCoefficients,
        corrected_beats_lf: bool,
        points: list[HoldoutBenchmarkPoint],
    ) -> str:
        """Render a compact markdown benchmark report."""
        outcome = "Corrected polar improved on LF for all coefficients." if corrected_beats_lf else (
            "Corrected polar did not beat LF on every coefficient."
        )
        lines = [
            f"# Holdout Benchmark for {analysis_id}",
            "",
            outcome,
            "",
            "## RMSE",
            "",
            "| Model | CL | CD | CM |",
            "| --- | ---: | ---: | ---: |",
            (
                f"| LF baseline | {baseline_rmse.cl:.5f} | {baseline_rmse.cd:.5f} | "
                f"{baseline_rmse.cm:.5f} |"
            ),
            (
                f"| Corrected | {corrected_rmse.cl:.5f} | {corrected_rmse.cd:.5f} | "
                f"{corrected_rmse.cm:.5f} |"
            ),
            "",
            "## Holdout Points",
            "",
            "| AoA (deg) | HF CL | LF err CL | Corr err CL | HF CD | LF err CD | Corr err CD | HF CM | LF err CM | Corr err CM |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for point in points:
            lines.append(
                (
                    f"| {point.aoa_deg:.2f} | {point.hf.cl:.5f} | {point.lf_abs_error.cl:.5f} | "
                    f"{point.corrected_abs_error.cl:.5f} | {point.hf.cd:.5f} | "
                    f"{point.lf_abs_error.cd:.5f} | {point.corrected_abs_error.cd:.5f} | "
                    f"{point.hf.cm:.5f} | {point.lf_abs_error.cm:.5f} | "
                    f"{point.corrected_abs_error.cm:.5f} |"
                )
            )
        return "\n".join(lines)
