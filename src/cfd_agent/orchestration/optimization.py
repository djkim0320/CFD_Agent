"""Surrogate-centric optimization services for corrected-polar design search."""

from __future__ import annotations

from cfd_agent.domain import (
    ActiveCoefficientConstraint,
    AnalysisRequest,
    CoefficientName,
    CorrectedPolarCurve,
    OptimizationSense,
    SurrogateOptimizationCandidate,
    SurrogateOptimizationIteration,
    SurrogateOptimizationResult,
)


class SurrogateOptimizationService:
    """Optimize a deterministic objective on the corrected surrogate."""

    def optimize(
        self,
        *,
        request: AnalysisRequest,
        corrected_polar: CorrectedPolarCurve,
        iteration_index: int,
        previous_result: SurrogateOptimizationResult | None = None,
    ) -> SurrogateOptimizationResult:
        """Evaluate the corrected polar and append one optimization-history record."""
        optimization_spec = request.optimization
        if optimization_spec is None or not optimization_spec.objective_terms:
            return previous_result or SurrogateOptimizationResult()

        candidates = [
            self._build_candidate(
                point=point,
                request=request,
            )
            for point in corrected_polar.points
        ]
        ranked_candidates = sorted(
            candidates,
            key=lambda candidate: (
                not candidate.feasible,
                -candidate.objective_value,
                abs(candidate.aoa_deg),
                candidate.aoa_deg,
            ),
        )
        feasible_candidates = [candidate for candidate in ranked_candidates if candidate.feasible]
        incumbent = (
            feasible_candidates[0]
            if optimization_spec.require_feasible and feasible_candidates
            else ranked_candidates[0] if ranked_candidates else None
        )
        top_candidates = ranked_candidates[: optimization_spec.top_candidate_count]
        iteration = SurrogateOptimizationIteration(
            iteration_index=iteration_index,
            model_name=corrected_polar.model_name,
            evaluated_candidate_count=len(ranked_candidates),
            feasible_candidate_count=len(feasible_candidates),
            incumbent=incumbent,
            top_candidates=top_candidates,
            summary=self._build_summary(incumbent=incumbent, feasible_candidate_count=len(feasible_candidates)),
        )
        history = [*(previous_result.history if previous_result is not None else []), iteration]
        return SurrogateOptimizationResult(
            history=history,
            incumbent=incumbent,
        )

    def _build_candidate(
        self,
        *,
        point,
        request: AnalysisRequest,
    ) -> SurrogateOptimizationCandidate:
        """Evaluate one corrected polar point against objective and constraints."""
        objective_value = 0.0
        objective_breakdown: list[str] = []
        for term in request.optimization.objective_terms:
            coefficient_value = float(getattr(point.corrected_coefficients, term.coefficient.value))
            if term.sense == OptimizationSense.MAXIMIZE:
                contribution = term.weight * coefficient_value
                objective_breakdown.append(
                    f"maximize {term.coefficient.value} contributes {contribution:.6f}"
                )
            elif term.sense == OptimizationSense.MINIMIZE:
                contribution = -term.weight * coefficient_value
                objective_breakdown.append(
                    f"minimize {term.coefficient.value} contributes {contribution:.6f}"
                )
            else:
                contribution = -term.weight * abs(coefficient_value - float(term.target_value))
                objective_breakdown.append(
                    f"target {term.coefficient.value} contributes {contribution:.6f}"
                )
            objective_value += contribution

        violated_constraints = self._violated_constraints(
            point=point,
            constraints=request.verification_policy.active_constraints,
        )
        return SurrogateOptimizationCandidate(
            aoa_deg=point.condition.aoa_deg,
            coefficients=point.corrected_coefficients,
            uncertainty=point.uncertainty,
            objective_value=objective_value,
            feasible=not violated_constraints,
            violated_constraints=violated_constraints,
            objective_breakdown=objective_breakdown,
        )

    @staticmethod
    def _violated_constraints(
        *,
        point,
        constraints: list[ActiveCoefficientConstraint],
    ) -> list[str]:
        """Evaluate active constraints against one surrogate point."""
        violated: list[str] = []
        for constraint in constraints:
            if constraint.aoa_deg is not None and abs(point.condition.aoa_deg - constraint.aoa_deg) > constraint.tolerance:
                continue
            coefficient_value = float(getattr(point.corrected_coefficients, constraint.coefficient.value))
            if abs(coefficient_value - constraint.target_value) > constraint.tolerance:
                violated.append(
                    f"{constraint.coefficient.value} not within {constraint.tolerance:g} of {constraint.target_value:g}"
                )
        return violated

    @staticmethod
    def _build_summary(
        *,
        incumbent: SurrogateOptimizationCandidate | None,
        feasible_candidate_count: int,
    ) -> str:
        """Return a concise optimization summary."""
        if incumbent is None:
            return "No surrogate optimization candidates were available."
        if incumbent.feasible:
            return (
                f"Best feasible surrogate candidate at AoA {incumbent.aoa_deg:g} "
                f"with objective {incumbent.objective_value:.6f}."
            )
        return (
            f"No feasible surrogate candidates were found; best relaxed candidate is at "
            f"AoA {incumbent.aoa_deg:g} with objective {incumbent.objective_value:.6f} "
            f"across {feasible_candidate_count} feasible candidates."
        )

