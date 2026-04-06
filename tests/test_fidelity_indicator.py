"""Focused tests for fidelity-indicator scoring and ranking behavior."""

from __future__ import annotations

import unittest

from cfd_agent.domain import (
    ActiveCoefficientConstraint,
    AdaptiveRefinementPolicy,
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    CoefficientName,
    CoefficientThresholds,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    SolverSpec,
    VerificationThresholds,
)
from cfd_agent.fusion import CorrectionModelService
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.verification import (
    CandidatePoint,
    DynamicFidelityIndicatorService,
    FidelityIndicatorService,
)
from cfd_agent.domain import AerodynamicCoefficientUncertainty, AerodynamicCoefficients


def make_request(*, verification_policy: VerificationThresholds | None = None) -> AnalysisRequest:
    """Create a representative request for fidelity-indicator tests."""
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
) -> list[HFAnchorRequest]:
    """Create deterministic HF anchor requests for training data."""
    return [
        HFAnchorRequest(
            analysis_id=analysis_id,
            condition=request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
            selection_reason="training_anchor",
            iteration_index=0,
        )
        for aoa_deg in aoa_values
    ]


class FidelityIndicatorServiceTests(unittest.TestCase):
    """Lock down DFI-style ranking behavior and rationale preservation."""

    def test_uncertainty_driven_ranking_is_reproducible(self) -> None:
        """Higher predictive uncertainty should rank ahead when that weight dominates."""
        policy = AdaptiveRefinementPolicy(
            proposal_count=2,
            min_spacing_deg=0.25,
            uncertainty_weight=1.0,
            discrepancy_weight=0.0,
            regime_transition_weight=0.0,
            constraint_weight=0.0,
            evaluation_cost_weight=0.0,
        )
        candidates = [
            CandidatePoint(
                condition=FlightCondition(aoa_deg=2.0, mach=0.12, reynolds=1_200_000.0),
                predictive_uncertainty=AerodynamicCoefficientUncertainty(cl_std=0.18, cd_std=0.03, cm_std=0.08),
                estimated_discrepancy=AerodynamicCoefficients(cl=0.0, cd=0.0, cm=0.0),
            ),
            CandidatePoint(
                condition=FlightCondition(aoa_deg=4.0, mach=0.12, reynolds=1_200_000.0),
                predictive_uncertainty=AerodynamicCoefficientUncertainty(cl_std=0.09, cd_std=0.015, cm_std=0.04),
                estimated_discrepancy=AerodynamicCoefficients(cl=0.0, cd=0.0, cm=0.0),
            ),
            CandidatePoint(
                condition=FlightCondition(aoa_deg=6.0, mach=0.12, reynolds=1_200_000.0),
                predictive_uncertainty=AerodynamicCoefficientUncertainty(cl_std=0.04, cd_std=0.008, cm_std=0.02),
                estimated_discrepancy=AerodynamicCoefficients(cl=0.0, cd=0.0, cm=0.0),
            ),
        ]

        service = FidelityIndicatorService()
        first_pass = service.rank_candidates(
            candidates=candidates,
            policy=policy,
            uncertainty_thresholds=CoefficientThresholds(cl=0.1, cd=0.02, cm=0.05),
            discrepancy_thresholds=CoefficientThresholds(cl=0.05, cd=0.01, cm=0.02),
        )
        second_pass = service.rank_candidates(
            candidates=candidates,
            policy=policy,
            uncertainty_thresholds=CoefficientThresholds(cl=0.1, cd=0.02, cm=0.05),
            discrepancy_thresholds=CoefficientThresholds(cl=0.05, cd=0.01, cm=0.02),
        )

        self.assertEqual(
            [decision.candidate.condition.aoa_deg for decision in first_pass],
            [2.0, 4.0, 6.0],
        )
        self.assertEqual(
            [decision.candidate.condition.aoa_deg for decision in second_pass],
            [decision.candidate.condition.aoa_deg for decision in first_pass],
        )
        self.assertTrue(first_pass[0].selected)
        self.assertIn("predictive uncertainty", first_pass[0].rationale_summary)

    def test_constraint_driven_selection_preserves_rationale(self) -> None:
        """Dynamic scoring should surface constraint-driven choices with rationale."""
        analysis_id = "analysis-fidelity-constraint"
        base_request = make_request(
            verification_policy=VerificationThresholds(
                adaptive_refinement=AdaptiveRefinementPolicy(
                    proposal_count=2,
                    min_spacing_deg=1.0,
                    uncertainty_weight=0.0,
                    discrepancy_weight=0.0,
                    regime_transition_weight=0.0,
                    constraint_weight=1.0,
                    evaluation_cost_weight=0.0,
                )
            )
        )
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, base_request)
        hf_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=base_request,
            anchor_requests=build_anchor_requests(
                base_request,
                analysis_id,
                aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
            ),
        )
        _, corrected_polar = CorrectionModelService().fit_and_predict(
            request=base_request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=hf_result.anchor_results,
        )
        target_point = next(point for point in corrected_polar.points if point.condition.aoa_deg == 10.0)
        constrained_request = base_request.model_copy(
            update={
                "verification_policy": base_request.verification_policy.model_copy(
                    update={
                        "active_constraints": [
                            ActiveCoefficientConstraint(
                                coefficient=CoefficientName.CL,
                                target_value=target_point.corrected_coefficients.cl,
                                aoa_deg=10.0,
                                tolerance=1.5,
                            )
                        ]
                    }
                )
            }
        )

        decisions = DynamicFidelityIndicatorService().rank_candidates(
            request=constrained_request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            occupied_aoa_deg=[result.anchor_request.condition.aoa_deg for result in hf_result.anchor_results],
        )

        selected = [decision for decision in decisions if decision.selected]
        self.assertGreater(len(selected), 0)
        self.assertEqual(selected[0].candidate.condition.aoa_deg, 10.0)
        self.assertGreater(selected[0].constraint_proximity_score, 0.0)
        self.assertIn("active design constraint", selected[0].rationale_summary)


if __name__ == "__main__":
    unittest.main()
