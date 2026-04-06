"""Focused tests for the unified DFI policy layer."""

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
    BoundaryDFIConfig,
    CandidatePoint,
    DFIIndicatorName,
    DiscrepancyDFIConfig,
    DynamicFidelityIndicatorConfig,
    DynamicFidelityIndicatorService,
    FidelityIndicatorRouter,
)
from cfd_agent.domain import AerodynamicCoefficientUncertainty, AerodynamicCoefficients


def make_request(*, verification_policy: VerificationThresholds | None = None) -> AnalysisRequest:
    """Create a representative request for DFI tests."""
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
    """Lock down collocated-vs-noncollocated DFI routing and threshold gating."""

    def test_collocated_candidates_use_d_dfi_path(self) -> None:
        """Dynamic DFI should route to D-DFI when collocated discrepancy support exists."""
        analysis_id = "analysis-fidelity-collocated"
        request = make_request(
            verification_policy=VerificationThresholds(
                adaptive_refinement=AdaptiveRefinementPolicy(
                    proposal_count=3,
                    min_spacing_deg=1.0,
                    uncertainty_weight=0.5,
                    discrepancy_weight=1.0,
                    regime_transition_weight=0.25,
                    constraint_weight=0.0,
                    evaluation_cost_weight=0.0,
                ),
                active_constraints=[
                    ActiveCoefficientConstraint(
                        coefficient=CoefficientName.CL,
                        target_value=0.8,
                        aoa_deg=8.0,
                        tolerance=2.0,
                    )
                ],
            )
        )
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        hf_result = MockHighFidelitySolver().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=build_anchor_requests(
                request,
                analysis_id,
                aoa_values=[-6.0, -2.0, 0.0, 4.0, 8.0, 11.0, 13.0, 15.0, 18.0],
            ),
        )
        _, corrected_polar = CorrectionModelService().fit_and_predict(
            request=request,
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
            high_fidelity_anchor_results=hf_result.anchor_results,
        )

        decisions = DynamicFidelityIndicatorService().rank_candidates(
            request=request,
            low_fidelity_result=low_fidelity_result,
            corrected_polar=corrected_polar,
            high_fidelity_anchor_results=hf_result.anchor_results,
            occupied_aoa_deg=[],
        )

        self.assertGreater(len(decisions), 0)
        self.assertTrue(all(decision.indicator_name == DFIIndicatorName.D_DFI for decision in decisions))
        self.assertTrue(all(decision.candidate.collocated_discrepancy_sample_count > 0 for decision in decisions))
        self.assertTrue(any(decision.selected for decision in decisions))
        self.assertTrue(any("D-DFI" in decision.rationale_summary for decision in decisions))

    def test_non_collocated_candidates_use_b_dfi_path(self) -> None:
        """The router should fall back to B-DFI when collocated discrepancy support is absent."""
        router = FidelityIndicatorRouter()
        policy = AdaptiveRefinementPolicy(
            proposal_count=1,
            min_spacing_deg=0.25,
            uncertainty_weight=1.0,
            discrepancy_weight=0.25,
            regime_transition_weight=0.0,
            constraint_weight=0.0,
            evaluation_cost_weight=0.0,
        )
        decision = router.rank_candidates(
            candidates=[
                CandidatePoint(
                    condition=FlightCondition(aoa_deg=6.0, mach=0.12, reynolds=1_200_000.0),
                    predictive_uncertainty=AerodynamicCoefficientUncertainty(
                        cl_std=0.18,
                        cd_std=0.03,
                        cm_std=0.08,
                    ),
                    estimated_discrepancy=AerodynamicCoefficients(cl=0.08, cd=0.012, cm=0.03),
                    discrepancy_uncertainty=AerodynamicCoefficientUncertainty(
                        cl_std=0.05,
                        cd_std=0.01,
                        cm_std=0.02,
                    ),
                    collocated_discrepancy_sample_count=0,
                    rationale_inputs=["outside the linear lift regime"],
                )
            ],
            policy=policy,
            uncertainty_thresholds=CoefficientThresholds(cl=0.1, cd=0.02, cm=0.05),
            discrepancy_thresholds=CoefficientThresholds(cl=0.05, cd=0.01, cm=0.02),
        )[0]

        self.assertEqual(decision.indicator_name, DFIIndicatorName.B_DFI)
        self.assertTrue(decision.meets_indicator_threshold)
        self.assertTrue(decision.selected)
        self.assertIn("B-DFI", decision.rationale_summary)

    def test_indicator_probability_threshold_controls_hf_selection(self) -> None:
        """Only candidates above the indicator probability threshold should be selected."""
        router = FidelityIndicatorRouter()
        policy = AdaptiveRefinementPolicy(
            proposal_count=2,
            min_spacing_deg=0.25,
            uncertainty_weight=0.0,
            discrepancy_weight=1.0,
            regime_transition_weight=0.0,
            constraint_weight=0.0,
            evaluation_cost_weight=0.0,
        )
        decisions = router.rank_candidates(
            candidates=[
                CandidatePoint(
                    condition=FlightCondition(aoa_deg=8.0, mach=0.12, reynolds=1_200_000.0),
                    estimated_discrepancy=AerodynamicCoefficients(cl=0.20, cd=0.03, cm=0.08),
                    discrepancy_uncertainty=AerodynamicCoefficientUncertainty(
                        cl_std=0.02,
                        cd_std=0.003,
                        cm_std=0.01,
                    ),
                    predictive_uncertainty=AerodynamicCoefficientUncertainty(
                        cl_std=0.02,
                        cd_std=0.003,
                        cm_std=0.01,
                    ),
                    collocated_discrepancy_sample_count=4,
                ),
                CandidatePoint(
                    condition=FlightCondition(aoa_deg=10.0, mach=0.12, reynolds=1_200_000.0),
                    estimated_discrepancy=AerodynamicCoefficients(cl=0.005, cd=0.0005, cm=0.002),
                    discrepancy_uncertainty=AerodynamicCoefficientUncertainty(
                        cl_std=0.01,
                        cd_std=0.002,
                        cm_std=0.005,
                    ),
                    predictive_uncertainty=AerodynamicCoefficientUncertainty(
                        cl_std=0.01,
                        cd_std=0.002,
                        cm_std=0.005,
                    ),
                    collocated_discrepancy_sample_count=4,
                ),
            ],
            policy=policy,
            uncertainty_thresholds=CoefficientThresholds(cl=0.1, cd=0.02, cm=0.05),
            discrepancy_thresholds=CoefficientThresholds(cl=0.05, cd=0.01, cm=0.02),
        )

        selected = [decision for decision in decisions if decision.selected]
        rejected = [decision for decision in decisions if not decision.selected]

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].indicator_name, DFIIndicatorName.D_DFI)
        self.assertTrue(selected[0].meets_indicator_threshold)
        self.assertEqual(selected[0].candidate.condition.aoa_deg, 8.0)
        self.assertEqual(len(rejected), 1)
        self.assertFalse(rejected[0].meets_indicator_threshold)
        self.assertIn("below the HF threshold", rejected[0].rationale_summary)


if __name__ == "__main__":
    unittest.main()
