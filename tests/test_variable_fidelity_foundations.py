"""Focused tests for shared variable-fidelity foundations."""

from __future__ import annotations

import unittest

from cfd_agent.domain import AerodynamicCoefficients, AirfoilGeometryParameters, FlightCondition
from cfd_agent.fusion import (
    CCFComponents,
    CCFTracker,
    CCFTrackingConfig,
    CorrectionPredictionPoint,
    CorrectionTrainingPoint,
    SampleAugmentationConfig,
    TrendAdequacyAssessor,
    TrendAdequacyClass,
    TrendAdequacyConfig,
    augment_samples_for_coverage,
)


def make_geometry() -> AirfoilGeometryParameters:
    """Create a representative airfoil geometry for variable-fidelity tests."""
    return AirfoilGeometryParameters(
        name="naca2412",
        chord_m=1.0,
        max_thickness_ratio=0.12,
        max_camber_ratio=0.02,
    )


def make_prediction_point(aoa_deg: float) -> CorrectionPredictionPoint:
    """Create one reusable LF prediction point at the requested AoA."""
    return CorrectionPredictionPoint(
        geometry=make_geometry(),
        condition=FlightCondition(aoa_deg=aoa_deg, mach=0.12, reynolds=1_200_000.0),
        low_fidelity_coefficients=AerodynamicCoefficients(
            cl=0.08 * aoa_deg,
            cd=0.01 + 0.0004 * abs(aoa_deg),
            cm=-0.04 - 0.002 * aoa_deg,
        ),
    )


def make_training_point(
    aoa_deg: float,
    *,
    lf_scale: float = 1.0,
    hf_scale: float = 1.0,
    hf_bias: float = 0.0,
) -> CorrectionTrainingPoint:
    """Create one paired LF/HF sample with tunable agreement quality."""
    return CorrectionTrainingPoint(
        geometry=make_geometry(),
        condition=FlightCondition(aoa_deg=aoa_deg, mach=0.12, reynolds=1_200_000.0),
        low_fidelity_coefficients=AerodynamicCoefficients(
            cl=lf_scale * (0.09 * aoa_deg),
            cd=max(0.001, 0.010 + lf_scale * 0.0005 * abs(aoa_deg)),
            cm=-0.045 - lf_scale * 0.002 * aoa_deg,
        ),
        high_fidelity_coefficients=AerodynamicCoefficients(
            cl=hf_scale * (0.09 * aoa_deg) + hf_bias,
            cd=max(0.001, 0.010 + hf_scale * 0.0005 * abs(aoa_deg) + abs(hf_bias) * 0.0003),
            cm=-0.045 - hf_scale * 0.002 * aoa_deg - hf_bias * 0.05,
        ),
    )


class VariableFidelityFoundationTests(unittest.TestCase):
    """Verify trend adequacy, coverage augmentation, and CCF tracking utilities."""

    def test_trend_adequacy_classifies_good_relationship(self) -> None:
        """Small LF/HF discrepancies with covered transitions should classify as good."""
        training_points = [
            make_training_point(aoa_deg)
            for aoa_deg in (-6.0, -2.0, 0.0, 4.0, 8.0, 12.0, 15.0)
        ]

        assessment = TrendAdequacyAssessor().assess(
            training_points,
            reference_transition_aoa_deg=(8.0, 14.0),
        )

        self.assertEqual(assessment.classification, TrendAdequacyClass.GOOD)
        self.assertGreater(assessment.rank_agreement_score, 0.95)
        self.assertGreater(assessment.regime_alignment_score, 0.7)
        self.assertLess(assessment.normalized_discrepancy_value, 0.1)

    def test_trend_adequacy_classifies_uncertain_and_poor_relationships(self) -> None:
        """Moderate disagreement should be uncertain while reversed trends should be poor."""
        uncertain_points = [
            make_training_point(aoa_deg, hf_scale=0.75, hf_bias=0.12)
            for aoa_deg in (-6.0, 0.0, 6.0, 12.0)
        ]
        poor_points = [
            make_training_point(aoa_deg, hf_scale=-1.0, hf_bias=0.5)
            for aoa_deg in (-6.0, -2.0, 2.0, 6.0)
        ]
        assessor = TrendAdequacyAssessor(
            TrendAdequacyConfig(
                good_threshold=0.8,
                uncertain_threshold=0.45,
            )
        )

        uncertain_assessment = assessor.assess(
            uncertain_points,
            reference_transition_aoa_deg=(10.0,),
        )
        poor_assessment = assessor.assess(
            poor_points,
            reference_transition_aoa_deg=(14.0,),
        )

        self.assertEqual(uncertain_assessment.classification, TrendAdequacyClass.UNCERTAIN)
        self.assertEqual(poor_assessment.classification, TrendAdequacyClass.POOR)
        self.assertGreater(uncertain_assessment.aggregate_score, poor_assessment.aggregate_score)
        self.assertLess(poor_assessment.rank_agreement_score, 0.2)

    def test_sample_augmentation_prefers_points_that_extend_coverage(self) -> None:
        """Coverage augmentation should pick non-duplicate points that widen the sampled domain."""
        existing_samples = [make_prediction_point(0.0)]
        candidate_samples = [
            make_prediction_point(-10.0),
            make_prediction_point(-5.0),
            make_prediction_point(5.0),
            make_prediction_point(10.0),
            make_prediction_point(0.0),
        ]

        augmented_samples = augment_samples_for_coverage(
            existing_samples,
            candidate_samples,
            additional_sample_count=2,
            config=SampleAugmentationConfig(),
        )

        self.assertEqual([sample.condition.aoa_deg for sample in augmented_samples], [-10.0, 10.0])

    def test_ccf_tracker_uses_separate_component_weights(self) -> None:
        """CCF tracking should preserve component detail and weighted totals."""
        tracker = CCFTracker(
            CCFTrackingConfig(
                hf_function_weight=0.5,
                hf_gradient_weight=0.25,
                lf_function_weight=0.15,
                lf_gradient_weight=0.10,
            )
        )

        snapshot = tracker.track(
            CCFComponents(
                hf_function=2.0,
                hf_gradient=1.0,
                lf_function=4.0,
                lf_gradient=3.0,
            )
        )

        self.assertAlmostEqual(snapshot.weighted_total, 2.15)
        self.assertAlmostEqual(snapshot.normalized_total, 2.15)
        self.assertEqual(len(tracker.history), 1)
        self.assertEqual(tracker.history[0].components.hf_function, 2.0)
