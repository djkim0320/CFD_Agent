"""Typed inputs and outputs for multi-fidelity correction and surrogate models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat

from cfd_agent.domain import (
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    AirfoilGeometryParameters,
    FlightCondition,
)


MODEL_CONFIG = ConfigDict(extra="forbid")


class TrendAdequacyClass(StrEnum):
    """Qualitative classification of how well the LF trend explains HF behavior."""

    GOOD = "good"
    UNCERTAIN = "uncertain"
    POOR = "poor"


class TrendAdequacyConfig(BaseModel):
    """Weights and thresholds used to classify LF/HF trend adequacy."""

    model_config = MODEL_CONFIG

    rank_agreement_weight: PositiveFloat = 0.45
    normalized_discrepancy_weight: PositiveFloat = 0.35
    regime_alignment_weight: PositiveFloat = 0.20
    regime_alignment_tolerance_deg: PositiveFloat = 2.0
    good_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    uncertain_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class TrendAdequacyAssessment(BaseModel):
    """Transparent summary of LF/HF trend agreement quality."""

    model_config = MODEL_CONFIG

    classification: TrendAdequacyClass
    aggregate_score: float = Field(ge=0.0, le=1.0)
    rank_agreement_score: float = Field(ge=0.0, le=1.0)
    normalized_discrepancy_score: float = Field(ge=0.0, le=1.0)
    normalized_discrepancy_value: NonNegativeFloat = 0.0
    regime_alignment_score: float = Field(ge=0.0, le=1.0)
    training_sample_count: int = Field(default=0, ge=0)
    reference_transition_count: int = Field(default=0, ge=0)
    rationale: list[str] = Field(default_factory=list)
    summary: str | None = None


class SampleAugmentationConfig(BaseModel):
    """Config for greedy sample augmentation that preserves coverage."""

    model_config = MODEL_CONFIG

    duplicate_tolerance: NonNegativeFloat = 1e-8


class CCFTrackingConfig(BaseModel):
    """Typed weights for future configurable composite correction factor tracking."""

    model_config = MODEL_CONFIG

    hf_function_weight: NonNegativeFloat = 1.0
    hf_gradient_weight: NonNegativeFloat = 0.5
    lf_function_weight: NonNegativeFloat = 0.25
    lf_gradient_weight: NonNegativeFloat = 0.25
    normalize_total: bool = True


class CCFComponents(BaseModel):
    """Raw component values contributing to one tracked CCF score."""

    model_config = MODEL_CONFIG

    hf_function: float = 0.0
    hf_gradient: float = 0.0
    lf_function: float = 0.0
    lf_gradient: float = 0.0


class CCFTrackingSnapshot(BaseModel):
    """One weighted CCF evaluation with preserved component-level detail."""

    model_config = MODEL_CONFIG

    components: CCFComponents
    config: CCFTrackingConfig
    weighted_total: float
    normalized_total: float


class CorrectionPredictionPoint(BaseModel):
    """One low-fidelity sample to be corrected toward high-fidelity behavior."""

    model_config = MODEL_CONFIG

    geometry: AirfoilGeometryParameters
    condition: FlightCondition
    low_fidelity_coefficients: AerodynamicCoefficients


class CorrectionTrainingPoint(CorrectionPredictionPoint):
    """A paired LF/HF anchor sample used to train a discrepancy model."""

    high_fidelity_coefficients: AerodynamicCoefficients


class DiscrepancyCoefficients(BaseModel):
    """Additive LF->HF discrepancy values, which may be negative for any coefficient."""

    model_config = MODEL_CONFIG

    cl: float
    cd: float
    cm: float


class HighFidelityTrainingPoint(BaseModel):
    """One HF sample that may not be collocated with an LF discrepancy anchor."""

    model_config = MODEL_CONFIG

    geometry: AirfoilGeometryParameters
    condition: FlightCondition
    high_fidelity_coefficients: AerodynamicCoefficients


class VariableFidelityPredictionPoint(BaseModel):
    """One fused LF/HF prediction with mean coefficients and uncertainty."""

    model_config = MODEL_CONFIG

    condition: FlightCondition
    mean_coefficients: AerodynamicCoefficients
    uncertainty: AerodynamicCoefficientUncertainty
    discrepancy_mean: DiscrepancyCoefficients | None = None
    discrepancy_uncertainty: AerodynamicCoefficientUncertainty | None = None


class VariableFidelityPredictionBatch(BaseModel):
    """Batch variable-fidelity surrogate output across an AoA range or design set."""

    model_config = MODEL_CONFIG

    model_name: str
    training_sample_count: int = 0
    points: list[VariableFidelityPredictionPoint] = Field(default_factory=list)
