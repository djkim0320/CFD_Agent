"""Typed inputs and outputs for multi-fidelity correction and surrogate models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from cfd_agent.domain import (
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    AirfoilGeometryParameters,
    FlightCondition,
)


MODEL_CONFIG = ConfigDict(extra="forbid")


class CorrectionPredictionPoint(BaseModel):
    """One low-fidelity sample to be corrected toward high-fidelity behavior."""

    model_config = MODEL_CONFIG

    geometry: AirfoilGeometryParameters
    condition: FlightCondition
    low_fidelity_coefficients: AerodynamicCoefficients


class CorrectionTrainingPoint(CorrectionPredictionPoint):
    """A paired LF/HF anchor sample used to train a discrepancy model."""

    high_fidelity_coefficients: AerodynamicCoefficients


class VariableFidelityPredictionPoint(BaseModel):
    """One fused LF/HF prediction with mean coefficients and uncertainty."""

    model_config = MODEL_CONFIG

    condition: FlightCondition
    mean_coefficients: AerodynamicCoefficients
    uncertainty: AerodynamicCoefficientUncertainty


class VariableFidelityPredictionBatch(BaseModel):
    """Batch variable-fidelity surrogate output across an AoA range or design set."""

    model_config = MODEL_CONFIG

    model_name: str
    training_sample_count: int = 0
    points: list[VariableFidelityPredictionPoint] = Field(default_factory=list)
