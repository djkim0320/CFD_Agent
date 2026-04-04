"""Typed training and prediction inputs for multi-fidelity correction."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from cfd_agent.domain import (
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
