"""Pluggable variable-fidelity surrogate interfaces and initial implementations.

This module keeps the surrogate boundary narrow so future hierarchical kriging or
gradient-enhanced kriging models can slot in without changing the rest of the
mock-first workflow.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from cfd_agent.domain import AerodynamicCoefficientUncertainty, AerodynamicCoefficients
from cfd_agent.fusion.correction import (
    AdditiveDiscrepancyCorrectionModel,
    CorrectionModelConfig,
)
from cfd_agent.fusion.models import (
    CorrectionPredictionPoint,
    CorrectionTrainingPoint,
    VariableFidelityPredictionBatch,
    VariableFidelityPredictionPoint,
)


class VariableFidelitySurrogate(ABC):
    """Extensible surrogate interface for fused LF/HF aerodynamic prediction."""

    model_name: str

    @property
    @abstractmethod
    def training_sample_count(self) -> int:
        """Return the number of LF/HF paired samples used to fit the surrogate."""

    @abstractmethod
    def fit(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
    ) -> "VariableFidelitySurrogate":
        """Fit the surrogate on paired LF/HF training points."""

    @abstractmethod
    def predict_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficients]:
        """Predict fused mean coefficients for a batch of LF inputs."""

    @abstractmethod
    def predict_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict per-coefficient uncertainty for a batch of LF inputs."""

    @abstractmethod
    def serialize_metadata(self) -> dict[str, object]:
        """Return JSON-serializable metadata for the fitted surrogate."""

    def predict_batch(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> VariableFidelityPredictionBatch:
        """Return fused mean prediction and uncertainty for each requested point."""
        ordered_points = list(prediction_points)
        mean_predictions = self.predict_mean(ordered_points)
        uncertainties = self.predict_uncertainty(ordered_points)
        return VariableFidelityPredictionBatch(
            model_name=self.model_name,
            training_sample_count=self.training_sample_count,
            points=[
                VariableFidelityPredictionPoint(
                    condition=prediction_point.condition,
                    mean_coefficients=mean_prediction,
                    uncertainty=uncertainty,
                )
                for prediction_point, mean_prediction, uncertainty in zip(
                    ordered_points,
                    mean_predictions,
                    uncertainties,
                    strict=True,
                )
            ],
        )


class AdditiveDiscrepancyGaussianProcessSurrogate(
    AdditiveDiscrepancyCorrectionModel,
    VariableFidelitySurrogate,
):
    """Variable-fidelity surrogate backed by the existing additive discrepancy GP."""

    def __init__(
        self,
        *,
        config: CorrectionModelConfig | None = None,
    ) -> None:
        super().__init__(config=config)

    @property
    def training_sample_count(self) -> int:
        """Expose the fitted sample count through the generic surrogate interface."""
        return self.training_anchor_count

    def fit(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
    ) -> "AdditiveDiscrepancyGaussianProcessSurrogate":
        """Fit the additive discrepancy surrogate on paired LF/HF samples."""
        super().fit(training_points)
        return self

    def predict_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficients]:
        """Return fused mean CL/CD/CM predictions."""
        return super().predict(prediction_points)

    def predict_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Return per-coefficient uncertainty estimates for fused predictions."""
        return super().predict_std(prediction_points)
