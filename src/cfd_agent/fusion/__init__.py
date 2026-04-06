"""Multi-fidelity correction models, surrogate interfaces, and data builders."""

from cfd_agent.fusion.correction import (
    AdditiveDiscrepancyCorrectionModel,
    CorrectionModelConfig,
    CorrectionModelService,
    CorrectionModelWorkflow,
    GaussianProcessDiscrepancyRegressor,
)
from cfd_agent.fusion.models import CorrectionPredictionPoint, CorrectionTrainingPoint
from cfd_agent.fusion.models import VariableFidelityPredictionBatch, VariableFidelityPredictionPoint
from cfd_agent.fusion.surrogate import (
    AdditiveDiscrepancyGaussianProcessSurrogate,
    VariableFidelitySurrogate,
)

__all__ = [
    "AdditiveDiscrepancyCorrectionModel",
    "AdditiveDiscrepancyGaussianProcessSurrogate",
    "CorrectionModelConfig",
    "CorrectionModelService",
    "CorrectionModelWorkflow",
    "CorrectionPredictionPoint",
    "CorrectionTrainingPoint",
    "GaussianProcessDiscrepancyRegressor",
    "VariableFidelityPredictionBatch",
    "VariableFidelityPredictionPoint",
    "VariableFidelitySurrogate",
]
