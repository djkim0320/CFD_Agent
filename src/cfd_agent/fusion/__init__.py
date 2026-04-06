"""Multi-fidelity correction models, shared foundations, and surrogate interfaces."""

from cfd_agent.fusion.correction import (
    AdditiveDiscrepancyCorrectionModel,
    CorrectionModelConfig,
    CorrectionModelService,
    CorrectionModelWorkflow,
    GaussianProcessDiscrepancyRegressor,
)
from cfd_agent.fusion.foundations import (
    CCFTracker,
    TrendAdequacyAssessor,
    augment_samples_for_coverage,
)
from cfd_agent.fusion.models import (
    CCFComponents,
    CCFTrackingConfig,
    CCFTrackingSnapshot,
    CorrectionPredictionPoint,
    CorrectionTrainingPoint,
    DiscrepancyCoefficients,
    HighFidelityTrainingPoint,
    SampleAugmentationConfig,
    TrendAdequacyAssessment,
    TrendAdequacyClass,
    TrendAdequacyConfig,
    VariableFidelityPredictionBatch,
    VariableFidelityPredictionPoint,
)
from cfd_agent.fusion.surrogate import (
    AdditiveBridgeDiscrepancyModel,
    AdditiveDiscrepancyGaussianProcessSurrogate,
    IntegratedStackedSurrogateConfig,
    IntegratedStackedVariableFidelitySurrogate,
    VFKrigingREIConfig,
    VFKrigingREIModel,
    VariableFidelitySurrogate,
)

__all__ = [
    "AdditiveDiscrepancyCorrectionModel",
    "AdditiveBridgeDiscrepancyModel",
    "AdditiveDiscrepancyGaussianProcessSurrogate",
    "augment_samples_for_coverage",
    "CCFComponents",
    "CCFTracker",
    "CCFTrackingConfig",
    "CCFTrackingSnapshot",
    "CorrectionModelConfig",
    "CorrectionModelService",
    "CorrectionModelWorkflow",
    "CorrectionPredictionPoint",
    "CorrectionTrainingPoint",
    "DiscrepancyCoefficients",
    "GaussianProcessDiscrepancyRegressor",
    "HighFidelityTrainingPoint",
    "IntegratedStackedSurrogateConfig",
    "IntegratedStackedVariableFidelitySurrogate",
    "SampleAugmentationConfig",
    "TrendAdequacyAssessment",
    "TrendAdequacyAssessor",
    "TrendAdequacyClass",
    "TrendAdequacyConfig",
    "VFKrigingREIConfig",
    "VFKrigingREIModel",
    "VariableFidelityPredictionBatch",
    "VariableFidelityPredictionPoint",
    "VariableFidelitySurrogate",
]
