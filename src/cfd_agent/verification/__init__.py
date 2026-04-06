"""Verification package exports.

`VerificationService` and `VerificationWorkflow` now resolve to the canonical
runtime verifier used by orchestration. `RuntimeVerificationService` and
`RuntimeVerificationWorkflow` remain as explicit aliases.

`AssessmentVerificationService` and `AssessmentVerificationWorkflow` are
compatibility surfaces for callers that need the `VerificationAssessment`
response model.
"""

from cfd_agent.verification.benchmark import (
    HoldoutBenchmarkPoint,
    HoldoutBenchmarkReport,
    HoldoutBenchmarkService,
)
from cfd_agent.verification.fidelity import (
    DiscrepancyFidelityIndicatorService,
    DynamicFidelityIndicatorService,
    FidelityIndicatorRouter,
    FidelityIndicatorService,
)
from cfd_agent.verification.models import (
    AdaptiveRefinementResult,
    AdaptiveAnchorCandidateScore,
    AdaptiveAnchorScoringConfig,
    AnchorSelectionDecision,
    BoundaryDFIConfig,
    CandidatePoint,
    DFIIndicatorName,
    DiscrepancyDFIConfig,
    DynamicFidelityIndicatorConfig,
    VerificationAssessment,
    VerificationDecision,
    VerificationPolicyConfig,
)
from cfd_agent.verification.policy_impl import (
    AdaptiveHighFidelityRefinementService,
    VerificationService as RuntimeVerificationService,
    VerificationWorkflow as RuntimeVerificationWorkflow,
)
from cfd_agent.verification.service import (
    VerificationService as AssessmentVerificationService,
    VerificationWorkflow as AssessmentVerificationWorkflow,
)

StructuredVerificationService = RuntimeVerificationService
StructuredVerificationWorkflow = RuntimeVerificationWorkflow
VerificationService = RuntimeVerificationService
VerificationWorkflow = RuntimeVerificationWorkflow

__all__ = [
    "AdaptiveHighFidelityRefinementService",
    "AssessmentVerificationService",
    "AssessmentVerificationWorkflow",
    "AdaptiveAnchorCandidateScore",
    "AdaptiveAnchorScoringConfig",
    "AdaptiveRefinementResult",
    "AnchorSelectionDecision",
    "BoundaryDFIConfig",
    "CandidatePoint",
    "DFIIndicatorName",
    "DiscrepancyDFIConfig",
    "DiscrepancyFidelityIndicatorService",
    "DynamicFidelityIndicatorService",
    "DynamicFidelityIndicatorConfig",
    "FidelityIndicatorRouter",
    "FidelityIndicatorService",
    "HoldoutBenchmarkPoint",
    "HoldoutBenchmarkReport",
    "HoldoutBenchmarkService",
    "RuntimeVerificationService",
    "RuntimeVerificationWorkflow",
    "StructuredVerificationService",
    "StructuredVerificationWorkflow",
    "VerificationAssessment",
    "VerificationDecision",
    "VerificationPolicyConfig",
    "VerificationService",
    "VerificationWorkflow",
]
