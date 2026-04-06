"""Verification package exports.

Application orchestration should use `RuntimeVerificationService` and
`RuntimeVerificationWorkflow`, which are provided by `policy_impl`.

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
    DynamicFidelityIndicatorService,
    FidelityIndicatorService,
)
from cfd_agent.verification.models import (
    AdaptiveRefinementResult,
    AdaptiveAnchorCandidateScore,
    AdaptiveAnchorScoringConfig,
    AnchorSelectionDecision,
    CandidatePoint,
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
VerificationService = AssessmentVerificationService
VerificationWorkflow = AssessmentVerificationWorkflow

__all__ = [
    "AdaptiveHighFidelityRefinementService",
    "AssessmentVerificationService",
    "AssessmentVerificationWorkflow",
    "AdaptiveAnchorCandidateScore",
    "AdaptiveAnchorScoringConfig",
    "AdaptiveRefinementResult",
    "AnchorSelectionDecision",
    "CandidatePoint",
    "DynamicFidelityIndicatorService",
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
