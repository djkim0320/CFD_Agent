"""Import smoke tests for the initial scaffold."""

from __future__ import annotations

import importlib
import unittest


MODULES = [
    "cfd_agent",
    "cfd_agent.api",
    "cfd_agent.api.app",
    "cfd_agent.api.routers.experiments",
    "cfd_agent.cli",
    "cfd_agent.domain",
    "cfd_agent.domain.config_types",
    "cfd_agent.domain.models",
    "cfd_agent.fusion",
    "cfd_agent.fusion.correction",
    "cfd_agent.fusion.foundations",
    "cfd_agent.fusion.models",
    "cfd_agent.fusion.surrogate",
    "cfd_agent.high_fidelity",
    "cfd_agent.high_fidelity.backends",
    "cfd_agent.high_fidelity.models",
    "cfd_agent.high_fidelity.service",
    "cfd_agent.high_fidelity.workflow",
    "cfd_agent.low_fidelity",
    "cfd_agent.low_fidelity.models",
    "cfd_agent.low_fidelity.service",
    "cfd_agent.low_fidelity.workflow",
    "cfd_agent.orchestration",
    "cfd_agent.orchestration.graph",
    "cfd_agent.orchestration.llm",
    "cfd_agent.orchestration.models",
    "cfd_agent.orchestration.optimization",
    "cfd_agent.orchestration.prompts",
    "cfd_agent.orchestration.service",
    "cfd_agent.orchestration.tools",
    "cfd_agent.path_policy",
    "cfd_agent.settings",
    "cfd_agent.schemas",
    "cfd_agent.schemas.analyses",
    "cfd_agent.solvers",
    "cfd_agent.solvers.base",
    "cfd_agent.solvers.contracts",
    "cfd_agent.solvers.factory",
    "cfd_agent.solvers.mock",
    "cfd_agent.solvers.parsers",
    "cfd_agent.solvers.su2",
    "cfd_agent.solvers.synthetic",
    "cfd_agent.solvers.validation",
    "cfd_agent.solvers.xfoil",
    "cfd_agent.storage",
    "cfd_agent.storage.artifacts",
    "cfd_agent.storage.factory",
    "cfd_agent.storage.postgres",
    "cfd_agent.storage.repository",
    "cfd_agent.storage.sqlite",
    "cfd_agent.storage.tracking",
    "cfd_agent.verification",
    "cfd_agent.verification.benchmark",
    "cfd_agent.verification.fidelity",
    "cfd_agent.verification.models",
    "cfd_agent.verification.policy",
    "cfd_agent.verification.service",
]


class ImportSmokeTests(unittest.TestCase):
    """Verify that the scaffold packages import cleanly."""

    def test_module_imports(self) -> None:
        """Each scaffold module should be importable."""
        for module_name in MODULES:
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
                self.assertIsNotNone(module)

    def test_verification_aliases_expose_runtime_and_assessment_paths(self) -> None:
        """Verification package should make the runtime verifier the canonical default."""
        verification = importlib.import_module("cfd_agent.verification")
        compatibility = importlib.import_module("cfd_agent.verification.service")

        self.assertIs(verification.RuntimeVerificationService, verification.StructuredVerificationService)
        self.assertIs(verification.VerificationService, verification.RuntimeVerificationService)
        self.assertIs(verification.VerificationWorkflow, verification.RuntimeVerificationWorkflow)
        self.assertIsNotNone(verification.AssessmentVerificationService)
        self.assertIs(verification.AssessmentVerificationService, compatibility.VerificationService)
        self.assertIsNotNone(verification.FidelityIndicatorRouter)
        self.assertIsNotNone(verification.DiscrepancyFidelityIndicatorService)
        self.assertIsNotNone(verification.DynamicFidelityIndicatorConfig)

    def test_fusion_package_exports_foundation_surfaces(self) -> None:
        """Fusion package should export the new shared variable-fidelity foundations."""
        fusion = importlib.import_module("cfd_agent.fusion")

        self.assertIsNotNone(fusion.TrendAdequacyAssessor)
        self.assertIsNotNone(fusion.TrendAdequacyAssessment)
        self.assertIsNotNone(fusion.CCFTracker)
        self.assertIsNotNone(fusion.CCFTrackingConfig)
        self.assertIsNotNone(fusion.augment_samples_for_coverage)
        self.assertIsNotNone(fusion.VFKrigingREIModel)
        self.assertIsNotNone(fusion.IntegratedStackedVariableFidelitySurrogate)
        self.assertIsNotNone(fusion.AdditiveBridgeDiscrepancyModel)
