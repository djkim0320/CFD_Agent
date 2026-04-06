"""Integration tests for the deterministic blended variable-fidelity workflow graph."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence
import unittest

from cfd_agent.domain import (
    AerodynamicCoefficients,
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    CoefficientThresholds,
    ExperimentStatus,
    Fidelity,
    FlightCondition,
    HFAnchorResult,
    PolarCurve,
    PolarPoint,
    SampleSource,
    SolverRunMetadata,
    SolverRunStatus,
    SolverSpec,
    VerificationStatus,
    VerificationThresholds,
)
from cfd_agent.fusion import (
    CCFTracker,
    CorrectionModelService,
    IntegratedStackedVariableFidelitySurrogate,
    TrendAdequacyAssessment,
    TrendAdequacyAssessor,
    TrendAdequacyClass,
)
from cfd_agent.high_fidelity import (
    BatchInfillSelector,
    HighFidelityExecutionBackend,
    HighFidelityRunner,
    InitialHighFidelityAnchorSelector,
    LocalHighFidelityExecutionBackend,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.orchestration import (
    AnalysisOrchestrator,
    ExperimentWorkflowGraph,
    MockExperimentLLMClient,
    ReportGenerationRequest,
    ReportGeneratorTool,
    RequirementParseSource,
    RequirementParserTool,
    SurrogateOptimizationService,
    WorkflowPlannerTool,
    build_default_orchestrator,
)
from cfd_agent.solvers import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.solvers.contracts import SolverAdapterResult
from cfd_agent.solvers.synthetic import hf_coefficients
from cfd_agent.storage import InMemoryAnalysisRepository
from cfd_agent.verification import DynamicFidelityIndicatorService, RuntimeVerificationService


def make_request(
    *,
    anchor_policy: AnchorPolicy | None = None,
    verification_policy: VerificationThresholds | None = None,
) -> AnalysisRequest:
    """Create a representative analysis request for orchestration tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_deg=-6.0, stop_deg=18.0, step_deg=1.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=anchor_policy or AnchorPolicy(design_aoa_deg=6.0),
        verification_policy=verification_policy or VerificationThresholds(),
    )


class OffsetHighFidelityExecutionBackend(HighFidelityExecutionBackend):
    """Deterministic test backend that makes HF results non-collocated with the LF grid."""

    name = "offset-test"

    def __init__(self, *, offset_deg: float = 0.6) -> None:
        self._offset_deg = offset_deg

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests,
    ) -> SolverAdapterResult:
        requested_points: list[PolarPoint] = []
        anchor_results: list[HFAnchorResult] = []
        solver_runs: list[SolverRunMetadata] = []

        for index, anchor_request in enumerate(anchor_requests):
            shifted_condition = anchor_request.condition.model_copy(
                update={"aoa_deg": anchor_request.condition.aoa_deg + self._offset_deg}
            )
            coefficients = hf_coefficients(request.geometry, shifted_condition)
            run_metadata = SolverRunMetadata(
                run_id=f"{analysis_id}-offset-hf-{index:03d}",
                analysis_id=analysis_id,
                solver_name="offset-hf",
                solver_version="test",
                fidelity=Fidelity.HIGH,
                status=SolverRunStatus.SUCCEEDED,
                condition=shifted_condition,
                iteration_index=anchor_request.iteration_index,
                started_at=datetime.now(timezone.utc),
                completed_at=datetime.now(timezone.utc),
                wall_time_seconds=0.1,
                settings_snapshot=request.hf_solver.settings,
            )
            requested_points.append(
                PolarPoint(
                    condition=anchor_request.condition,
                    coefficients=coefficients,
                    source=SampleSource.HIGH_FIDELITY,
                    run_id=run_metadata.run_id,
                )
            )
            anchor_results.append(
                HFAnchorResult(
                    anchor_request=anchor_request,
                    run_metadata=run_metadata,
                    polar_point=PolarPoint(
                        condition=shifted_condition,
                        coefficients=coefficients,
                        source=SampleSource.HIGH_FIDELITY,
                        run_id=run_metadata.run_id,
                    ),
                )
            )
            solver_runs.append(run_metadata)

        return SolverAdapterResult(
            solver_name="offset-hf",
            solver_version="test",
            fidelity=Fidelity.HIGH,
            source=SampleSource.HIGH_FIDELITY,
            requested_aoa_deg=[anchor.condition.aoa_deg for anchor in anchor_requests],
            polar_curve=PolarCurve(
                source=SampleSource.HIGH_FIDELITY,
                label="offset-hf anchors",
                points=requested_points,
            ),
            solver_runs=solver_runs,
            anchor_results=anchor_results,
        )


class ForcedPoorTrendAssessor:
    """Return a deterministic poor trend assessment to exercise the conservative path."""

    def assess(
        self,
        training_points: Sequence[object],
        *,
        reference_transition_aoa_deg: Sequence[float] = (),
    ) -> TrendAdequacyAssessment:
        return TrendAdequacyAssessment(
            classification=TrendAdequacyClass.POOR,
            aggregate_score=0.1,
            rank_agreement_score=0.1,
            normalized_discrepancy_score=0.1,
            normalized_discrepancy_value=4.0,
            regime_alignment_score=0.0,
            training_sample_count=len(training_points),
            reference_transition_count=len(reference_transition_aoa_deg),
            rationale=["forced poor trend for conservative-path integration coverage"],
            summary="Forced poor trend adequacy for conservative-path integration coverage.",
        )


def build_test_orchestrator(
    *,
    repository: InMemoryAnalysisRepository | None = None,
    hf_backend: HighFidelityExecutionBackend | None = None,
    trend_assessor: TrendAdequacyAssessor | ForcedPoorTrendAssessor | None = None,
) -> AnalysisOrchestrator:
    """Build a deterministic orchestrator with injectable HF backend and trend assessor."""
    repo = repository or InMemoryAnalysisRepository()
    llm_client = MockExperimentLLMClient()
    requirement_parser = RequirementParserTool(llm_client)
    workflow_planner = WorkflowPlannerTool(llm_client)
    report_generator = ReportGeneratorTool(llm_client)
    graph = ExperimentWorkflowGraph(
        repository=repo,
        requirement_parser=requirement_parser,
        workflow_planner=workflow_planner,
        report_generator=report_generator,
        low_fidelity_service=LowFidelitySweepService(MockLowFidelitySolver()),
        high_fidelity_selector=InitialHighFidelityAnchorSelector(),
        batch_infill_selector=BatchInfillSelector(),
        high_fidelity_runner=HighFidelityRunner(
            repository=repo,
            backend=hf_backend or LocalHighFidelityExecutionBackend(MockHighFidelitySolver()),
        ),
        correction_service=CorrectionModelService(),
        surrogate_optimization_service=SurrogateOptimizationService(),
        vf_surrogate_factory=IntegratedStackedVariableFidelitySurrogate,
        fidelity_indicator_service=DynamicFidelityIndicatorService(),
        verification_service=RuntimeVerificationService(),
        trend_assessor=trend_assessor or TrendAdequacyAssessor(),
        ccf_tracker=CCFTracker(),
    )
    return AnalysisOrchestrator(
        repository=repo,
        graph=graph,
        requirement_parser=requirement_parser,
        workflow_planner=workflow_planner,
    )


class OrchestrationGraphIntegrationTests(unittest.TestCase):
    """Verify the deterministic blended experiment workflow end to end."""

    def test_run_analysis_executes_blended_workflow_and_persists_metadata(self) -> None:
        """A collocated mock run should complete with D-DFI routing and persisted metadata."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_default_orchestrator(repository=repository)

        snapshot = orchestrator.run_analysis(
            make_request(
                verification_policy=VerificationThresholds(
                    rmse_limit=CoefficientThresholds(cl=0.06, cd=0.01, cm=0.01)
                )
            )
        )

        self.assertIsNotNone(snapshot.experiment_state)
        self.assertEqual(snapshot.experiment_state.status, ExperimentStatus.COMPLETED)
        self.assertEqual(snapshot.experiment_state.current_stage, "finalize_report")
        self.assertEqual(
            snapshot.experiment_state.verification_report.status,
            VerificationStatus.PASS,
        )
        self.assertGreaterEqual(len(snapshot.trace), 10)
        trace_nodes = [entry.node_name for entry in snapshot.trace]
        self.assertEqual(trace_nodes[0], "parse_spec")
        self.assertEqual(trace_nodes[-1], "finalize_report")
        self.assertTrue(
            {
                "initial_sampling",
                "lf_sweep",
                "initial_hf_seeds",
                "trend_assessment",
                "build_vf_backbone",
                "build_additive_bridge_if_possible",
                "optional_gradient_path",
                "compute_dfi_surface",
                "choose_hybrid_infill_batch",
                "decide_lf_or_hf_per_candidate",
                "update_surrogate_dfi_and_ccf",
                "verify",
                "finalize_report",
            }.issubset(set(trace_nodes))
        )
        self.assertEqual(len(snapshot.trend_adequacy_history), 1)
        self.assertEqual(snapshot.trend_adequacy_history[-1].classification, TrendAdequacyClass.GOOD)
        self.assertEqual(len(snapshot.surrogate_stack_history), 1)
        self.assertTrue(snapshot.surrogate_stack_history[-1].bridge_enabled)
        self.assertEqual(len(snapshot.dfi_artifact_history), 1)
        self.assertTrue(
            all(name == "d_dfi" for name in snapshot.dfi_artifact_history[-1].indicator_names)
        )
        self.assertFalse(snapshot.dfi_artifact_history[-1].conservative_mode)
        self.assertEqual(len(snapshot.infill_strategy_history), 1)
        self.assertEqual(len(snapshot.ccf_history), 1)
        self.assertEqual(
            snapshot.correction_model_metadata["trend_adequacy"]["classification"],
            TrendAdequacyClass.GOOD.value,
        )
        self.assertIn("surrogate_stack", snapshot.correction_model_metadata)
        self.assertIn("dfi", snapshot.correction_model_metadata)
        self.assertIn("ccf", snapshot.correction_model_metadata)
        self.assertTrue(snapshot.experiment_state.workflow_metadata["finalized_with_metadata"])
        self.assertIn("trend_adequacy_history", snapshot.experiment_state.workflow_metadata)
        self.assertIn("surrogate_stack_history", snapshot.experiment_state.workflow_metadata)
        self.assertIn("dfi_artifact_history", snapshot.experiment_state.workflow_metadata)
        self.assertIn("infill_strategy_history", snapshot.experiment_state.workflow_metadata)
        self.assertIn("ccf_history", snapshot.experiment_state.workflow_metadata)
        self.assertTrue(snapshot.experiment_state.result.workflow_metadata["finalized_with_metadata"])
        self.assertIsNotNone(orchestrator.get_analysis(snapshot.analysis_id or ""))
        self.assertIsInstance(snapshot.model_dump(mode="json"), dict)

    def test_run_analysis_from_text_uses_deterministic_requirement_parser(self) -> None:
        """Raw JSON request text should flow through the mock requirement parser."""
        request = make_request()
        repository = InMemoryAnalysisRepository()
        orchestrator = build_default_orchestrator(repository=repository)

        snapshot = orchestrator.run_analysis_from_text(request.model_dump_json())

        self.assertIsNotNone(snapshot.requirement_parsing)
        self.assertEqual(snapshot.requirement_parsing.source, RequirementParseSource.JSON_PROMPT)
        self.assertIsNotNone(snapshot.workflow_planning)
        self.assertEqual(snapshot.workflow_planning.planned_nodes[0], "parse_spec")
        self.assertIn("initial_sampling", snapshot.workflow_planning.planned_nodes)
        self.assertIsNotNone(snapshot.final_report)
        self.assertIn(snapshot.analysis_id or "", snapshot.final_report.markdown)

    def test_run_analysis_can_loop_for_additional_hf_batches_until_verification_terminates(self) -> None:
        """Adaptive orchestration should loop based on verification outcomes."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_default_orchestrator(repository=repository)
        request = make_request(
            anchor_policy=AnchorPolicy(
                design_aoa_deg=6.0,
                initial_anchor_count=5,
                max_hf_points=9,
            ),
            verification_policy=VerificationThresholds(
                max_iterations=3,
                max_uncertainty_violation_fraction=0.0,
                min_interval_coverage=0.0,
                max_prediction_std=CoefficientThresholds(
                    cl=1e-4,
                    cd=1e-4,
                    cm=1e-4,
                ),
            ),
        )

        snapshot = orchestrator.run_analysis(request)

        trace_nodes = [entry.node_name for entry in snapshot.trace]
        self.assertGreaterEqual(trace_nodes.count("initial_hf_seeds"), 2)
        self.assertGreaterEqual(trace_nodes.count("verify"), 2)
        self.assertGreaterEqual(trace_nodes.count("compute_dfi_surface"), 2)
        self.assertIsNotNone(snapshot.experiment_state)
        self.assertIsNotNone(snapshot.experiment_state.verification_report)
        self.assertNotEqual(
            snapshot.experiment_state.verification_report.status,
            VerificationStatus.NEEDS_MORE_HF,
        )
        self.assertGreaterEqual(snapshot.experiment_state.current_iteration, 1)

    def test_run_analysis_noncollocated_hf_path_falls_back_to_b_dfi(self) -> None:
        """Off-grid HF truths should disable the bridge and route adaptive scoring through B-DFI."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_test_orchestrator(
            repository=repository,
            hf_backend=OffsetHighFidelityExecutionBackend(offset_deg=0.6),
        )
        request = make_request(
            verification_policy=VerificationThresholds(
                rmse_limit=CoefficientThresholds(cl=0.2, cd=0.05, cm=0.05),
                holdout_match_tolerance_deg=1.0,
                holdout_pairing_tolerance_deg=0.25,
            )
        )

        snapshot = orchestrator.run_analysis(request)

        self.assertEqual(snapshot.experiment_state.status, ExperimentStatus.COMPLETED)
        self.assertEqual(
            snapshot.trend_adequacy_history[-1].classification,
            TrendAdequacyClass.UNCERTAIN,
        )
        self.assertFalse(snapshot.surrogate_stack_history[-1].bridge_enabled)
        self.assertEqual(
            snapshot.dfi_artifact_history[-1].collocated_discrepancy_sample_count,
            0,
        )
        self.assertTrue(
            all(name == "b_dfi" for name in snapshot.dfi_artifact_history[-1].indicator_names)
        )
        self.assertFalse(snapshot.dfi_artifact_history[-1].conservative_mode)

    def test_run_analysis_uses_conservative_b_dfi_when_trend_is_poor(self) -> None:
        """A poor trend assessment should force the conservative B-DFI path."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_test_orchestrator(
            repository=repository,
            trend_assessor=ForcedPoorTrendAssessor(),
        )

        snapshot = orchestrator.run_analysis(
            make_request(
                verification_policy=VerificationThresholds(
                    rmse_limit=CoefficientThresholds(cl=0.08, cd=0.02, cm=0.02)
                )
            )
        )

        self.assertEqual(snapshot.experiment_state.status, ExperimentStatus.COMPLETED)
        self.assertEqual(
            snapshot.trend_adequacy_history[-1].classification,
            TrendAdequacyClass.POOR,
        )
        self.assertTrue(snapshot.surrogate_stack_history[-1].conservative_mode)
        self.assertTrue(snapshot.dfi_artifact_history[-1].conservative_mode)
        self.assertTrue(
            all(name == "b_dfi" for name in snapshot.dfi_artifact_history[-1].indicator_names)
        )
        self.assertEqual(
            snapshot.correction_model_metadata["trend_adequacy"]["classification"],
            TrendAdequacyClass.POOR.value,
        )
        self.assertTrue(snapshot.experiment_state.result.workflow_metadata["finalized_with_metadata"])

