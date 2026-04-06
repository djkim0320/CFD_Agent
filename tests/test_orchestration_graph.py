"""Integration tests for deterministic LangGraph orchestration."""

from __future__ import annotations

import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    CoefficientThresholds,
    ExperimentStatus,
    Fidelity,
    FlightCondition,
    SolverSpec,
    VerificationStatus,
    VerificationThresholds,
)
from cfd_agent.orchestration import RequirementParseSource, build_default_orchestrator
from cfd_agent.storage import InMemoryAnalysisRepository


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


class OrchestrationGraphIntegrationTests(unittest.TestCase):
    """Verify the deterministic experiment workflow end to end."""

    def test_run_analysis_executes_end_to_end_with_structured_request(self) -> None:
        """The orchestrator should run the full graph and persist the final state."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_default_orchestrator(repository=repository)

        snapshot = orchestrator.run_analysis(make_request())

        self.assertIsNotNone(snapshot.experiment_state)
        self.assertEqual(snapshot.experiment_state.status, ExperimentStatus.COMPLETED)
        self.assertEqual(snapshot.experiment_state.current_stage, "finalize_report")
        self.assertIsNotNone(snapshot.experiment_state.corrected_polar)
        self.assertIsNotNone(snapshot.experiment_state.verification_report)
        self.assertEqual(
            snapshot.experiment_state.verification_report.status,
            VerificationStatus.PASS,
        )
        self.assertIsNotNone(snapshot.low_fidelity_result)
        self.assertIsNotNone(snapshot.final_report)
        self.assertGreaterEqual(len(snapshot.high_fidelity_execution_reports), 1)
        self.assertGreaterEqual(len(snapshot.trace), 10)
        self.assertEqual(snapshot.trace[0].node_name, "parse_spec")
        self.assertEqual(snapshot.trace[-1].node_name, "finalize_report")
        self.assertIn("fit_vf_surrogate", [entry.node_name for entry in snapshot.trace])
        self.assertIn("score_candidates", [entry.node_name for entry in snapshot.trace])
        self.assertIn("choose_batch_infill", [entry.node_name for entry in snapshot.trace])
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
        self.assertGreaterEqual(trace_nodes.count("run_hf"), 2)
        self.assertGreaterEqual(trace_nodes.count("verify"), 2)
        self.assertIsNotNone(snapshot.experiment_state)
        self.assertIsNotNone(snapshot.experiment_state.verification_report)
        self.assertNotEqual(
            snapshot.experiment_state.verification_report.status,
            VerificationStatus.NEEDS_MORE_HF,
        )
        self.assertGreaterEqual(snapshot.experiment_state.current_iteration, 1)
