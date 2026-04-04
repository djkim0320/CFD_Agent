"""Integration tests for deterministic LangGraph orchestration."""

from __future__ import annotations

import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    ExperimentStatus,
    Fidelity,
    FlightCondition,
    SolverSpec,
    VerificationStatus,
    VerificationThresholds,
)
from cfd_agent.orchestration import RequirementParseSource, build_default_orchestrator
from cfd_agent.storage import InMemoryAnalysisRepository


def make_request() -> AnalysisRequest:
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
        anchor_policy=AnchorPolicy(design_aoa_deg=6.0),
        verification_policy=VerificationThresholds(),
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
        self.assertGreaterEqual(len(snapshot.trace), 8)
        self.assertEqual(snapshot.trace[0].node_name, "parse_request")
        self.assertEqual(snapshot.trace[-1].node_name, "finalize_report")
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
        self.assertEqual(snapshot.workflow_planning.planned_nodes[0], "parse_request")
        self.assertIsNotNone(snapshot.final_report)
        self.assertIn(snapshot.analysis_id or "", snapshot.final_report.markdown)
