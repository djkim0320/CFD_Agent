"""Behavior-level smoke tests for the initial scaffold."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from cfd_agent.api import create_app
from cfd_agent.cli import main
from cfd_agent.domain import (
    AirfoilGeometryRef,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepSpec,
    ExperimentStatus,
    Fidelity,
    OperatingPoint,
    SolverSpec,
    VerificationPolicy,
)
from cfd_agent.orchestration import build_default_orchestrator
from cfd_agent.settings import get_settings
from cfd_agent.storage import InMemoryAnalysisRepository


def make_request() -> AnalysisRequest:
    """Build a representative request for smoke tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryRef(name="naca0012", chord_m=1.0),
        operating_point=OperatingPoint(reynolds=1_000_000.0, mach=0.1),
        aoa_sweep=AoASweepSpec(start_deg=-4.0, stop_deg=12.0, step_deg=2.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(),
        verification_policy=VerificationPolicy(),
    )


class ScaffoldSmokeTests(unittest.TestCase):
    """Verify the scaffold wiring behaves coherently."""

    def tearDown(self) -> None:
        """Clear cached settings after each test."""
        get_settings.cache_clear()

    def test_app_routes_exist(self) -> None:
        """The FastAPI app should expose the expected scaffold routes."""
        app = create_app()
        routes = {route.path for route in app.routes}
        self.assertIn("/healthz", routes)
        self.assertIn("/experiments", routes)
        self.assertIn("/experiments/{analysis_id}", routes)
        self.assertIn("/experiments/{analysis_id}/status", routes)
        self.assertIn("/experiments/{analysis_id}/polar", routes)
        self.assertIn("/experiments/{analysis_id}/report", routes)

    def test_orchestrator_creates_planned_analysis(self) -> None:
        """Submitting an analysis should create a persisted scaffold plan."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_default_orchestrator(repository=repository)

        state = orchestrator.submit_analysis(make_request())

        self.assertEqual(state.status, ExperimentStatus.PLANNED)
        self.assertEqual(state.current_stage, "parse_request")
        self.assertGreaterEqual(len(state.planned_stages), 8)
        self.assertEqual(state.request.geometry.name, "naca0012")
        self.assertIsNotNone(orchestrator.get_analysis(state.analysis_id))

    def test_orchestrator_runs_full_mock_workflow(self) -> None:
        """The default orchestrator should execute the deterministic workflow."""
        repository = InMemoryAnalysisRepository()
        orchestrator = build_default_orchestrator(repository=repository)

        snapshot = orchestrator.run_analysis(make_request())

        self.assertIsNotNone(snapshot.experiment_state)
        self.assertEqual(snapshot.experiment_state.status, ExperimentStatus.COMPLETED)
        self.assertEqual(snapshot.experiment_state.current_stage, "finalize_report")
        self.assertIsNotNone(snapshot.final_report)

    def test_cli_layout_command(self) -> None:
        """The CLI layout command should execute without error."""
        self.assertEqual(main(["layout"]), 0)

    def test_cli_run_command(self) -> None:
        """The CLI run command should execute one local mock experiment."""
        request = make_request()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            request_path = root / "request.json"
            request_path.write_text(
                json.dumps(request.model_dump(mode="json")),
                encoding="utf-8",
            )
            os.environ["CFD_AGENT_STORAGE_ROOT"] = str(root / "artifacts")
            os.environ["CFD_AGENT_DATABASE_URL"] = f"sqlite:///{(root / 'cfd_agent.db').as_posix()}"
            get_settings.cache_clear()
            try:
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    exit_code = main(["run", "--request-file", str(request_path), "--output", "summary"])

                output = stdout.getvalue()
                self.assertEqual(exit_code, 0)
                self.assertIn("analysis_id:", output)
                self.assertIn("status: completed", output)
            finally:
                del os.environ["CFD_AGENT_STORAGE_ROOT"]
                del os.environ["CFD_AGENT_DATABASE_URL"]

    def test_cli_benchmark_command(self) -> None:
        """The CLI benchmark command should produce a holdout comparison in mock mode."""
        request = make_request()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            request_path = root / "request.json"
            request_path.write_text(
                json.dumps(request.model_dump(mode="json")),
                encoding="utf-8",
            )
            os.environ["CFD_AGENT_STORAGE_ROOT"] = str(root / "artifacts")
            os.environ["CFD_AGENT_DATABASE_URL"] = f"sqlite:///{(root / 'cfd_agent.db').as_posix()}"
            get_settings.cache_clear()
            try:
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    exit_code = main(["benchmark", "--request-file", str(request_path), "--output", "summary"])

                output = stdout.getvalue()
                self.assertEqual(exit_code, 0)
                self.assertIn("corrected_beats_lf: true", output)
            finally:
                del os.environ["CFD_AGENT_STORAGE_ROOT"]
                del os.environ["CFD_AGENT_DATABASE_URL"]

    def test_cli_validation_commands(self) -> None:
        """The CLI validation helpers should summarize request and solver status."""
        request = make_request()
        with tempfile.TemporaryDirectory() as temp_dir:
            request_path = Path(temp_dir) / "request.json"
            request_path.write_text(
                json.dumps(request.model_dump(mode="json")),
                encoding="utf-8",
            )

            validate_stdout = io.StringIO()
            with redirect_stdout(validate_stdout):
                validate_exit = main(["validate-request", "--request-file", str(request_path)])
            validate_output = validate_stdout.getvalue()

            check_stdout = io.StringIO()
            with redirect_stdout(check_stdout):
                check_exit = main(["check-solvers"])
            check_output = check_stdout.getvalue()

            self.assertEqual(validate_exit, 0)
            self.assertIn("geometry: naca0012", validate_output)
            self.assertIn("lf_solver: mock-lf", validate_output)
            self.assertEqual(check_exit, 0)
            self.assertIn("mock-lf [low]", check_output)
            self.assertIn("xfoil [low]", check_output)
