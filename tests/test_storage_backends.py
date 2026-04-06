"""Tests for local storage backends and execution backend seams."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
import sys

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    ExperimentState,
    ExperimentStatus,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    SolverSpec,
    VerificationThresholds,
)
from cfd_agent.high_fidelity import (
    HighFidelityExecutionBackend,
    HighFidelityRunner,
    InitialHighFidelityAnchorSelector,
    LocalHighFidelityExecutionBackend,
    LocalSubprocessHighFidelityExecutionBackend,
    build_high_fidelity_execution_backend,
)
from cfd_agent.low_fidelity import LowFidelitySweepService
from cfd_agent.orchestration import build_default_orchestrator
from cfd_agent.settings import AppSettings
from cfd_agent.solvers import (
    MockHighFidelitySolver,
    MockLowFidelitySolver,
    SolverAdapterResult,
    SolverExecutionError,
)
from cfd_agent.solvers.contracts import SolverCommand
from cfd_agent.storage import InMemoryAnalysisRepository, LocalFileArtifactStore, SQLiteAnalysisRepository


def make_request() -> AnalysisRequest:
    """Create a representative request for storage and backend tests."""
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


class RecordingExecutionBackend(HighFidelityExecutionBackend):
    """Simple fake backend used to verify runner/backend decoupling."""

    name = "recording"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self._solver = MockHighFidelitySolver()

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests,
    ) -> SolverAdapterResult:
        self.calls.append((analysis_id, len(anchor_requests)))
        return self._solver.run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
        )


class CapturingLocalHighFidelitySolver(MockHighFidelitySolver):
    """Mock HF solver that records the request received from the local backend."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[AnalysisRequest] = []

    def run_anchor_points(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests,
    ) -> SolverAdapterResult:
        self.requests.append(request)
        return super().run_anchor_points(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
        )


class StorageBackendsTests(unittest.TestCase):
    """Verify local-default storage and fake execution backend behavior."""

    def test_sqlite_repository_persists_state_and_artifacts(self) -> None:
        """A local SQLite repository should persist state JSON and artifacts cleanly."""
        request = make_request()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            database_url = f"sqlite:///{(root / 'cfd_agent.db').as_posix()}"
            artifact_root = root / "artifacts"
            repository = SQLiteAnalysisRepository(
                database_url,
                artifact_store=LocalFileArtifactStore(artifact_root),
            )
            orchestrator = build_default_orchestrator(
                repository=repository,
                settings=AppSettings(
                    storage_root=artifact_root,
                    database_url=database_url,
                ),
            )

            state = orchestrator.execute_experiment(request)
            persisted_state = repository.get(state.analysis_id)

            self.assertIsNotNone(persisted_state)
            self.assertTrue((root / "cfd_agent.db").exists())

            experiment_dir = artifact_root / "experiments" / state.analysis_id
            self.assertTrue((experiment_dir / "request.json").exists())
            self.assertTrue((experiment_dir / "state.json").exists())
            self.assertTrue((experiment_dir / "fusion" / "corrected_polar.json").exists())
            self.assertTrue((experiment_dir / "report" / "report.md").exists())
            self.assertTrue((experiment_dir / "report" / "report.json").exists())
            self.assertEqual(persisted_state.status, ExperimentStatus.COMPLETED)
            self.assertTrue(all(run.artifacts_uri for run in persisted_state.solver_runs))
            self.assertTrue(
                all(Path(run.artifacts_uri).exists() for run in persisted_state.solver_runs if run.artifacts_uri)
            )

    def test_runner_accepts_fake_execution_backend_without_orchestration_changes(self) -> None:
        """The runner should work with a fake backend through the execution seam."""
        request = make_request()
        analysis_id = "analysis-recording-backend"
        low_fidelity_result = LowFidelitySweepService(MockLowFidelitySolver()).run(analysis_id, request)
        selection = InitialHighFidelityAnchorSelector().select(
            analysis_id,
            request,
            low_fidelity_result,
        )
        repository = InMemoryAnalysisRepository()
        initial_state = ExperimentState(
            analysis_id=analysis_id,
            request=request,
            status=ExperimentStatus.RUNNING,
            current_stage="low_fidelity_complete",
            low_fidelity_polar=low_fidelity_result.raw_polar_curve,
        )
        repository.create(initial_state)

        backend = RecordingExecutionBackend()
        runner = HighFidelityRunner(repository=repository, backend=backend)
        updated_state, report = runner.run_initial_anchors(initial_state, selection)

        self.assertEqual(backend.calls, [(analysis_id, len(selection.selected_anchor_requests))])
        self.assertTrue(report.succeeded)
        self.assertEqual(report.backend_name, "recording")
        self.assertEqual(len(updated_state.high_fidelity_anchor_results), len(selection.selected_anchor_requests))

    def test_local_backend_prepares_work_root_and_injects_default_solver_setting(self) -> None:
        """The local HF backend should reserve a per-analysis work root without mutating input."""
        request = make_request()
        anchor_request = HFAnchorRequest(
            analysis_id="analysis-local-work-root",
            condition=FlightCondition(aoa_deg=4.0, mach=0.12, reynolds=1_200_000.0),
            selection_reason="test anchor",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            solver = CapturingLocalHighFidelitySolver()
            backend = LocalHighFidelityExecutionBackend(solver, work_root=temp_dir)

            result = backend.execute(
                analysis_id="analysis-local-work-root",
                request=request,
                anchor_requests=[anchor_request],
            )

            expected_work_root = Path(temp_dir).resolve() / "analysis-local-work-root"
            self.assertTrue(expected_work_root.exists())
            self.assertEqual(solver.requests[0].hf_solver.settings["work_root"], str(expected_work_root))
            self.assertNotIn("work_root", request.hf_solver.settings)
            self.assertEqual(len(result.anchor_results), 1)

    def test_slurm_backend_selection_is_explicitly_unsupported(self) -> None:
        """Selecting the Slurm backend should fail early with a clear message."""
        with self.assertRaises(NotImplementedError) as context:
            build_high_fidelity_execution_backend(
                AppSettings(hf_execution_backend="slurm"),
                solver=MockHighFidelitySolver(),
            )

        self.assertIn("not implemented yet", str(context.exception))

    def test_local_subprocess_backend_reports_actionable_failure_context(self) -> None:
        """Subprocess failures should include executable, return code, and output summaries."""
        request = make_request()
        anchor_request = HFAnchorRequest(
            analysis_id="analysis-subprocess-diagnostics",
            condition=FlightCondition(aoa_deg=4.0, mach=0.12, reynolds=1_200_000.0),
            selection_reason="diagnostics",
        )
        long_stderr = "stderr-segment " * 40
        long_stdout = "stdout-segment " * 40

        backend = LocalSubprocessHighFidelityExecutionBackend(
            executable=sys.executable,
            command_builder=lambda **kwargs: SolverCommand(
                executable=kwargs["executable"],
                arguments=[
                    "-c",
                    (
                        "import sys; "
                        f"sys.stderr.write({long_stderr!r}); "
                        f"sys.stdout.write({long_stdout!r}); "
                        "raise SystemExit(3)"
                    ),
                ],
                working_directory=kwargs["working_directory"],
                timeout_seconds=kwargs["timeout_seconds"],
                environment=kwargs["environment"],
            ),
            result_parser=lambda *args, **kwargs: None,
        )

        with self.assertRaises(SolverExecutionError) as context:
            backend.execute(
                analysis_id="analysis-subprocess-diagnostics",
                request=request,
                anchor_requests=[anchor_request],
            )

        message = str(context.exception)
        self.assertIn("subprocess backend failed", message)
        self.assertIn("cwd=", message)
        self.assertIn("return_code=3", message)
        self.assertIn(sys.executable, message)
        self.assertIn("stderr=", message)
        self.assertIn("stdout=", message)
        self.assertIn("...", message)

    def test_local_subprocess_backend_inherits_parent_environment(self) -> None:
        """Backend subprocesses should inherit parent env before backend and command overrides."""
        backend = LocalSubprocessHighFidelityExecutionBackend(
            executable=sys.executable,
            command_builder=lambda **kwargs: SolverCommand(
                executable=kwargs["executable"],
                arguments=[
                    "-c",
                    (
                        "import os, sys; "
                        "sys.stdout.write('|'.join(["
                        "os.getenv('CFD_AGENT_PARENT_ENV', ''), "
                        "os.getenv('CFD_AGENT_BACKEND_ENV', ''), "
                        "os.getenv('CFD_AGENT_COMMAND_ENV', ''), "
                        "os.getenv('CFD_AGENT_SHARED_ENV', '')]))"
                    ),
                ],
                working_directory=kwargs["working_directory"],
                timeout_seconds=kwargs["timeout_seconds"],
                environment={"CFD_AGENT_COMMAND_ENV": "command", "CFD_AGENT_SHARED_ENV": "command"},
            ),
            result_parser=lambda *args, **kwargs: None,
            environment={"CFD_AGENT_BACKEND_ENV": "backend", "CFD_AGENT_SHARED_ENV": "backend"},
        )
        command = backend.build_command(
            analysis_id="analysis-env",
            request=make_request(),
            anchor_requests=[],
        )

        original_parent = os.environ.get("CFD_AGENT_PARENT_ENV")
        original_shared = os.environ.get("CFD_AGENT_SHARED_ENV")
        os.environ["CFD_AGENT_PARENT_ENV"] = "parent"
        os.environ["CFD_AGENT_SHARED_ENV"] = "parent"
        try:
            output = backend.execute_subprocess(command)
        finally:
            if original_parent is None:
                os.environ.pop("CFD_AGENT_PARENT_ENV", None)
            else:
                os.environ["CFD_AGENT_PARENT_ENV"] = original_parent
            if original_shared is None:
                os.environ.pop("CFD_AGENT_SHARED_ENV", None)
            else:
                os.environ["CFD_AGENT_SHARED_ENV"] = original_shared

        self.assertEqual(
            output.stdout,
            "parent|backend|command|command",
        )

    def test_local_subprocess_backend_reports_timeout_context(self) -> None:
        """Timeout failures should include the executable, cwd, and timeout context."""
        backend = LocalSubprocessHighFidelityExecutionBackend(
            executable=sys.executable,
            command_builder=lambda **kwargs: SolverCommand(
                executable=kwargs["executable"],
                arguments=[
                    "-c",
                    (
                        "import sys, time; "
                        "sys.stdout.write('starting'); "
                        "sys.stdout.flush(); "
                        "time.sleep(0.5)"
                    ),
                ],
                working_directory=kwargs["working_directory"],
                timeout_seconds=0.1,
                environment=kwargs["environment"],
            ),
            result_parser=lambda *args, **kwargs: None,
        )
        command = backend.build_command(
            analysis_id="analysis-timeout",
            request=make_request(),
            anchor_requests=[],
        )

        with self.assertRaises(SolverExecutionError) as context:
            backend.execute_subprocess(command)

        message = str(context.exception)
        self.assertIn("subprocess backend failed", message)
        self.assertIn("timeout_seconds=0.1", message)
        self.assertIn("cwd=", message)
        self.assertIn(sys.executable, message)
        self.assertTrue(context.exception.timed_out)
        self.assertEqual(context.exception.timeout_seconds, 0.1)
