"""Tests for real-solver wrappers, routing, and conditional external integration."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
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
    SolverRunStatus,
    SolverSpec,
    VerificationPolicy,
)
from cfd_agent.high_fidelity import HighFidelityRunner, LocalHighFidelityExecutionBackend
from cfd_agent.settings import AppSettings
from cfd_agent.solvers import (
    CapturedProcessOutput,
    RoutedHighFidelitySolver,
    RoutedLowFidelitySolver,
    Su2HighFidelitySolver,
    XfoilLowFidelitySolver,
    build_high_fidelity_solver,
    build_low_fidelity_solver,
    collect_solver_adapter_statuses,
    parse_su2_history_record,
    SolverCommand,
    SolverExecutionError,
    parse_xfoil_polar_records,
)
from cfd_agent.storage import InMemoryAnalysisRepository


def make_request() -> AnalysisRequest:
    """Create a representative request for solver-path tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_deg=-4.0, stop_deg=8.0, step_deg=2.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(),
        verification_policy=VerificationPolicy(),
    )


class RealSolverPathTests(unittest.TestCase):
    """Verify real-wrapper parsing and request-aware solver routing."""

    class FakeSu2HighFidelitySolver(Su2HighFidelitySolver):
        """SU2 test double that writes synthetic history files into the case directory."""

        def __init__(self, *, fail_first_case: bool = False) -> None:
            super().__init__(executable_path="fake-su2")
            self._fail_first_case = fail_first_case
            self.working_directories: list[Path] = []

        def ensure_enabled(self) -> None:
            """Bypass environment gating for focused unit tests."""
            return

        def execute_command(self, command: SolverCommand) -> CapturedProcessOutput:
            working_directory = Path(str(command.working_directory)).resolve()
            self.working_directories.append(working_directory)
            (working_directory / "solver.log").write_text(
                "synthetic su2 log\n",
                encoding="utf-8",
            )
            if self._fail_first_case and len(self.working_directories) == 1:
                raise RuntimeError("synthetic su2 failure")

            history_path = working_directory / "history.csv"
            history_path.write_text(
                "ITER,CL,CD,CMz\n1,0.150,0.010,-0.020\n2,0.180,0.011,-0.021\n",
                encoding="utf-8",
            )
            return CapturedProcessOutput(
                command=command,
                return_code=0,
                stdout="synthetic su2 success",
                stderr="",
                duration_seconds=0.25,
            )

    class FakeXfoilLowFidelitySolver(XfoilLowFidelitySolver):
        """XFOIL test double that writes a deterministic polar into the working directory."""

        def __init__(self, *, fail: bool = False) -> None:
            super().__init__(executable_path="fake-xfoil")
            self._fail = fail
            self.working_directories: list[Path] = []

        def ensure_enabled(self) -> None:
            """Bypass environment gating for focused unit tests."""
            return

        def execute_command(self, command: SolverCommand) -> CapturedProcessOutput:
            working_directory = Path(str(command.working_directory)).resolve()
            self.working_directories.append(working_directory)
            if self._fail:
                raise SolverExecutionError(
                    "synthetic xfoil failure",
                    command=command,
                    return_code=2,
                    stdout="synthetic xfoil stdout",
                    stderr="synthetic xfoil stderr",
                )

            (working_directory / "xfoil_polar.txt").write_text(
                (
                    "aoa_deg,cl,cd,cm\n"
                    "-4.0,-0.24,0.012,-0.030\n"
                    "-2.0,-0.10,0.010,-0.035\n"
                    "0.0,0.05,0.009,-0.040\n"
                    "2.0,0.20,0.010,-0.045\n"
                    "4.0,0.36,0.013,-0.050\n"
                    "6.0,0.48,0.018,-0.055\n"
                    "8.0,0.55,0.028,-0.060\n"
                ),
                encoding="utf-8",
            )
            return CapturedProcessOutput(
                command=command,
                return_code=0,
                stdout="synthetic xfoil stdout",
                stderr="synthetic xfoil stderr",
                duration_seconds=0.2,
            )

    def test_parse_xfoil_polar_records_from_standard_table(self) -> None:
        """XFOIL polar tables should parse into normalized records."""
        text = """
            XFOIL Version 6.99

             alpha      CL        CD       CDp       CM    Top_Xtr  Bot_Xtr
            ---------------------------------------------------------------
             -2.000   -0.1612   0.00811   0.00400  -0.0410   0.9500   0.6100
              0.000    0.0415   0.00795   0.00390  -0.0418   0.9300   0.5800
              4.000    0.4520   0.01042   0.00510  -0.0462   0.7200   0.3000
        """

        records = parse_xfoil_polar_records(text)

        self.assertEqual(len(records), 3)
        self.assertAlmostEqual(records[1].aoa_deg, 0.0)
        self.assertAlmostEqual(records[2].cl, 0.4520)
        self.assertAlmostEqual(records[0].cm, -0.0410)

    def test_xfoil_uses_shared_subprocess_error_path(self) -> None:
        """Real adapter subprocess helpers should surface actionable diagnostics consistently."""
        solver = XfoilLowFidelitySolver(executable_path=sys.executable)
        solver.ensure_enabled = lambda: None
        with tempfile.TemporaryDirectory() as temp_dir:
            command = SolverCommand(
                executable=sys.executable,
                arguments=[
                    "-c",
                    (
                        "import sys; "
                        "sys.stdout.write('adapter stdout'); "
                        "sys.stderr.write('adapter stderr'); "
                        "raise SystemExit(4)"
                    ),
                ],
                working_directory=temp_dir,
            )

            with self.assertRaises(SolverExecutionError) as context:
                solver.execute_command(command)

        message = str(context.exception)
        self.assertIn("xfoil subprocess failed", message)
        self.assertIn("return_code=4", message)
        self.assertIn(f"cwd={temp_dir}", message)
        self.assertIn("stderr=adapter stderr", message)
        self.assertIn("stdout=adapter stdout", message)

    def test_parse_su2_history_record_from_csv(self) -> None:
        """SU2 history CSV rows should parse using common coefficient headers."""
        text = """ITER,CL,CD,CMz\n1,0.15,0.010,-0.020\n2,0.18,0.011,-0.021\n"""

        record = parse_su2_history_record(text, aoa_deg=3.5)

        self.assertAlmostEqual(record.aoa_deg, 3.5)
        self.assertAlmostEqual(record.cl, 0.18)
        self.assertAlmostEqual(record.cd, 0.011)
        self.assertAlmostEqual(record.cm, -0.021)

    def test_collect_solver_statuses_reports_mock_and_external_adapters(self) -> None:
        """Local validation should report both mock and optional real adapters."""
        statuses = collect_solver_adapter_statuses(AppSettings())
        by_name = {status.adapter_name: status for status in statuses}

        self.assertIn("mock-lf", by_name)
        self.assertIn("xfoil", by_name)
        self.assertIn("mock-hf", by_name)
        self.assertIn("su2", by_name)
        self.assertEqual(by_name["mock-lf"].mode, "mock")
        self.assertEqual(by_name["xfoil"].mode, "external")

    def test_routed_solvers_delegate_to_requested_mock_adapters(self) -> None:
        """Request-aware routing should preserve the current mock-only default path."""
        request = make_request()
        settings = AppSettings()
        anchor_requests = [
            HFAnchorRequest(
                analysis_id="analysis-test",
                condition=request.operating_point.model_copy(update={"aoa_deg": 2.0}),
                selection_reason="test",
            )
        ]

        lf_result = RoutedLowFidelitySolver(settings).run_sweep("analysis-test", request)
        hf_result = RoutedHighFidelitySolver(settings).run_anchor_points(
            "analysis-test",
            request,
            anchor_requests,
        )

        self.assertEqual(lf_result.solver_name, "mock-lf")
        self.assertEqual(hf_result.solver_name, "mock-hf")

    def test_su2_uses_configured_work_root_and_persists_artifacts(self) -> None:
        """Configured SU2 work roots should produce stable case directories and artifacts."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            template_path = temp_root / "base.cfg"
            template_path.write_text("AOA = {{AOA_DEG}}\nCONV_FILENAME = {{HISTORY_FILENAME}}\n", encoding="utf-8")
            work_root = temp_root / "hf_cases"
            request = make_request().model_copy(
                update={
                    "hf_solver": SolverSpec(
                        fidelity=Fidelity.HIGH,
                        adapter_name="su2",
                        settings={
                            "config_template": str(template_path),
                            "work_root": str(work_root),
                        },
                    )
                }
            )
            anchor_requests = [
                HFAnchorRequest(
                    analysis_id="analysis-test",
                    condition=request.operating_point.model_copy(update={"aoa_deg": aoa}),
                    selection_reason="su2-test",
                )
                for aoa in (2.0, 4.0)
            ]

            solver = self.FakeSu2HighFidelitySolver()
            result = solver.run_anchor_points("analysis-test", request, anchor_requests)

            self.assertEqual(len(result.anchor_results), 2)
            self.assertTrue(all(path.exists() for path in solver.working_directories))
            self.assertTrue(
                all(path.is_relative_to(work_root.resolve()) for path in solver.working_directories)
            )
            self.assertTrue(
                all(Path(run.artifacts_uri).exists() for run in result.solver_runs if run.artifacts_uri)
            )
            self.assertTrue(
                all(Path(run.artifacts_uri).resolve().is_relative_to(work_root.resolve()) for run in result.solver_runs if run.artifacts_uri)
            )

    def test_su2_artifacts_persist_without_explicit_work_root(self) -> None:
        """SU2 should still leave behind debuggable artifacts when no work root is configured."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            template_path = temp_root / "base.cfg"
            template_path.write_text("AOA = {{AOA_DEG}}\nCONV_FILENAME = {{HISTORY_FILENAME}}\n", encoding="utf-8")
            request = make_request().model_copy(
                update={
                    "hf_solver": SolverSpec(
                        fidelity=Fidelity.HIGH,
                        adapter_name="su2",
                        settings={"config_template": str(template_path)},
                    )
                }
            )
            anchor_requests = [
                HFAnchorRequest(
                    analysis_id="analysis-test",
                    condition=request.operating_point.model_copy(update={"aoa_deg": 2.0}),
                    selection_reason="su2-test",
                )
            ]

            solver = self.FakeSu2HighFidelitySolver()
            result = solver.run_anchor_points("analysis-test", request, anchor_requests)
            artifact_paths = [Path(run.artifacts_uri).resolve() for run in result.solver_runs if run.artifacts_uri]

            self.assertEqual(len(result.anchor_results), 1)
            self.assertTrue(all(path.exists() for path in artifact_paths))

            for artifact_path in artifact_paths:
                shutil.rmtree(artifact_path.parent, ignore_errors=True)

    def test_su2_failure_preserves_artifact_directory_when_work_root_is_configured(self) -> None:
        """Failed SU2 cases should keep their case directories for debugging when possible."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            template_path = temp_root / "base.cfg"
            template_path.write_text("AOA = {{AOA_DEG}}\nCONV_FILENAME = {{HISTORY_FILENAME}}\n", encoding="utf-8")
            work_root = temp_root / "hf_cases"
            request = make_request().model_copy(
                update={
                    "hf_solver": SolverSpec(
                        fidelity=Fidelity.HIGH,
                        adapter_name="su2",
                        settings={
                            "config_template": str(template_path),
                            "work_root": str(work_root),
                        },
                    )
                }
            )
            anchor_requests = [
                HFAnchorRequest(
                    analysis_id="analysis-test",
                    condition=request.operating_point.model_copy(update={"aoa_deg": aoa}),
                    selection_reason="su2-test",
                )
                for aoa in (2.0, 4.0)
            ]

            solver = self.FakeSu2HighFidelitySolver(fail_first_case=True)
            result = solver.run_anchor_points("analysis-test", request, anchor_requests)

            failed_runs = [run for run in result.solver_runs if run.status == SolverRunStatus.FAILED]
            succeeded_runs = [run for run in result.solver_runs if run.status == SolverRunStatus.SUCCEEDED]

            self.assertEqual(len(failed_runs), 1)
            self.assertEqual(len(succeeded_runs), 1)
            self.assertTrue(Path(failed_runs[0].artifacts_uri).exists())
            self.assertIn("synthetic su2 failure", failed_runs[0].error_message or "")

    def test_xfoil_persistent_work_root_preserves_artifacts(self) -> None:
        """Configured XFOIL work roots should keep reproducible artifacts after the run."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            work_root = temp_root / "lf_cases"
            request = make_request().model_copy(
                update={
                    "lf_solver": SolverSpec(
                        fidelity=Fidelity.LOW,
                        adapter_name="xfoil",
                        settings={"work_root": str(work_root)},
                    )
                }
            )

            solver = self.FakeXfoilLowFidelitySolver()
            result = solver.run_sweep("analysis-test", request)

            artifact_path = Path(str(result.solver_runs[0].artifacts_uri))
            self.assertTrue(artifact_path.exists())
            self.assertTrue(artifact_path.resolve().is_relative_to(work_root.resolve()))
            self.assertTrue((artifact_path / "xfoil.in").exists())
            self.assertTrue((artifact_path / "xfoil_polar.txt").exists())
            self.assertTrue((artifact_path / "stdout.txt").exists())
            self.assertTrue((artifact_path / "stderr.txt").exists())

    def test_xfoil_temp_mode_keeps_lightweight_behavior(self) -> None:
        """Without a configured work root, XFOIL should not attach a persistent artifact path."""
        request = make_request().model_copy(
            update={
                "lf_solver": SolverSpec(
                    fidelity=Fidelity.LOW,
                    adapter_name="xfoil",
                )
            }
        )

        solver = self.FakeXfoilLowFidelitySolver()
        result = solver.run_sweep("analysis-test", request)

        self.assertIsNone(result.solver_runs[0].artifacts_uri)
        self.assertEqual(len(solver.working_directories), 1)
        self.assertFalse(solver.working_directories[0].exists())

    def test_hf_runner_persists_su2_artifacts_and_selection_metadata(self) -> None:
        """The HF workflow should keep stable SU2 artifacts and traceable anchor metadata."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            template_path = temp_root / "base.cfg"
            template_path.write_text("AOA = {{AOA_DEG}}\nCONV_FILENAME = {{HISTORY_FILENAME}}\n", encoding="utf-8")
            work_root = temp_root / "hf_cases"
            request = make_request().model_copy(
                update={
                    "hf_solver": SolverSpec(
                        fidelity=Fidelity.HIGH,
                        adapter_name="su2",
                        settings={
                            "config_template": str(template_path),
                        },
                    )
                }
            )
            anchor_requests = [
                HFAnchorRequest(
                    analysis_id="analysis-test",
                    condition=request.operating_point.model_copy(update={"aoa_deg": 2.0}),
                    iteration_index=1,
                    selection_score=0.87,
                    selection_rationale=["near a likely stall-onset region", "high uncertainty"],
                    source_policy_name="dynamic_fidelity_indicator",
                    selection_reason="adaptive_refinement:near a likely stall-onset region; high uncertainty",
                )
            ]
            repository = InMemoryAnalysisRepository()
            state = ExperimentState(
                analysis_id="analysis-test",
                request=request,
                status=ExperimentStatus.RUNNING,
                current_stage="ready_for_hf",
            )
            repository.create(state)

            runner = HighFidelityRunner(
                repository=repository,
                backend=LocalHighFidelityExecutionBackend(
                    self.FakeSu2HighFidelitySolver(),
                    work_root=work_root,
                ),
            )

            updated_state, report = runner.run_anchor_batch(
                state=state,
                anchor_requests=anchor_requests,
            )

            self.assertTrue(report.succeeded)
            self.assertEqual(len(updated_state.high_fidelity_anchor_results), 1)
            anchor_result = updated_state.high_fidelity_anchor_results[0]
            self.assertEqual(anchor_result.anchor_request.iteration_index, 1)
            self.assertAlmostEqual(anchor_result.anchor_request.selection_score, 0.87)
            self.assertEqual(anchor_result.anchor_request.selection_rationale, anchor_requests[0].selection_rationale)
            self.assertEqual(anchor_result.anchor_request.source_policy_name, "dynamic_fidelity_indicator")
            self.assertIsNotNone(anchor_result.run_metadata.artifacts_uri)
            self.assertTrue(Path(str(anchor_result.run_metadata.artifacts_uri)).exists())
            self.assertTrue(
                Path(str(anchor_result.run_metadata.artifacts_uri)).resolve().is_relative_to(work_root.resolve())
            )

    @unittest.skipUnless(
        XfoilLowFidelitySolver().is_enabled() and XfoilLowFidelitySolver().executable_exists(),
        "XFOIL is not enabled or not installed.",
    )
    def test_xfoil_subprocess_smoke_when_available(self) -> None:
        """Run a tiny XFOIL sweep only when the local executable is available."""
        request = make_request().model_copy(
            update={
                "lf_solver": SolverSpec(
                    fidelity=Fidelity.LOW,
                    adapter_name="xfoil",
                    timeout_seconds=30.0,
                )
            }
        )

        result = build_low_fidelity_solver(AppSettings(), "xfoil").run_sweep("analysis-test", request)

        self.assertGreaterEqual(len(result.polar_curve.points), 3)

    @unittest.skipUnless(
        build_high_fidelity_solver(AppSettings(), "su2").is_enabled()
        and build_high_fidelity_solver(AppSettings(), "su2").executable_exists()
        and os.getenv("CFD_AGENT_SU2_CONFIG_TEMPLATE"),
        "SU2 is not enabled or its config template is unavailable.",
    )
    def test_su2_subprocess_smoke_when_available(self) -> None:
        """Run one small SU2 anchor only when the local executable and template are available."""
        template_path = Path(str(os.environ["CFD_AGENT_SU2_CONFIG_TEMPLATE"]))
        if not template_path.exists():
            self.skipTest("SU2 config template path does not exist.")

        request = make_request().model_copy(
            update={
                "hf_solver": SolverSpec(
                    fidelity=Fidelity.HIGH,
                    adapter_name="su2",
                    timeout_seconds=120.0,
                    settings={"config_template": str(template_path)},
                )
            }
        )
        anchor_request = [
            HFAnchorRequest(
                analysis_id="analysis-test",
                condition=request.operating_point.model_copy(update={"aoa_deg": 2.0}),
                selection_reason="su2-smoke",
            )
        ]

        result = build_high_fidelity_solver(AppSettings(), "su2").run_anchor_points(
            "analysis-test",
            request,
            anchor_request,
        )
        self.assertEqual(result.solver_name, "su2")
