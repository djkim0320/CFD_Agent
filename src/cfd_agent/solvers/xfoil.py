"""Optional real XFOIL subprocess integration with mock-safe gating."""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from cfd_agent.domain import AnalysisRequest, AirfoilGeometryParameters
from cfd_agent.solvers.base import LowFidelitySolver, SolverExecutionError, SubprocessSolverAdapter
from cfd_agent.solvers.contracts import CapturedProcessOutput, SolverAdapterResult, SolverCommand
from cfd_agent.solvers.parsers import (
    build_low_fidelity_result,
    parse_csv_polar_records,
    parse_xfoil_polar_records,
)


class XfoilLowFidelitySolver(SubprocessSolverAdapter, LowFidelitySolver):
    """Subprocess-backed XFOIL adapter using standard batch polar generation."""

    name = "xfoil"
    enabled_env_var = "CFD_AGENT_ENABLE_XFOIL"
    executable_env_var = "CFD_AGENT_XFOIL_BIN"
    executable_name = "xfoil"

    def __init__(self, version: str = "external", executable_path: str | None = None) -> None:
        SubprocessSolverAdapter.__init__(self, version=version, executable_path=executable_path)

    def describe(self) -> str:
        """Describe the real XFOIL integration path."""
        return "Environment-gated XFOIL subprocess adapter"

    def build_command(
        self,
        request: AnalysisRequest,
        *,
        working_directory: str,
        polar_filename: str,
    ) -> SolverCommand:
        """Build an XFOIL batch command for a full polar sweep."""
        script = self._build_input_script(
            request=request,
            polar_filename=polar_filename,
        )
        return SolverCommand(
            executable=self.resolve_executable(),
            working_directory=working_directory,
            stdin_text=script,
            timeout_seconds=request.lf_solver.timeout_seconds,
        )

    def parse_process_output(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        process_output: CapturedProcessOutput,
        *,
        polar_text: str | None = None,
        artifacts_uri: str | None = None,
    ) -> SolverAdapterResult:
        """Parse either XFOIL polar text or a fallback CSV-like output."""
        records = self._parse_output_text((polar_text or "").strip() or process_output.stdout)
        return build_low_fidelity_result(
            analysis_id=analysis_id,
            request=request,
            solver_name=self.name,
            solver_version=self.version,
            records=records,
            wall_time_seconds=process_output.duration_seconds,
            captured_output=process_output,
            artifacts_uri=artifacts_uri,
        )

    def run_sweep(self, analysis_id: str, request: AnalysisRequest) -> SolverAdapterResult:
        """Execute XFOIL if enabled and available, otherwise fail with guidance."""
        configured_work_root = self._resolve_work_root(request)
        if configured_work_root is not None:
            working_directory = configured_work_root / f"xfoil_sweep_{uuid4().hex[:8]}"
            working_directory.mkdir(parents=True, exist_ok=True)
            return self._run_sweep_in_directory(
                analysis_id=analysis_id,
                request=request,
                working_directory=working_directory,
                persist_artifacts=True,
            )

        with tempfile.TemporaryDirectory(prefix="cfd-agent-xfoil-") as temp_dir:
            return self._run_sweep_in_directory(
                analysis_id=analysis_id,
                request=request,
                working_directory=Path(temp_dir),
                persist_artifacts=False,
            )

    def _run_sweep_in_directory(
        self,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        working_directory: Path,
        persist_artifacts: bool,
    ) -> SolverAdapterResult:
        """Execute one XFOIL sweep in the provided working directory."""
        polar_path = working_directory / "xfoil_polar.txt"
        command = self.build_command(
            request,
            working_directory=str(working_directory),
            polar_filename=polar_path.name,
        )
        if command.stdin_text is not None:
            (working_directory / "xfoil.in").write_text(command.stdin_text, encoding="utf-8")

        try:
            process_output = self.execute_command(command)
        except SolverExecutionError as exc:
            if persist_artifacts:
                self._write_process_logs(
                    working_directory=working_directory,
                    stdout=exc.stdout,
                    stderr=exc.stderr,
                )
            raise

        if persist_artifacts:
            self._write_process_logs(
                working_directory=working_directory,
                stdout=process_output.stdout,
                stderr=process_output.stderr,
            )

        polar_text = polar_path.read_text(encoding="utf-8") if polar_path.exists() else ""
        return self.parse_process_output(
            analysis_id,
            request,
            process_output,
            polar_text=polar_text,
            artifacts_uri=str(working_directory) if persist_artifacts else None,
        )

    @staticmethod
    def _resolve_work_root(request: AnalysisRequest) -> Path | None:
        """Resolve the optional persistent XFOIL work root."""
        raw_path = (
            request.lf_solver.settings.get("work_root")
            or os.getenv("CFD_AGENT_XFOIL_WORK_ROOT")
        )
        if raw_path is None:
            return None
        work_root = Path(str(raw_path)).expanduser().resolve()
        work_root.mkdir(parents=True, exist_ok=True)
        return work_root

    @staticmethod
    def _write_process_logs(
        *,
        working_directory: Path,
        stdout: str,
        stderr: str,
    ) -> None:
        """Persist captured XFOIL logs for reproducibility and debugging."""
        (working_directory / "stdout.txt").write_text(stdout, encoding="utf-8")
        (working_directory / "stderr.txt").write_text(stderr, encoding="utf-8")

    @classmethod
    def _build_input_script(
        cls,
        *,
        request: AnalysisRequest,
        polar_filename: str,
    ) -> str:
        """Render a minimal XFOIL batch script for one AoA sweep."""
        geometry_lines = cls._build_geometry_commands(request.geometry)
        sweep = request.aoa_sweep
        iteration_count = int(request.lf_solver.settings.get("iteration_limit", 100))
        lines = [
            *geometry_lines,
            "OPER",
            f"VISC {request.operating_point.reynolds:.6f}",
            f"MACH {request.operating_point.mach:.6f}",
            f"ITER {iteration_count}",
            "PACC",
            polar_filename,
            "",
            (
                f"ASEQ {sweep.start_aoa_deg:.6f} "
                f"{sweep.stop_aoa_deg:.6f} {sweep.step_aoa_deg:.6f}"
            ),
            "PACC",
            "",
            "QUIT",
        ]
        return "\n".join(lines) + "\n"

    @classmethod
    def _build_geometry_commands(cls, geometry: AirfoilGeometryParameters) -> list[str]:
        """Return XFOIL commands that load a NACA airfoil or explicit coordinates."""
        naca_code = cls._derive_naca_code(geometry)
        if naca_code is not None:
            return [f"NACA {naca_code}"]

        if geometry.coordinates_uri is None:
            msg = (
                "XFOIL requires either a NACA-style airfoil name such as 'naca2412' "
                "or geometry.coordinates_uri pointing to a local coordinate file."
            )
            raise ValueError(msg)

        coordinate_path = Path(geometry.coordinates_uri).expanduser().resolve()
        if not coordinate_path.exists():
            msg = f"XFOIL coordinate file was not found: {coordinate_path}"
            raise FileNotFoundError(msg)

        return [
            f"LOAD {coordinate_path}",
            geometry.name,
            "PANE",
        ]

    @staticmethod
    def _derive_naca_code(geometry: AirfoilGeometryParameters) -> str | None:
        """Extract a NACA code from the geometry name when possible."""
        match = re.fullmatch(r"\s*naca[-_\s]*([0-9]{4,5})\s*", geometry.name, flags=re.IGNORECASE)
        if match is None:
            return None
        return match.group(1)

    @staticmethod
    def _parse_output_text(text: str):
        """Parse real XFOIL polar tables or wrapper-generated CSV text."""
        try:
            return parse_xfoil_polar_records(text)
        except ValueError:
            return parse_csv_polar_records(text)
