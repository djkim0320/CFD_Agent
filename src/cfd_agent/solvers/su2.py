"""Optional real SU2 subprocess integration with explicit config templating."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Sequence
from uuid import uuid4

from cfd_agent.domain import (
    AerodynamicCoefficients,
    AnalysisRequest,
    Fidelity,
    HFAnchorRequest,
    HFAnchorResult,
    PolarCurve,
    PolarPoint,
    SampleSource,
    SolverRunMetadata,
    SolverRunStatus,
)
from cfd_agent.solvers.base import HighFidelitySolver, SubprocessSolverAdapter
from cfd_agent.solvers.contracts import CapturedProcessOutput, SolverAdapterResult, SolverCommand
from cfd_agent.solvers.parsers import (
    build_high_fidelity_result,
    parse_csv_polar_records,
    parse_su2_history_record,
)


class Su2HighFidelitySolver(SubprocessSolverAdapter, HighFidelitySolver):
    """Subprocess-backed SU2 adapter for anchor-point evaluations."""

    name = "su2"
    enabled_env_var = "CFD_AGENT_ENABLE_SU2"
    executable_env_var = "CFD_AGENT_SU2_BIN"
    executable_name = "SU2_CFD"

    def __init__(self, version: str = "external", executable_path: str | None = None) -> None:
        SubprocessSolverAdapter.__init__(self, version=version, executable_path=executable_path)

    def describe(self) -> str:
        """Describe the real SU2 integration path."""
        return "Environment-gated SU2 subprocess adapter"

    def run_anchor_points(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        """Execute one SU2 case per anchor using a template config."""
        self.ensure_enabled()
        if not anchor_requests:
            msg = "anchor_requests must not be empty"
            raise ValueError(msg)

        template_path = self._resolve_template_path(request)
        timeout_seconds = request.hf_solver.timeout_seconds
        history_filename = str(
            request.hf_solver.settings.get("history_filename")
            or os.getenv("CFD_AGENT_SU2_HISTORY_FILENAME")
            or "history.csv"
        )

        points: list[PolarPoint] = []
        run_records: list[SolverRunMetadata] = []
        anchor_results: list[HFAnchorResult] = []
        base_directory = self._prepare_batch_directory(
            analysis_id=analysis_id,
            request=request,
        )
        for index, anchor_request in enumerate(anchor_requests):
            case_directory = base_directory / f"anchor_{index:03d}"
            case_directory.mkdir(parents=True, exist_ok=True)
            config_path = case_directory / "config.cfg"
            history_path = case_directory / history_filename
            self._write_case_config(
                template_path=template_path,
                request=request,
                anchor_request=anchor_request,
                config_path=config_path,
                history_filename=history_filename,
            )
            run_id = f"{analysis_id}-{self.name}-hf-{index:03d}"
            try:
                command = self.build_command(
                    request=request,
                    anchor_request=anchor_request,
                    config_path=config_path,
                    working_directory=case_directory,
                    timeout_seconds=timeout_seconds,
                )
                process_output = self.execute_command(command)
                if not history_path.exists():
                    msg = f"SU2 history file was not produced: {history_path}"
                    raise FileNotFoundError(msg)

                record = parse_su2_history_record(
                    history_path.read_text(encoding="utf-8"),
                    aoa_deg=anchor_request.condition.aoa_deg,
                )
            except Exception as exc:
                run_records.append(
                    SolverRunMetadata(
                        run_id=run_id,
                        analysis_id=analysis_id,
                        solver_name=self.name,
                        solver_version=self.version,
                        fidelity=Fidelity.HIGH,
                        status=SolverRunStatus.FAILED,
                        condition=anchor_request.condition,
                        iteration_index=anchor_request.iteration_index,
                        artifacts_uri=str(case_directory),
                        error_message=str(exc),
                        settings_snapshot=request.hf_solver.settings,
                    )
                )
                continue

            point = PolarPoint(
                condition=anchor_request.condition,
                coefficients=AerodynamicCoefficients(
                    cl=record.cl,
                    cd=record.cd,
                    cm=record.cm,
                ),
                source=SampleSource.HIGH_FIDELITY,
                run_id=run_id,
            )
            run_metadata = SolverRunMetadata(
                run_id=run_id,
                analysis_id=analysis_id,
                solver_name=self.name,
                solver_version=self.version,
                fidelity=Fidelity.HIGH,
                status=SolverRunStatus.SUCCEEDED,
                condition=anchor_request.condition,
                iteration_index=anchor_request.iteration_index,
                wall_time_seconds=process_output.duration_seconds,
                artifacts_uri=str(case_directory),
                settings_snapshot=request.hf_solver.settings,
            )
            points.append(point)
            run_records.append(run_metadata)
            anchor_results.append(
                HFAnchorResult(
                    anchor_request=anchor_request,
                    run_metadata=run_metadata,
                    polar_point=point,
                )
            )

        return SolverAdapterResult(
            solver_name=self.name,
            solver_version=self.version,
            fidelity=Fidelity.HIGH,
            source=SampleSource.HIGH_FIDELITY,
            requested_aoa_deg=[point.condition.aoa_deg for point in points],
            polar_curve=PolarCurve(
                source=SampleSource.HIGH_FIDELITY,
                label=f"{self.name} anchors",
                points=points,
            ),
            solver_runs=run_records,
            anchor_results=anchor_results,
        )

    def parse_process_output(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
        process_output: CapturedProcessOutput,
    ) -> SolverAdapterResult:
        """Parse CSV-like output for adapter contract tests and simple wrappers."""
        records = parse_csv_polar_records(process_output.stdout)
        return build_high_fidelity_result(
            analysis_id=analysis_id,
            request=request,
            solver_name=self.name,
            solver_version=self.version,
            anchor_requests=anchor_requests,
            records=records,
            wall_time_seconds_per_anchor=max(process_output.duration_seconds, 0.2),
            captured_output=process_output,
        )

    def build_command(
        self,
        *,
        request: AnalysisRequest,
        anchor_request: HFAnchorRequest,
        config_path: Path,
        working_directory: Path,
        timeout_seconds: float | None,
    ) -> SolverCommand:
        """Build the SU2_CFD command for one anchor case."""
        del request, anchor_request
        return SolverCommand(
            executable=self.resolve_executable(),
            arguments=[str(config_path.name)],
            working_directory=str(working_directory),
            timeout_seconds=timeout_seconds,
        )

    @staticmethod
    def _prepare_batch_directory(
        *,
        analysis_id: str,
        request: AnalysisRequest,
    ) -> Path:
        """Return a persistent batch directory for one SU2 anchor execution call."""
        configured_root = request.hf_solver.settings.get("work_root")
        if configured_root is not None:
            root = Path(str(configured_root)).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            batch_directory = root / f"su2_batch_{uuid4().hex[:8]}"
        else:
            batch_directory = Path(tempfile.mkdtemp(prefix=f"cfd-agent-su2-{analysis_id}-"))

        batch_directory.mkdir(parents=True, exist_ok=True)
        return batch_directory

    @staticmethod
    def _resolve_template_path(request: AnalysisRequest) -> Path:
        """Resolve the required SU2 config template from request settings or environment."""
        raw_path = (
            request.hf_solver.settings.get("config_template")
            or os.getenv("CFD_AGENT_SU2_CONFIG_TEMPLATE")
        )
        if raw_path is None:
            msg = (
                "SU2 requires hf_solver.settings['config_template'] or "
                "CFD_AGENT_SU2_CONFIG_TEMPLATE pointing to a base SU2 config."
            )
            raise ValueError(msg)

        template_path = Path(str(raw_path)).expanduser().resolve()
        if not template_path.exists():
            msg = f"SU2 config template was not found: {template_path}"
            raise FileNotFoundError(msg)
        return template_path

    @staticmethod
    def _write_case_config(
        *,
        template_path: Path,
        request: AnalysisRequest,
        anchor_request: HFAnchorRequest,
        config_path: Path,
        history_filename: str,
    ) -> None:
        """Render a per-anchor SU2 config by replacing placeholders or appending overrides."""
        template_text = template_path.read_text(encoding="utf-8")
        replacements = {
            "{{AOA_DEG}}": f"{anchor_request.condition.aoa_deg:.6f}",
            "{{MACH}}": f"{anchor_request.condition.mach:.6f}",
            "{{REYNOLDS}}": f"{anchor_request.condition.reynolds:.6f}",
            "{{NCRIT}}": f"{anchor_request.condition.ncrit:.6f}",
            "{{HISTORY_FILENAME}}": history_filename,
        }
        rendered_text = template_text
        placeholder_used = False
        for placeholder, value in replacements.items():
            if placeholder in rendered_text:
                rendered_text = rendered_text.replace(placeholder, value)
                placeholder_used = True

        if not placeholder_used:
            rendered_text = rendered_text.rstrip() + "\n"
            rendered_text += "\n".join(
                [
                    f"AOA = {anchor_request.condition.aoa_deg:.6f}",
                    f"MACH_NUMBER = {anchor_request.condition.mach:.6f}",
                    f"REYNOLDS_NUMBER = {anchor_request.condition.reynolds:.6f}",
                    "HISTORY_OUTPUT = CSV",
                    f"CONV_FILENAME = {Path(history_filename).stem}",
                ]
            )
            rendered_text += "\n"

        extra_overrides = request.hf_solver.settings.get("config_overrides")
        if isinstance(extra_overrides, dict):
            override_lines = [f"{key} = {value}" for key, value in extra_overrides.items()]
            rendered_text = rendered_text.rstrip() + "\n" + "\n".join(override_lines) + "\n"

        config_path.write_text(rendered_text, encoding="utf-8")
