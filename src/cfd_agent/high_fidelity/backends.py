"""Execution backends for high-fidelity anchor evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
import subprocess
import time
from pathlib import Path
from typing import Callable, Sequence

from cfd_agent.domain import AnalysisRequest, HFAnchorRequest
from cfd_agent.settings import AppSettings
from cfd_agent.solvers import HighFidelitySolver, SolverAdapterResult
from cfd_agent.solvers.contracts import CapturedProcessOutput, SolverCommand


class HighFidelityExecutionBackend(ABC):
    """Backend interface for local and future remote HF execution."""

    name: str

    @abstractmethod
    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        """Execute the requested anchor points and return normalized results."""


class LocalHighFidelityExecutionBackend(HighFidelityExecutionBackend):
    """Local backend that delegates to the solver while reserving a local work root."""

    name = "local"

    def __init__(self, solver: HighFidelitySolver, work_root: str | Path | None = None) -> None:
        self._solver = solver
        self._work_root = Path(work_root) if work_root is not None else None

    def _prepare_analysis_work_root(self, analysis_id: str) -> Path | None:
        """Create a per-analysis work directory when a local work root is configured."""
        if self._work_root is None:
            return None

        root = self._work_root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        analysis_work_root = root / analysis_id
        analysis_work_root.mkdir(parents=True, exist_ok=True)
        return analysis_work_root

    @staticmethod
    def _inject_default_work_root(
        request: AnalysisRequest,
        analysis_work_root: Path | None,
    ) -> AnalysisRequest:
        """Pass a default work root into solver settings without mutating the caller request."""
        if analysis_work_root is None:
            return request

        hf_settings = dict(request.hf_solver.settings)
        hf_settings.setdefault("work_root", str(analysis_work_root))
        if hf_settings == request.hf_solver.settings:
            return request

        hf_solver = request.hf_solver.model_copy(update={"settings": hf_settings})
        return request.model_copy(update={"hf_solver": hf_solver}, deep=True)

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        """Execute the high-fidelity solver locally."""
        analysis_work_root = self._prepare_analysis_work_root(analysis_id)
        request_for_execution = self._inject_default_work_root(request, analysis_work_root)
        return self._solver.run_anchor_points(
            analysis_id=analysis_id,
            request=request_for_execution,
            anchor_requests=anchor_requests,
        )


class SubprocessHighFidelityExecutionBackend(HighFidelityExecutionBackend, ABC):
    """Shared subprocess execution support for future local wrappers."""

    name = "subprocess"

    def __init__(
        self,
        *,
        executable: str,
        timeout_seconds: float | None = None,
        working_directory: str | Path | None = None,
        environment: dict[str, str] | None = None,
    ) -> None:
        self.executable = executable
        self.timeout_seconds = timeout_seconds
        self.working_directory = str(working_directory) if working_directory is not None else None
        self.environment = dict(environment or {})

    def execute_subprocess(self, command: SolverCommand) -> CapturedProcessOutput:
        """Run a subprocess command and capture normalized output."""
        environment = self.environment.copy()
        environment.update(command.environment)

        start = time.perf_counter()
        completed = subprocess.run(
            [command.executable, *command.arguments],
            input=command.stdin_text,
            text=True,
            capture_output=True,
            cwd=command.working_directory,
            env=environment or None,
            timeout=command.timeout_seconds,
            check=False,
        )
        duration = time.perf_counter() - start
        output = CapturedProcessOutput(
            command=command,
            return_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_seconds=duration,
        )
        if completed.returncode != 0:
            msg = self._build_subprocess_error_message(
                executable=command.executable,
                return_code=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
            raise RuntimeError(msg)
        return output

    @staticmethod
    def _build_subprocess_error_message(
        *,
        executable: str,
        return_code: int,
        stdout: str,
        stderr: str,
    ) -> str:
        """Build a compact, actionable subprocess failure message."""
        message_parts = [
            f"subprocess backend failed: executable={executable}",
            f"return_code={return_code}",
        ]
        stderr_summary = SubprocessHighFidelityExecutionBackend._summarize_process_text(stderr)
        stdout_summary = SubprocessHighFidelityExecutionBackend._summarize_process_text(stdout)
        if stderr_summary:
            message_parts.append(f"stderr={stderr_summary}")
        if stdout_summary:
            message_parts.append(f"stdout={stdout_summary}")
        return ", ".join(message_parts)

    @staticmethod
    def _summarize_process_text(text: str, *, limit: int = 200) -> str:
        """Return one compact line of process output, truncated for readability."""
        compact = " ".join(text.split())
        if not compact:
            return ""
        if len(compact) <= limit:
            return compact
        return compact[: limit - 3] + "..."

    @abstractmethod
    def build_command(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverCommand:
        """Build the subprocess command for a job."""

    @abstractmethod
    def parse_output(
        self,
        output: CapturedProcessOutput,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        """Parse normalized subprocess output into a solver result."""

    def execute(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        """Execute the command and parse the normalized result."""
        command = self.build_command(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
        )
        output = self.execute_subprocess(command)
        return self.parse_output(
            output,
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
        )


class LocalSubprocessHighFidelityExecutionBackend(SubprocessHighFidelityExecutionBackend):
    """Concrete subprocess backend using injected command and parser callbacks."""

    name = "local-subprocess"

    def __init__(
        self,
        *,
        executable: str,
        command_builder: Callable[..., SolverCommand],
        result_parser: Callable[..., SolverAdapterResult],
        timeout_seconds: float | None = None,
        working_directory: str | Path | None = None,
        environment: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            executable=executable,
            timeout_seconds=timeout_seconds,
            working_directory=working_directory,
            environment=environment,
        )
        self._command_builder = command_builder
        self._result_parser = result_parser

    def build_command(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverCommand:
        return self._command_builder(
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
            executable=self.executable,
            timeout_seconds=self.timeout_seconds,
            working_directory=self.working_directory,
            environment=self.environment,
        )

    def parse_output(
        self,
        output: CapturedProcessOutput,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        return self._result_parser(
            output,
            analysis_id=analysis_id,
            request=request,
            anchor_requests=anchor_requests,
        )


class SlurmHighFidelityExecutionBackend(SubprocessHighFidelityExecutionBackend):
    """Explicit placeholder for a future Slurm-backed execution backend."""

    name = "slurm"

    def build_command(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverCommand:
        del analysis_id, request, anchor_requests
        raise NotImplementedError("Slurm command submission is not implemented yet.")

    def parse_output(
        self,
        output: CapturedProcessOutput,
        *,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        del output, analysis_id, request, anchor_requests
        raise NotImplementedError("Slurm high-fidelity execution is not implemented yet.")


def build_high_fidelity_execution_backend(
    settings: AppSettings,
    *,
    solver: HighFidelitySolver,
) -> HighFidelityExecutionBackend:
    """Build the configured HF execution backend without changing orchestration."""
    if settings.hf_execution_backend == "local":
        return LocalHighFidelityExecutionBackend(solver, work_root=settings.hf_work_root)
    if settings.hf_execution_backend == "slurm":
        msg = (
            "hf_execution_backend='slurm' is not implemented yet. "
            "Use hf_execution_backend='local' for the current mock-first workflow."
        )
        raise NotImplementedError(msg)
    msg = f"Unsupported hf_execution_backend: {settings.hf_execution_backend}"
    raise ValueError(msg)
