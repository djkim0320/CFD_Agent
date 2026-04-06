"""Solver adapter interfaces and shared subprocess helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Sequence

from cfd_agent.domain import AnalysisRequest, Fidelity, HFAnchorRequest
from cfd_agent.solvers.contracts import CapturedProcessOutput, SolverAdapterResult, SolverCommand


def env_flag_is_enabled(value: str | None) -> bool:
    """Interpret a truthy environment variable value."""
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


class AdapterDisabledError(RuntimeError):
    """Raised when a subprocess-backed adapter is not explicitly enabled."""


class SolverExecutionError(RuntimeError):
    """Raised when a subprocess-backed adapter exits unsuccessfully."""

    def __init__(
        self,
        message: str,
        *,
        command: SolverCommand | None = None,
        return_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        duration_seconds: float | None = None,
        timed_out: bool = False,
        timeout_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.command = command
        self.return_code = return_code
        self.stdout = stdout
        self.stderr = stderr
        self.duration_seconds = duration_seconds
        self.timed_out = timed_out
        self.timeout_seconds = timeout_seconds


def merge_process_environment(*overrides: Mapping[str, str] | None) -> dict[str, str]:
    """Inherit the parent environment before layering optional overrides."""
    environment = os.environ.copy()
    for override in overrides:
        if override:
            environment.update({key: str(value) for key, value in override.items()})
    return environment


def summarize_process_text(text: str, *, limit: int = 200) -> str:
    """Return one compact line of process output, truncated for readability."""
    compact = " ".join(text.split())
    if not compact:
        return ""
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def build_subprocess_error_message(
    command: SolverCommand,
    *,
    error_prefix: str,
    return_code: int | None = None,
    timeout_seconds: float | None = None,
    stdout: str = "",
    stderr: str = "",
) -> str:
    """Build a compact, actionable subprocess failure message."""
    message_parts = [
        error_prefix,
        f"executable={command.executable}",
        f"cwd={command.working_directory or os.getcwd()}",
    ]
    if return_code is not None:
        message_parts.append(f"return_code={return_code}")
    if timeout_seconds is not None:
        message_parts.append(f"timeout_seconds={timeout_seconds:g}")
    stderr_summary = summarize_process_text(stderr)
    stdout_summary = summarize_process_text(stdout)
    if stderr_summary:
        message_parts.append(f"stderr={stderr_summary}")
    if stdout_summary:
        message_parts.append(f"stdout={stdout_summary}")
    return ", ".join(message_parts)


def _coerce_process_text(value: str | bytes | None) -> str:
    """Normalize subprocess text fragments captured by Python exceptions."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(encoding="utf-8", errors="replace")
    return value


def execute_solver_subprocess(
    command: SolverCommand,
    *,
    ensure_ready: Callable[[], None] | None = None,
    base_environment: Mapping[str, str] | None = None,
    error_prefix: str = "subprocess failed",
) -> CapturedProcessOutput:
    """Execute one solver subprocess with normalized environment and error handling."""
    if ensure_ready is not None:
        ensure_ready()

    environment = merge_process_environment(base_environment, command.environment)
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            [command.executable, *command.arguments],
            input=command.stdin_text,
            text=True,
            capture_output=True,
            cwd=command.working_directory,
            env=environment,
            timeout=command.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        duration = time.perf_counter() - start
        stdout = _coerce_process_text(exc.stdout)
        stderr = _coerce_process_text(exc.stderr)
        message = build_subprocess_error_message(
            command,
            error_prefix=error_prefix,
            timeout_seconds=command.timeout_seconds,
            stdout=stdout,
            stderr=stderr,
        )
        raise SolverExecutionError(
            message,
            command=command,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            timed_out=True,
            timeout_seconds=command.timeout_seconds,
        ) from exc

    duration = time.perf_counter() - start
    output = CapturedProcessOutput(
        command=command,
        return_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        duration_seconds=duration,
    )

    if completed.returncode != 0:
        message = build_subprocess_error_message(
            command,
            error_prefix=error_prefix,
            return_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
        raise SolverExecutionError(
            message,
            command=command,
            return_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_seconds=duration,
        )

    return output


class SolverAdapter(ABC):
    """Common base class for solver adapters."""

    name: str
    fidelity: Fidelity

    def __init__(self, version: str = "mock") -> None:
        self.version = version

    def describe(self) -> str:
        """Return a concise human-readable description."""
        return f"{self.name} ({self.fidelity.value}, version={self.version})"

    def is_enabled(self) -> bool:
        """Return whether the adapter is available for execution."""
        return True


class LowFidelitySolver(SolverAdapter, ABC):
    """Interface for full-sweep low-fidelity solvers."""

    fidelity = Fidelity.LOW

    @abstractmethod
    def run_sweep(self, analysis_id: str, request: AnalysisRequest) -> SolverAdapterResult:
        """Execute a low-fidelity sweep and return normalized results."""


class HighFidelitySolver(SolverAdapter, ABC):
    """Interface for anchor-point high-fidelity solvers."""

    fidelity = Fidelity.HIGH

    @abstractmethod
    def run_anchor_points(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        """Execute high-fidelity anchor evaluations and return normalized results."""


class SubprocessSolverAdapter(SolverAdapter, ABC):
    """Shared subprocess execution support for future real solver wrappers."""

    enabled_env_var: str
    executable_env_var: str
    executable_name: str

    def __init__(self, version: str = "external", executable_path: str | None = None) -> None:
        super().__init__(version=version)
        self._executable_path = executable_path

    def is_enabled(self) -> bool:
        """Return whether this adapter is explicitly enabled."""
        return env_flag_is_enabled(os.getenv(self.enabled_env_var))

    def executable_exists(self) -> bool:
        """Return whether the configured executable can be resolved locally."""
        executable = self.resolve_executable()
        if Path(executable).exists():
            return True
        return shutil.which(executable) is not None

    def resolve_executable(self) -> str:
        """Resolve the executable path from constructor input or environment."""
        if self._executable_path is not None:
            return self._executable_path
        return os.getenv(self.executable_env_var, self.executable_name)

    def ensure_enabled(self) -> None:
        """Raise when the adapter is not enabled for subprocess execution."""
        if not self.is_enabled():
            msg = (
                f"{self.name} execution is disabled. Set {self.enabled_env_var}=true "
                "to enable the subprocess wrapper."
            )
            raise AdapterDisabledError(msg)
        if not self.executable_exists():
            msg = (
                f"{self.name} executable '{self.resolve_executable()}' was not found. "
                f"Set {self.executable_env_var} to a valid path or install {self.executable_name}."
            )
            raise AdapterDisabledError(msg)

    def execute_command(self, command: SolverCommand) -> CapturedProcessOutput:
        """Execute a subprocess command and capture normalized process output."""
        return execute_solver_subprocess(
            command,
            ensure_ready=self.ensure_enabled,
            error_prefix=f"{self.name} subprocess failed",
        )
