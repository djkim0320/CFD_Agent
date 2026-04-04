"""Solver adapter interfaces and shared subprocess helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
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
        self.ensure_enabled()

        environment = os.environ.copy()
        environment.update(command.environment)

        start = time.perf_counter()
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
        duration = time.perf_counter() - start

        output = CapturedProcessOutput(
            command=command,
            return_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_seconds=duration,
        )

        if completed.returncode != 0:
            msg = f"{self.name} exited with status {completed.returncode}"
            raise SolverExecutionError(msg)

        return output
