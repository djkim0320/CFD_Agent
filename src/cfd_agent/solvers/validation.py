"""Validation helpers for solver availability and local setup diagnostics."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from cfd_agent.domain import Fidelity
from cfd_agent.settings import AppSettings
from cfd_agent.solvers.factory import (
    build_high_fidelity_solver,
    build_low_fidelity_solver,
)
from cfd_agent.solvers.base import SubprocessSolverAdapter


MODEL_CONFIG = ConfigDict(extra="forbid")


class SolverAdapterStatus(BaseModel):
    """One adapter's local availability and enablement summary."""

    model_config = MODEL_CONFIG

    adapter_name: str = Field(min_length=1)
    fidelity: Fidelity
    description: str
    enabled: bool = True
    executable: str | None = None
    executable_found: bool = True
    mode: str = "mock"
    notes: list[str] = Field(default_factory=list)


def collect_solver_adapter_statuses(settings: AppSettings) -> list[SolverAdapterStatus]:
    """Return the currently configured mock and real solver adapter statuses."""
    adapters = [
        build_low_fidelity_solver(settings, "mock-lf"),
        build_low_fidelity_solver(settings, "xfoil"),
        build_high_fidelity_solver(settings, "mock-hf"),
        build_high_fidelity_solver(settings, "su2"),
    ]
    statuses: list[SolverAdapterStatus] = []
    for adapter in adapters:
        notes: list[str] = []
        executable = None
        enabled = True
        executable_found = True
        mode = "mock"
        if isinstance(adapter, SubprocessSolverAdapter):
            executable = adapter.resolve_executable()
            enabled = adapter.is_enabled()
            executable_found = adapter.executable_exists()
            mode = "external"
            if not enabled:
                notes.append(f"Enable with {adapter.enabled_env_var}=true.")
            if enabled and not executable_found:
                notes.append(
                    f"Set {adapter.executable_env_var} to a valid binary path or add it to PATH."
                )

        statuses.append(
            SolverAdapterStatus(
                adapter_name=adapter.name,
                fidelity=adapter.fidelity,
                description=adapter.describe(),
                enabled=enabled,
                executable=executable,
                executable_found=executable_found,
                mode=mode,
                notes=notes,
            )
        )
    return statuses
