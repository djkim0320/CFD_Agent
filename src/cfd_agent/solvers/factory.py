"""Solver selection and request-aware routing helpers."""

from __future__ import annotations

from cfd_agent.domain import AnalysisRequest, Fidelity
from cfd_agent.settings import AppSettings
from cfd_agent.solvers.base import HighFidelitySolver, LowFidelitySolver
from cfd_agent.solvers.mock import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.solvers.su2 import Su2HighFidelitySolver
from cfd_agent.solvers.xfoil import XfoilLowFidelitySolver


LOW_FIDELITY_ALIASES = {
    "mock": "mock-lf",
    "mock-lf": "mock-lf",
    "xfoil": "xfoil",
}
HIGH_FIDELITY_ALIASES = {
    "mock": "mock-hf",
    "mock-hf": "mock-hf",
    "su2": "su2",
}


def normalize_solver_adapter_name(adapter_name: str, fidelity: Fidelity) -> str:
    """Normalize a user-facing adapter name into the canonical registry key."""
    normalized = adapter_name.strip().lower()
    mapping = LOW_FIDELITY_ALIASES if fidelity == Fidelity.LOW else HIGH_FIDELITY_ALIASES
    if normalized not in mapping:
        msg = f"Unsupported {fidelity.value}-fidelity adapter: {adapter_name}"
        raise ValueError(msg)
    return mapping[normalized]


def build_low_fidelity_solver(
    settings: AppSettings,
    adapter_name: str | None = None,
) -> LowFidelitySolver:
    """Build the requested LF adapter."""
    resolved_name = normalize_solver_adapter_name(
        adapter_name or settings.default_low_fidelity_adapter,
        Fidelity.LOW,
    )
    if resolved_name == "mock-lf":
        return MockLowFidelitySolver()
    if resolved_name == "xfoil":
        return XfoilLowFidelitySolver()
    msg = f"Unsupported low-fidelity adapter: {resolved_name}"
    raise ValueError(msg)


def build_high_fidelity_solver(
    settings: AppSettings,
    adapter_name: str | None = None,
) -> HighFidelitySolver:
    """Build the requested HF adapter."""
    resolved_name = normalize_solver_adapter_name(
        adapter_name or settings.default_high_fidelity_adapter,
        Fidelity.HIGH,
    )
    if resolved_name == "mock-hf":
        return MockHighFidelitySolver()
    if resolved_name == "su2":
        return Su2HighFidelitySolver()
    msg = f"Unsupported high-fidelity adapter: {resolved_name}"
    raise ValueError(msg)


class RoutedLowFidelitySolver(LowFidelitySolver):
    """Low-fidelity adapter that resolves the real solver from each request."""

    name = "routed-lf"

    def __init__(self, settings: AppSettings) -> None:
        super().__init__(version="router")
        self._settings = settings

    def describe(self) -> str:
        """Describe request-aware LF routing."""
        return "Request-aware low-fidelity solver router"

    def run_sweep(self, analysis_id: str, request: AnalysisRequest):
        solver = build_low_fidelity_solver(self._settings, request.lf_solver.adapter_name)
        return solver.run_sweep(analysis_id, request)


class RoutedHighFidelitySolver(HighFidelitySolver):
    """High-fidelity adapter that resolves the real solver from each request."""

    name = "routed-hf"

    def __init__(self, settings: AppSettings) -> None:
        super().__init__(version="router")
        self._settings = settings

    def describe(self) -> str:
        """Describe request-aware HF routing."""
        return "Request-aware high-fidelity solver router"

    def run_anchor_points(self, analysis_id: str, request: AnalysisRequest, anchor_requests):
        solver = build_high_fidelity_solver(self._settings, request.hf_solver.adapter_name)
        return solver.run_anchor_points(analysis_id, request, anchor_requests)
