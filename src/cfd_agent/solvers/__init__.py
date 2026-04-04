"""Solver adapter contracts and implementations."""

from cfd_agent.solvers.base import (
    AdapterDisabledError,
    HighFidelitySolver,
    LowFidelitySolver,
    SolverExecutionError,
)
from cfd_agent.solvers.contracts import (
    CapturedProcessOutput,
    ParsedPolarRecord,
    SolverAdapterResult,
    SolverCommand,
)
from cfd_agent.solvers.factory import (
    RoutedHighFidelitySolver,
    RoutedLowFidelitySolver,
    build_high_fidelity_solver,
    build_low_fidelity_solver,
    normalize_solver_adapter_name,
)
from cfd_agent.solvers.mock import MockHighFidelitySolver, MockLowFidelitySolver
from cfd_agent.solvers.parsers import (
    parse_csv_polar_records,
    parse_su2_history_record,
    parse_xfoil_polar_records,
)
from cfd_agent.solvers.su2 import Su2HighFidelitySolver
from cfd_agent.solvers.validation import SolverAdapterStatus, collect_solver_adapter_statuses
from cfd_agent.solvers.xfoil import XfoilLowFidelitySolver

__all__ = [
    "AdapterDisabledError",
    "CapturedProcessOutput",
    "HighFidelitySolver",
    "LowFidelitySolver",
    "MockHighFidelitySolver",
    "MockLowFidelitySolver",
    "ParsedPolarRecord",
    "RoutedHighFidelitySolver",
    "RoutedLowFidelitySolver",
    "SolverAdapterStatus",
    "SolverAdapterResult",
    "SolverCommand",
    "SolverExecutionError",
    "Su2HighFidelitySolver",
    "XfoilLowFidelitySolver",
    "build_high_fidelity_solver",
    "build_low_fidelity_solver",
    "collect_solver_adapter_statuses",
    "normalize_solver_adapter_name",
    "parse_csv_polar_records",
    "parse_su2_history_record",
    "parse_xfoil_polar_records",
]
