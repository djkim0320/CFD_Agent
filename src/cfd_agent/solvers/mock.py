"""Deterministic mock solver adapters with plausible synthetic aerodynamics."""

from __future__ import annotations

from typing import Sequence

from cfd_agent.domain import AnalysisRequest, HFAnchorRequest
from cfd_agent.solvers.base import HighFidelitySolver, LowFidelitySolver
from cfd_agent.solvers.contracts import ParsedPolarRecord, SolverAdapterResult
from cfd_agent.solvers.parsers import build_high_fidelity_result, build_low_fidelity_result
from cfd_agent.solvers.synthetic import hf_coefficients, lf_coefficients


class MockLowFidelitySolver(LowFidelitySolver):
    """Deterministic LF adapter with modest bias and low synthetic cost."""

    name = "mock-lf"

    def __init__(self) -> None:
        super().__init__(version="synthetic-v1")

    def describe(self) -> str:
        """Describe the deterministic LF mock adapter."""
        return "Deterministic mock low-fidelity adapter with synthetic polar behavior"

    def run_sweep(self, analysis_id: str, request: AnalysisRequest) -> SolverAdapterResult:
        """Generate a synthetic LF polar curve over the requested AoA sweep."""
        aoa_values = request.aoa_sweep.values()
        records = [
            ParsedPolarRecord(
                aoa_deg=aoa_value,
                cl=coeff.cl,
                cd=coeff.cd,
                cm=coeff.cm,
            )
            for aoa_value, coeff in (
                (
                    aoa_value,
                    lf_coefficients(
                        request.geometry,
                        request.operating_point.model_copy(update={"aoa_deg": aoa_value}),
                    ),
                )
                for aoa_value in aoa_values
            )
        ]
        return build_low_fidelity_result(
            analysis_id=analysis_id,
            request=request,
            solver_name=self.name,
            solver_version=self.version,
            records=records,
            wall_time_seconds=0.04 + 0.002 * len(aoa_values),
        )


class MockHighFidelitySolver(HighFidelitySolver):
    """Deterministic HF adapter with richer synthetic logic and higher synthetic cost."""

    name = "mock-hf"

    def __init__(self) -> None:
        super().__init__(version="synthetic-v1")

    def describe(self) -> str:
        """Describe the deterministic HF mock adapter."""
        return "Deterministic mock high-fidelity adapter with refined synthetic aerodynamics"

    def run_anchor_points(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        anchor_requests: Sequence[HFAnchorRequest],
    ) -> SolverAdapterResult:
        """Generate synthetic HF anchor evaluations for the requested conditions."""
        records = [
            ParsedPolarRecord(
                aoa_deg=anchor_request.condition.aoa_deg,
                cl=coeff.cl,
                cd=coeff.cd,
                cm=coeff.cm,
            )
            for anchor_request, coeff in (
                (
                    anchor_request,
                    hf_coefficients(request.geometry, anchor_request.condition),
                )
                for anchor_request in anchor_requests
            )
        ]
        return build_high_fidelity_result(
            analysis_id=analysis_id,
            request=request,
            solver_name=self.name,
            solver_version=self.version,
            anchor_requests=anchor_requests,
            records=records,
            wall_time_seconds_per_anchor=0.18,
        )
