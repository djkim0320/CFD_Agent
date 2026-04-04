"""Low-fidelity workflow scaffolding."""

from cfd_agent.domain import AnalysisRequest, WorkflowPlan
from cfd_agent.solvers.base import LowFidelitySolver


class LowFidelityWorkflow:
    """Builds a placeholder plan for the LF sweep stage."""

    def __init__(self, solver: LowFidelitySolver) -> None:
        self._solver = solver

    def build_plan(self, request: AnalysisRequest) -> WorkflowPlan:
        """Return the LF planning stages for the requested AoA sweep."""
        aoa_count = len(request.aoa_sweep.values())
        return WorkflowPlan(
            stages=[
                "prepare_low_fidelity_inputs",
                "run_low_fidelity_sweep",
            ],
            notes=[
                f"LF adapter: {self._solver.describe()}",
                f"LF sweep points planned: {aoa_count}",
            ],
        )
