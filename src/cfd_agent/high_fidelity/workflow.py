"""High-fidelity workflow scaffolding."""

from cfd_agent.domain import AnalysisRequest, WorkflowPlan
from cfd_agent.solvers.base import HighFidelitySolver


class HighFidelityWorkflow:
    """Builds a placeholder plan for HF anchor execution."""

    def __init__(self, solver: HighFidelitySolver) -> None:
        self._solver = solver

    def build_plan(self, request: AnalysisRequest) -> WorkflowPlan:
        """Return the HF planning stages for anchor-based execution."""
        max_hf_points = request.anchor_policy.max_hf_points
        return WorkflowPlan(
            stages=[
                "select_initial_high_fidelity_anchors",
                "run_high_fidelity_anchor_points",
            ],
            notes=[
                f"HF adapter: {self._solver.describe()}",
                f"HF anchor budget planned: {max_hf_points}",
            ],
        )
