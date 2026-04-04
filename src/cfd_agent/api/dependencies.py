"""FastAPI dependency helpers."""

from typing import cast

from fastapi import Request

from cfd_agent.orchestration import AnalysisOrchestrator


def get_orchestrator(request: Request) -> AnalysisOrchestrator:
    """Return the scaffold orchestrator stored on application state."""
    return cast(AnalysisOrchestrator, request.app.state.orchestrator)
