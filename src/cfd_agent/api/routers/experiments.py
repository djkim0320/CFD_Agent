"""Domain-model-based experiment execution and inspection endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from cfd_agent.api.dependencies import get_orchestrator
from cfd_agent.domain import (
    AnalysisRequest,
    CorrectedPolarCurve,
    ExperimentReportArtifact,
    ExperimentState,
    ExperimentStatusView,
)
from cfd_agent.orchestration import AnalysisOrchestrator
from cfd_agent.path_policy import UnsafeRequestPathError

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post("", response_model=ExperimentState, status_code=status.HTTP_201_CREATED)
def create_experiment(
    payload: AnalysisRequest,
    orchestrator: AnalysisOrchestrator = Depends(get_orchestrator),
) -> ExperimentState:
    """Run one experiment end to end and persist the final state."""
    try:
        return orchestrator.execute_experiment(payload)
    except UnsafeRequestPathError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


@router.get("/{analysis_id}", response_model=ExperimentState)
def get_experiment(
    analysis_id: str,
    orchestrator: AnalysisOrchestrator = Depends(get_orchestrator),
) -> ExperimentState:
    """Return the full persisted experiment state."""
    state = orchestrator.get_analysis(analysis_id)
    if state is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found")
    return state


@router.get("/{analysis_id}/status", response_model=ExperimentStatusView)
def get_experiment_status(
    analysis_id: str,
    orchestrator: AnalysisOrchestrator = Depends(get_orchestrator),
) -> ExperimentStatusView:
    """Return the compact experiment status view."""
    status_view = orchestrator.get_status(analysis_id)
    if status_view is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found")
    return status_view


@router.get("/{analysis_id}/polar", response_model=CorrectedPolarCurve)
def get_experiment_polar(
    analysis_id: str,
    orchestrator: AnalysisOrchestrator = Depends(get_orchestrator),
) -> CorrectedPolarCurve:
    """Return the corrected polar for a completed experiment."""
    polar = orchestrator.get_polar(analysis_id)
    if polar is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Corrected polar not found")
    return polar


@router.get("/{analysis_id}/report", response_model=ExperimentReportArtifact)
def get_experiment_report(
    analysis_id: str,
    orchestrator: AnalysisOrchestrator = Depends(get_orchestrator),
) -> ExperimentReportArtifact:
    """Return the persisted report artifact for a completed experiment."""
    report = orchestrator.get_report(analysis_id)
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment report not found")
    return report
