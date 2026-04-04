"""Analysis endpoints for the scaffold API."""

from fastapi import APIRouter, Depends, HTTPException, status

from cfd_agent.api.dependencies import get_orchestrator
from cfd_agent.orchestration import AnalysisOrchestrator
from cfd_agent.schemas import (
    AnalysisStatusResponse,
    CreateAnalysisRequest,
    CreateAnalysisResponse,
)

router = APIRouter(prefix="/api/v1/analyses", tags=["analyses"])


@router.post("", response_model=CreateAnalysisResponse, status_code=status.HTTP_202_ACCEPTED)
def create_analysis(
    payload: CreateAnalysisRequest,
    orchestrator: AnalysisOrchestrator = Depends(get_orchestrator),
) -> CreateAnalysisResponse:
    """Register a scaffolded analysis plan."""
    state = orchestrator.submit_analysis(payload)
    return CreateAnalysisResponse(
        analysis_id=state.analysis_id,
        status=state.status,
        current_stage=state.current_stage,
        planned_stages=state.planned_stages,
    )


@router.get("/{analysis_id}", response_model=AnalysisStatusResponse)
def get_analysis(
    analysis_id: str,
    orchestrator: AnalysisOrchestrator = Depends(get_orchestrator),
) -> AnalysisStatusResponse:
    """Return scaffolded analysis state if it exists."""
    state = orchestrator.get_analysis(analysis_id)
    if state is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found")
    return AnalysisStatusResponse(
        analysis_id=state.analysis_id,
        status=state.status,
        current_stage=state.current_stage,
        planned_stages=state.planned_stages,
        notes=state.notes,
    )
