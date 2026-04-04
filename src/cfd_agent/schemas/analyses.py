"""HTTP schema models for analysis endpoints."""

from pydantic import BaseModel, ConfigDict, Field

from cfd_agent.domain import AnalysisRequest, AnalysisStatus


class CreateAnalysisRequest(AnalysisRequest):
    """HTTP schema for creating a scaffolded analysis."""


class CreateAnalysisResponse(BaseModel):
    """HTTP response returned when an analysis is registered."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str
    status: AnalysisStatus
    current_stage: str
    planned_stages: list[str] = Field(default_factory=list)
    message: str = "Analysis plan created. Use the orchestration execution layer to run the workflow."


class AnalysisStatusResponse(BaseModel):
    """HTTP response for retrieving analysis scaffold state."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str
    status: AnalysisStatus
    current_stage: str
    planned_stages: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
