"""Typed models for initial HF anchor selection and execution."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from cfd_agent.domain import HFAnchorRequest


MODEL_CONFIG = ConfigDict(extra="forbid")


class InitialAnchorSelectionResult(BaseModel):
    """Selected initial HF anchors and selection metadata."""

    model_config = MODEL_CONFIG

    analysis_id: str
    requested_budget: int
    selected_anchor_requests: list[HFAnchorRequest] = Field(default_factory=list)
    truncated_candidate_aoa_deg: list[float] = Field(default_factory=list)
    selection_notes: list[str] = Field(default_factory=list)


class HighFidelityExecutionConfig(BaseModel):
    """Runner configuration for retries and backend reporting."""

    model_config = MODEL_CONFIG

    max_retries: NonNegativeInt = 1


class HighFidelityExecutionReport(BaseModel):
    """Execution summary for one HF anchor batch."""

    model_config = MODEL_CONFIG

    analysis_id: str
    backend_name: str
    attempt_count: int
    succeeded: bool
    requested_anchor_count: int
    completed_anchor_count: int
    failed_anchor_count: int
    error_messages: list[str] = Field(default_factory=list)
