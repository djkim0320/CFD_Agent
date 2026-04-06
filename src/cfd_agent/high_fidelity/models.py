"""Typed models for initial HF anchor, infill selection, and execution."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat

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


class BatchInfillSelectionConfig(BaseModel):
    """Configurable diversity settings for adaptive HF batch selection."""

    model_config = MODEL_CONFIG

    min_spacing_deg: PositiveFloat = 2.0
    spacing_bonus_weight: NonNegativeFloat = 0.35
    objective_diversity_weight: NonNegativeFloat = 0.25
    allow_spacing_relaxation: bool = True


class BatchInfillSelectionResult(BaseModel):
    """Selected adaptive HF infill anchors and selection bookkeeping."""

    model_config = MODEL_CONFIG

    analysis_id: str
    requested_batch_size: int
    selected_anchor_requests: list[HFAnchorRequest] = Field(default_factory=list)
    skipped_candidate_aoa_deg: list[float] = Field(default_factory=list)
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
