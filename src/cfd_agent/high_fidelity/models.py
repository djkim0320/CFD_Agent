"""Typed models for initial HF anchor, infill selection, and execution."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt

from cfd_agent.fusion import SampleAugmentationConfig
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


class BatchInfillStrategy(StrEnum):
    """Supported adaptive HF infill strategies."""

    HYBRID_3POINT_V1 = "hybrid_3point_v1"
    GREEDY_LEGACY_V1 = "greedy_legacy_v1"


class BatchInfillSelectionConfig(BaseModel):
    """Configurable diversity settings for adaptive HF batch selection."""

    model_config = MODEL_CONFIG

    strategy: BatchInfillStrategy = BatchInfillStrategy.HYBRID_3POINT_V1
    min_spacing_deg: PositiveFloat = 2.0
    spacing_bonus_weight: NonNegativeFloat = 0.35
    objective_diversity_weight: NonNegativeFloat = 0.25
    allow_spacing_relaxation: bool = True
    hybrid_role_shortlist_size: PositiveInt = 5
    augmentation: SampleAugmentationConfig = Field(default_factory=SampleAugmentationConfig)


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
