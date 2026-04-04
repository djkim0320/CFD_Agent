"""Repository interfaces and a minimal in-memory implementation."""

from __future__ import annotations

from typing import Protocol

from cfd_agent.domain import ExperimentState
from cfd_agent.settings import AppSettings


class AnalysisRepository(Protocol):
    """Persistence interface for scaffolded analysis metadata."""

    def create(self, state: ExperimentState) -> ExperimentState:
        """Persist a new experiment state and return the stored value."""

    def save(self, state: ExperimentState) -> ExperimentState:
        """Persist an updated experiment state and return the stored value."""

    def get(self, analysis_id: str) -> ExperimentState | None:
        """Return a stored experiment state if it exists."""


class InMemoryAnalysisRepository(AnalysisRepository):
    """Simple repository used to keep the scaffold runnable without a database."""

    def __init__(self) -> None:
        self._records: dict[str, ExperimentState] = {}

    def create(self, state: ExperimentState) -> ExperimentState:
        """Store a new experiment state in memory."""
        return self.save(state)

    def save(self, state: ExperimentState) -> ExperimentState:
        """Store or replace an experiment state in memory."""
        stored_state = state.model_copy(deep=True)
        self._records[state.analysis_id] = stored_state
        return stored_state.model_copy(deep=True)

    def get(self, analysis_id: str) -> ExperimentState | None:
        """Fetch stored experiment state by ID."""
        stored_state = self._records.get(analysis_id)
        if stored_state is None:
            return None
        return stored_state.model_copy(deep=True)


def build_analysis_repository(
    settings: AppSettings,
    *,
    artifact_store=None,
    tracker=None,
) -> AnalysisRepository:
    """Build the default metadata repository from settings."""
    if settings.database_url.startswith("sqlite:///"):
        from cfd_agent.storage.sqlite import SQLiteAnalysisRepository

        return SQLiteAnalysisRepository(
            settings.database_url,
            artifact_store=artifact_store,
            tracker=tracker,
        )
    if settings.database_url.startswith(("postgresql://", "postgres://")):
        from cfd_agent.storage.postgres import PostgresAnalysisRepository

        return PostgresAnalysisRepository(
            settings.database_url,
            artifact_store=artifact_store,
            tracker=tracker,
        )
    msg = f"Unsupported database_url: {settings.database_url}"
    raise ValueError(msg)


def build_local_analysis_repository(
    settings: AppSettings,
    *,
    artifact_store=None,
    tracker=None,
) -> AnalysisRepository:
    """Build the local-default repository for development and tests."""
    return build_analysis_repository(
        settings,
        artifact_store=artifact_store,
        tracker=tracker,
    )
