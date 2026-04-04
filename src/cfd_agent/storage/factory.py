"""Factory helpers for storage backends and optional tracking integrations."""

from __future__ import annotations

from cfd_agent.settings import AppSettings
from cfd_agent.storage.artifacts import ArtifactStore, LocalFileArtifactStore
from cfd_agent.storage.postgres import PostgresAnalysisRepository
from cfd_agent.storage.repository import AnalysisRepository, InMemoryAnalysisRepository
from cfd_agent.storage.sqlite import SQLiteAnalysisRepository
from cfd_agent.storage.tracking import ExperimentTracker, MlflowExperimentTracker, NullExperimentTracker


def build_artifact_store(settings: AppSettings) -> ArtifactStore:
    """Build the default local artifact store."""
    return LocalFileArtifactStore(settings.storage_root)


def build_experiment_tracker(settings: AppSettings) -> ExperimentTracker:
    """Build the configured optional experiment tracker."""
    if settings.enable_mlflow:
        return MlflowExperimentTracker(
            tracking_uri=settings.mlflow_tracking_uri,
            experiment_name=settings.mlflow_experiment_name,
        )
    return NullExperimentTracker()


def build_analysis_repository(
    settings: AppSettings,
    *,
    artifact_store: ArtifactStore | None = None,
    tracker: ExperimentTracker | None = None,
) -> AnalysisRepository:
    """Build the configured metadata repository."""
    resolved_artifact_store = artifact_store or build_artifact_store(settings)
    resolved_tracker = tracker or build_experiment_tracker(settings)
    database_url = settings.database_url
    if database_url.startswith("sqlite:///"):
        return SQLiteAnalysisRepository(
            database_url,
            artifact_store=resolved_artifact_store,
            tracker=resolved_tracker,
        )
    if database_url.startswith("postgres://") or database_url.startswith("postgresql://"):
        return PostgresAnalysisRepository(
            database_url,
            artifact_store=resolved_artifact_store,
            tracker=resolved_tracker,
        )
    if database_url == "memory://":
        return InMemoryAnalysisRepository()
    msg = f"Unsupported database_url scheme: {database_url}"
    raise ValueError(msg)
