"""Storage backends, artifact stores, and optional tracking hooks."""

from __future__ import annotations

from cfd_agent.storage.artifacts import ArtifactStore, LocalArtifactStore, LocalFileArtifactStore, NoOpArtifactStore
from cfd_agent.storage.factory import build_analysis_repository, build_artifact_store, build_experiment_tracker
from cfd_agent.storage.postgres import PostgresAnalysisRepository
from cfd_agent.storage.repository import AnalysisRepository, InMemoryAnalysisRepository, build_local_analysis_repository
from cfd_agent.storage.sqlite import SQLiteAnalysisRepository, SqliteAnalysisRepository
from cfd_agent.storage.tracking import (
    ExperimentTracker,
    MlflowExperimentTracker,
    MLflowExperimentTracker,
    NullExperimentTracker,
)

__all__ = [
    "AnalysisRepository",
    "ArtifactStore",
    "ExperimentTracker",
    "InMemoryAnalysisRepository",
    "LocalArtifactStore",
    "LocalFileArtifactStore",
    "MLflowExperimentTracker",
    "MlflowExperimentTracker",
    "NoOpArtifactStore",
    "NullExperimentTracker",
    "PostgresAnalysisRepository",
    "SQLiteAnalysisRepository",
    "SqliteAnalysisRepository",
    "build_analysis_repository",
    "build_artifact_store",
    "build_experiment_tracker",
    "build_local_analysis_repository",
]
