"""SQLite-backed metadata repository for local development."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from cfd_agent.domain import ExperimentState
from cfd_agent.storage.artifacts import ArtifactStore, LocalFileArtifactStore
from cfd_agent.storage.repository import AnalysisRepository
from cfd_agent.storage.tracking import ExperimentTracker, NullExperimentTracker


class SQLiteAnalysisRepository(AnalysisRepository):
    """Persist experiment metadata in SQLite and artifacts on the local filesystem."""

    def __init__(
        self,
        database_url: str | Path,
        *,
        artifact_store: ArtifactStore | None = None,
        artifact_root: Path | None = None,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self.dsn = str(database_url)
        self._database_path = self._resolve_database_path(database_url)
        self._artifact_store = artifact_store or LocalFileArtifactStore(
            artifact_root or self._database_path.parent
        )
        self._tracker = tracker or NullExperimentTracker()

    def create(self, state: ExperimentState) -> ExperimentState:
        """Persist a new experiment state."""
        return self.save(state)

    def save(self, state: ExperimentState) -> ExperimentState:
        """Persist the latest experiment state snapshot."""
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()
        persisted_state = self._artifact_store.persist_state(state)
        connection = sqlite3.connect(self._database_path)
        try:
            connection.execute(
                """
                INSERT INTO experiments (
                    analysis_id,
                    status,
                    current_stage,
                    submitted_at,
                    updated_at,
                    state_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(analysis_id) DO UPDATE SET
                    status = excluded.status,
                    current_stage = excluded.current_stage,
                    submitted_at = excluded.submitted_at,
                    updated_at = excluded.updated_at,
                    state_json = excluded.state_json
                """,
                (
                    persisted_state.analysis_id,
                    persisted_state.status.value,
                    persisted_state.current_stage,
                    persisted_state.submitted_at.isoformat(),
                    persisted_state.updated_at.isoformat(),
                    json.dumps(persisted_state.model_dump(mode="json")),
                ),
            )
            connection.commit()
        finally:
            connection.close()
        self._tracker.record_state(
            persisted_state,
            artifact_dir=self._artifact_store.experiment_dir(persisted_state.analysis_id),
        )
        return persisted_state.model_copy(deep=True)

    def get(self, analysis_id: str) -> ExperimentState | None:
        """Fetch a stored experiment state by ID."""
        if not self._database_path.exists():
            return None
        connection = sqlite3.connect(self._database_path)
        try:
            row = connection.execute(
                "SELECT state_json FROM experiments WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        return ExperimentState.model_validate(json.loads(row[0]))

    def _ensure_schema(self) -> None:
        """Create the SQLite schema when it does not yet exist."""
        connection = sqlite3.connect(self._database_path)
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    analysis_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    current_stage TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    state_json TEXT NOT NULL
                )
                """
            )
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _resolve_database_path(database_url: str | Path) -> Path:
        """Resolve a sqlite:/// URL into a local filesystem path."""
        if isinstance(database_url, Path):
            return database_url
        if not database_url.startswith("sqlite:///"):
            msg = "SQLiteAnalysisRepository requires a sqlite:/// database URL"
            raise ValueError(msg)
        raw_path = database_url.removeprefix("sqlite:///")
        return Path(raw_path)


SqliteAnalysisRepository = SQLiteAnalysisRepository
