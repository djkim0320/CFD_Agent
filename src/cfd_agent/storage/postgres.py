"""Optional Postgres-backed metadata repository adapter."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from cfd_agent.domain import ExperimentState
from cfd_agent.storage.artifacts import ArtifactStore, LocalFileArtifactStore
from cfd_agent.storage.repository import AnalysisRepository
from cfd_agent.storage.tracking import ExperimentTracker, NullExperimentTracker


class PostgresAnalysisRepository(AnalysisRepository):
    """Persist experiment metadata in Postgres with local artifact persistence."""

    def __init__(
        self,
        connection_url: str,
        *,
        artifact_store: ArtifactStore | None = None,
        artifact_root: Path | None = None,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self.dsn = connection_url
        self._connection_url = connection_url
        self._artifact_store = artifact_store or LocalFileArtifactStore(artifact_root or Path("artifacts"))
        self._tracker = tracker or NullExperimentTracker()
        self._psycopg = None
        self._initialized = False

    def create(self, state: ExperimentState) -> ExperimentState:
        """Persist a new experiment state."""
        return self.save(state)

    def save(self, state: ExperimentState) -> ExperimentState:
        """Persist the latest experiment state snapshot."""
        self._ensure_driver()
        self._ensure_schema()
        persisted_state = self._artifact_store.persist_state(state)
        with self._psycopg.connect(self._connection_url) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO experiments (
                        analysis_id,
                        status,
                        current_stage,
                        submitted_at,
                        updated_at,
                        state_json
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (analysis_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        current_stage = EXCLUDED.current_stage,
                        submitted_at = EXCLUDED.submitted_at,
                        updated_at = EXCLUDED.updated_at,
                        state_json = EXCLUDED.state_json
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
        self._tracker.record_state(
            persisted_state,
            artifact_dir=self._artifact_store.experiment_dir(persisted_state.analysis_id),
        )
        return persisted_state.model_copy(deep=True)

    def get(self, analysis_id: str) -> ExperimentState | None:
        """Fetch a stored experiment state by ID."""
        self._ensure_driver()
        self._ensure_schema()
        with self._psycopg.connect(self._connection_url) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT state_json FROM experiments WHERE analysis_id = %s",
                    (analysis_id,),
                )
                row = cursor.fetchone()
        if row is None:
            return None
        payload = row[0]
        if isinstance(payload, str):
            return ExperimentState.model_validate(json.loads(payload))
        return ExperimentState.model_validate(payload)

    def _ensure_schema(self) -> None:
        """Create the Postgres schema when the table does not yet exist."""
        if self._initialized:
            return
        with self._psycopg.connect(self._connection_url) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS experiments (
                        analysis_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        current_stage TEXT NOT NULL,
                        submitted_at TIMESTAMPTZ NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL,
                        state_json JSONB NOT NULL
                    )
                    """
                )
            connection.commit()
        self._initialized = True

    @staticmethod
    def _load_psycopg():
        """Import psycopg lazily so Postgres stays optional."""
        try:
            return importlib.import_module("psycopg")
        except ModuleNotFoundError as exc:
            msg = "psycopg is not installed. Install it to enable the Postgres repository."
            raise RuntimeError(msg) from exc

    def _ensure_driver(self) -> None:
        """Load the psycopg driver only when the adapter is used."""
        if self._psycopg is None:
            self._psycopg = self._load_psycopg()
