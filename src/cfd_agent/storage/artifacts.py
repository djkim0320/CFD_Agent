"""Artifact storage protocols and local file-based implementation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from cfd_agent.domain import ExperimentState, SolverRunMetadata


class ArtifactStore(Protocol):
    """Persist experiment artifacts and return an updated state when needed."""

    def persist_state(self, state: ExperimentState) -> ExperimentState:
        """Write the current experiment artifacts and return the persisted state copy."""

    def experiment_dir(self, analysis_id: str) -> Path:
        """Return the root artifact directory for one experiment."""

    def write_text(self, relative_path: str | Path, content: str) -> Path:
        """Write a text artifact and return its absolute path."""

    def read_text(self, relative_path: str | Path) -> str:
        """Read a text artifact back from storage."""

    def write_json(self, relative_path: str | Path, payload: object) -> Path:
        """Write a JSON artifact and return its absolute path."""

    def read_json(self, relative_path: str | Path) -> object:
        """Read a JSON artifact back from storage."""

    def exists(self, relative_path: str | Path) -> bool:
        """Return whether a relative artifact exists."""


class NoOpArtifactStore:
    """Artifact store used when persistence is intentionally disabled."""

    def persist_state(self, state: ExperimentState) -> ExperimentState:
        """Return a detached copy without writing any files."""
        return state.model_copy(deep=True)

    def experiment_dir(self, analysis_id: str) -> Path:
        """Return a placeholder relative path for compatibility."""
        return Path("artifacts") / "experiments" / analysis_id

    def write_text(self, relative_path: str | Path, content: str) -> Path:
        """Return the requested path without writing anything."""
        return Path(relative_path)

    def read_text(self, relative_path: str | Path) -> str:
        """No-op stores cannot read back data."""
        del relative_path
        raise FileNotFoundError("No-op artifact store has no persisted files.")

    def write_json(self, relative_path: str | Path, payload: object) -> Path:
        """Return the requested path without writing anything."""
        del payload
        return Path(relative_path)

    def read_json(self, relative_path: str | Path) -> object:
        """No-op stores cannot read back data."""
        del relative_path
        raise FileNotFoundError("No-op artifact store has no persisted files.")

    def exists(self, relative_path: str | Path) -> bool:
        """No-op stores never persist files."""
        del relative_path
        return False


class LocalFileArtifactStore:
    """Persist experiment artifacts under a local filesystem root."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def experiment_dir(self, analysis_id: str) -> Path:
        """Return the experiment artifact directory under the configured root."""
        return self._root / "experiments" / analysis_id

    def _resolve_path(self, relative_path: str | Path) -> Path:
        """Resolve a relative artifact path safely under the configured root."""
        candidate = self._root / Path(relative_path)
        resolved_root = self._root.resolve()
        resolved_candidate = candidate.resolve()
        if resolved_candidate != resolved_root and resolved_root not in resolved_candidate.parents:
            raise ValueError(f"Artifact path escapes storage root: {relative_path}")
        return resolved_candidate

    def write_text(self, relative_path: str | Path, content: str) -> Path:
        """Write text content under the storage root."""
        path = self._resolve_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def read_text(self, relative_path: str | Path) -> str:
        """Read a text artifact."""
        return self._resolve_path(relative_path).read_text(encoding="utf-8")

    def write_json(self, relative_path: str | Path, payload: object) -> Path:
        """Write JSON content under the storage root."""
        path = self._resolve_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def read_json(self, relative_path: str | Path) -> object:
        """Read JSON content from storage."""
        return json.loads(self.read_text(relative_path))

    def exists(self, relative_path: str | Path) -> bool:
        """Return whether a relative path exists."""
        return self._resolve_path(relative_path).exists()

    def persist_state(self, state: ExperimentState) -> ExperimentState:
        """Write the current experiment state and derived artifacts to disk."""
        persisted_state = state.model_copy(deep=True)
        experiment_dir = self.experiment_dir(persisted_state.analysis_id)
        experiment_dir.mkdir(parents=True, exist_ok=True)

        updated_solver_runs = [
            self._persist_solver_run(experiment_dir=experiment_dir, solver_run=solver_run)
            for solver_run in persisted_state.solver_runs
        ]
        persisted_state = persisted_state.model_copy(update={"solver_runs": updated_solver_runs})

        self._write_json(experiment_dir / "request.json", persisted_state.request.model_dump(mode="json"))
        self._write_json(experiment_dir / "state.json", persisted_state.model_dump(mode="json"))

        if persisted_state.low_fidelity_polar is not None:
            self._write_json(
                experiment_dir / "low_fidelity" / "polar.json",
                persisted_state.low_fidelity_polar.model_dump(mode="json"),
            )
        if persisted_state.high_fidelity_anchor_results:
            self._write_json(
                experiment_dir / "high_fidelity" / "anchor_results.json",
                [result.model_dump(mode="json") for result in persisted_state.high_fidelity_anchor_results],
            )
        if persisted_state.corrected_polar is not None:
            self._write_json(
                experiment_dir / "fusion" / "corrected_polar.json",
                persisted_state.corrected_polar.model_dump(mode="json"),
            )
        if persisted_state.verification_report is not None:
            self._write_json(
                experiment_dir / "verification" / "report.json",
                persisted_state.verification_report.model_dump(mode="json"),
            )
        if persisted_state.report is not None:
            self._write_json(
                experiment_dir / "report" / "report.json",
                persisted_state.report.model_dump(mode="json"),
            )
            self._write_text(experiment_dir / "report" / "report.md", persisted_state.report.markdown)
        if persisted_state.result is not None:
            self._write_json(
                experiment_dir / "result.json",
                persisted_state.result.model_dump(mode="json"),
            )

        return persisted_state

    def _persist_solver_run(
        self,
        *,
        experiment_dir: Path,
        solver_run: SolverRunMetadata,
    ) -> SolverRunMetadata:
        """Persist one solver-run artifact record and return the updated metadata."""
        artifact_path = experiment_dir / "solver_runs" / f"{solver_run.run_id}.json"
        self._write_json(artifact_path, solver_run.model_dump(mode="json"))
        return solver_run.model_copy(update={"artifacts_uri": str(artifact_path.resolve())})

    @staticmethod
    def _write_json(path: Path, payload: object) -> None:
        """Write JSON payloads with stable formatting."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @staticmethod
    def _write_text(path: Path, content: str) -> None:
        """Write text content to a file, ensuring parent directories exist."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


LocalArtifactStore = LocalFileArtifactStore
