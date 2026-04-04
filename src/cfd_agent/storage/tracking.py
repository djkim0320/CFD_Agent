"""Optional experiment tracking hooks."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Protocol

from cfd_agent.domain import ExperimentState
from cfd_agent.settings import AppSettings


class ExperimentTracker(Protocol):
    """Hook interface for optional experiment tracking integrations."""

    def record_state(self, state: ExperimentState, *, artifact_dir: Path | None = None) -> None:
        """Record experiment state and optional artifact location."""


class NullExperimentTracker:
    """Default no-op tracker used when tracking integrations are disabled."""

    def record_state(self, state: ExperimentState, *, artifact_dir: Path | None = None) -> None:
        """Ignore tracking requests."""
        del state, artifact_dir


class MlflowExperimentTracker:
    """Optional MLflow-backed tracker with lazy dependency loading."""

    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        experiment_name: str = "cfd-agent",
    ) -> None:
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name

    def record_state(self, state: ExperimentState, *, artifact_dir: Path | None = None) -> None:
        """Record a snapshot of experiment metadata and artifacts into MLflow."""
        mlflow = self._load_mlflow()
        if self._tracking_uri is not None:
            mlflow.set_tracking_uri(self._tracking_uri)
        mlflow.set_experiment(self._experiment_name)

        verification_status = (
            state.verification_report.status.value
            if state.verification_report is not None
            else "pending"
        )
        with mlflow.start_run(run_name=state.analysis_id):
            mlflow.set_tags(
                {
                    "analysis_id": state.analysis_id,
                    "status": state.status.value,
                    "current_stage": state.current_stage,
                    "verification_status": verification_status,
                    "geometry_name": state.request.geometry.name,
                }
            )
            mlflow.log_params(
                {
                    "mach": state.request.operating_point.mach,
                    "reynolds": state.request.operating_point.reynolds,
                    "lf_adapter": state.request.lf_solver.adapter_name,
                    "hf_adapter": state.request.hf_solver.adapter_name,
                }
            )
            mlflow.log_metrics(
                {
                    "current_iteration": state.current_iteration,
                    "solver_run_count": len(state.solver_runs),
                    "hf_anchor_count": len(state.high_fidelity_anchor_results),
                }
            )
            if artifact_dir is not None and artifact_dir.exists():
                mlflow.log_artifacts(str(artifact_dir))

    @staticmethod
    def _load_mlflow():
        """Import MLflow lazily so tests and local usage stay optional."""
        try:
            return importlib.import_module("mlflow")
        except ModuleNotFoundError as exc:
            msg = "mlflow is not installed. Install it to enable MLflow tracking."
            raise RuntimeError(msg) from exc


def build_experiment_tracker(settings: AppSettings) -> ExperimentTracker:
    """Build the configured experiment tracker, defaulting to a no-op."""
    if not settings.enable_mlflow:
        return NullExperimentTracker()
    return MlflowExperimentTracker(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
    )


MLflowExperimentTracker = MlflowExperimentTracker
