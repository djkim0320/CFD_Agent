# Storage Setup Notes

Local development defaults:

- `CFD_AGENT_STORAGE_ROOT=./artifacts`
- `CFD_AGENT_DATABASE_URL=sqlite:///./artifacts/cfd_agent.db`
- `CFD_AGENT_LLM_BACKEND=mock`

Optional integrations:

- `CFD_AGENT_MLFLOW_TRACKING_URI` when a tracker is wired through `MlflowExperimentTrackingHook`
- `CFD_AGENT_MLFLOW_EXPERIMENT_NAME` for tracker naming
- `CFD_AGENT_POSTGRES_DSN` when the optional `PostgresAnalysisRepository` is used by an external composition root

Assumptions:

- SQLite is the local-default metadata backend.
- Artifacts are stored as plain files under the configured artifact root.
- Optional dependencies are imported lazily and are not required for tests.
- The orchestration layer can inject either an in-process backend, a local subprocess backend, or a future Slurm backend without changing workflow code.
