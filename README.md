# CFD Agent

`cfd-agent` is a 2D-first multi-fidelity aerodynamic analysis framework for sweeping a low-fidelity polar, sampling high-fidelity anchor points, fitting an additive discrepancy model, and verifying whether more HF anchors are needed.

The project now supports:
- deterministic mock LF and HF solvers for local and CI use
- environment-gated XFOIL and SU2 subprocess adapters
- LangGraph-based orchestration
- SQLite metadata persistence plus local artifact storage
- FastAPI and CLI entry points
- holdout benchmarking utilities for `LF vs corrected vs HF`
- optional OpenAI, Postgres, and MLflow integrations

## Architecture

Core package layout:

- `src/cfd_agent/domain`: typed business models and execution state
- `src/cfd_agent/solvers`: mock and real solver adapters, routing, parser, validation
- `src/cfd_agent/low_fidelity`: LF sweep execution and regime detection
- `src/cfd_agent/high_fidelity`: initial HF anchor selection and execution backends
- `src/cfd_agent/fusion`: additive discrepancy correction model
- `src/cfd_agent/verification`: verification, adaptive refinement, and holdout benchmarking
- `src/cfd_agent/orchestration`: LangGraph workflow and agent/tool wiring
- `src/cfd_agent/storage`: SQLite, filesystem artifacts, optional Postgres and MLflow hooks
- `src/cfd_agent/api`: FastAPI app factory and routers
- `src/cfd_agent/cli.py`: local development CLI

See [docs/architecture.md](docs/architecture.md) for the workflow diagram and [docs/runbook.md](docs/runbook.md) for local and HPC-oriented operating notes.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Default local behavior:

- LF solver: `mock-lf`
- HF solver: `mock-hf`
- metadata: `sqlite:///./artifacts/cfd_agent.db`
- artifacts: `./artifacts/experiments/...`
- HF execution backend: `local`
- LLM backend: `mock`

This means the project runs end to end without XFOIL, SU2, or API credentials.

Trusted-local path behavior:

- by default, local requests may reference local filesystem paths directly
- hardened deployments can disable unrestricted request paths and require allowlisted roots
- request paths are validated before execution and rejected early by the API when unsafe

## Running

### Validate the environment

```powershell
cfd-agent check-solvers
cfd-agent validate-request --request-file .\examples\mock_experiment_request.json
```

### Run one experiment

```powershell
cfd-agent run --request-file .\examples\mock_experiment_request.json --output summary
cfd-agent run --request-file .\examples\mock_experiment_request.json --output report
```

### Run a holdout benchmark

```powershell
cfd-agent benchmark --request-file .\examples\mock_experiment_request.json --output report
```

### Serve the API

```powershell
cfd-agent serve --host 127.0.0.1 --port 8000
```

Available endpoints:

- `POST /experiments`
- `GET /experiments/{id}`
- `GET /experiments/{id}/status`
- `GET /experiments/{id}/polar`
- `GET /experiments/{id}/report`

## Real Solver Mode

Mock mode remains the safe default. To enable real solvers, opt in explicitly.

### XFOIL

Environment:

- `CFD_AGENT_ENABLE_XFOIL=true`
- `CFD_AGENT_XFOIL_BIN=<path-to-xfoil>` optional if `xfoil` is already on `PATH`

Request expectations:

- set `lf_solver.adapter_name` to `xfoil`
- use a NACA-like geometry name such as `naca2412`, or provide `geometry.coordinates_uri` pointing to a local airfoil coordinate file
- optionally set `lf_solver.settings.work_root` or `CFD_AGENT_XFOIL_WORK_ROOT` to preserve the XFOIL input script, polar file, and captured logs

The adapter uses a standard batch flow with `PACC` and `ASEQ` and parses the generated XFOIL polar table.

### SU2

Environment:

- `CFD_AGENT_ENABLE_SU2=true`
- `CFD_AGENT_SU2_BIN=<path-to-SU2_CFD>` optional if `SU2_CFD` is already on `PATH`
- `CFD_AGENT_SU2_CONFIG_TEMPLATE=<path-to-base-config>` optional if the request already supplies `hf_solver.settings.config_template`

Request expectations:

- set `hf_solver.adapter_name` to `su2`
- provide `hf_solver.settings.config_template` when not using the environment variable
- optionally set `hf_solver.settings.work_root` to keep stable per-anchor case directories
- ensure the base SU2 config already references a valid mesh and any solver-specific settings you need

The adapter renders one config per anchor point, runs `SU2_CFD config.cfg`, and parses the final history CSV row for `CL`, `CD`, and `CM`.

### Hardened API / path policy

For trusted local development, request payloads may include local paths such as:

- `geometry.coordinates_uri`
- `lf_solver.settings.work_root`
- `hf_solver.settings.config_template`
- `hf_solver.settings.work_root`

For API deployments that should reject arbitrary local path access, disable trusted-local paths and configure allowlisted roots:

- `CFD_AGENT_ALLOW_TRUSTED_LOCAL_PATHS=false`
- `CFD_AGENT_ALLOWED_INPUT_ROOTS=<root1><pathsep><root2>`
- `CFD_AGENT_ALLOWED_OUTPUT_ROOTS=<root1><pathsep><root2>`

In hardened mode, request-controlled paths must stay within the configured allowlists or the API returns a validation error before execution begins.

## Example Workflow

Example request:

- [examples/mock_experiment_request.json](examples/mock_experiment_request.json)

Example benchmark report:

- [examples/mock_holdout_benchmark_report.md](examples/mock_holdout_benchmark_report.md)

The benchmark report was generated from the example request in mock mode and compares LF baseline error against corrected-polar error on automatically selected holdout AoA points.

## Environment Variables

Core runtime:

- `CFD_AGENT_STORAGE_ROOT`
- `CFD_AGENT_DATABASE_URL`
- `CFD_AGENT_DEFAULT_LOW_FIDELITY_ADAPTER`
- `CFD_AGENT_DEFAULT_HIGH_FIDELITY_ADAPTER`
- `CFD_AGENT_ALLOW_TRUSTED_LOCAL_PATHS`
- `CFD_AGENT_ALLOWED_INPUT_ROOTS`
- `CFD_AGENT_ALLOWED_OUTPUT_ROOTS`
- `CFD_AGENT_HF_EXECUTION_BACKEND`
- `CFD_AGENT_HF_WORK_ROOT`
- `CFD_AGENT_HF_SLURM_PARTITION`

`CFD_AGENT_HF_EXECUTION_BACKEND=slurm` is reserved for future HPC work but is not executable yet. The current application raises a clear `NotImplementedError` at backend construction time; keep this value at `local` for the supported mock-first and real-local workflows.

Real solver gating:

- `CFD_AGENT_ENABLE_XFOIL`
- `CFD_AGENT_XFOIL_BIN`
- `CFD_AGENT_XFOIL_WORK_ROOT`
- `CFD_AGENT_ENABLE_SU2`
- `CFD_AGENT_SU2_BIN`
- `CFD_AGENT_SU2_CONFIG_TEMPLATE`
- `CFD_AGENT_SU2_HISTORY_FILENAME`

LLM:

- `CFD_AGENT_LLM_BACKEND`
- `CFD_AGENT_LLM_TIMEOUT_SECONDS`
- `CFD_AGENT_OPENAI_MODEL`
- `CFD_AGENT_OPENAI_BASE_URL`
- `CFD_AGENT_OPENAI_API_KEY`
- `OPENAI_API_KEY`

Optional tracking:

- `CFD_AGENT_ENABLE_MLFLOW`
- `CFD_AGENT_MLFLOW_TRACKING_URI`
- `CFD_AGENT_MLFLOW_EXPERIMENT_NAME`

## Testing

Run the narrow mock-first suite:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_smoke.py" -v
python -m unittest discover -s tests -p "test_orchestration_graph.py" -v
python -m unittest discover -s tests -p "test_holdout_benchmark.py" -v
python -m unittest discover -s tests -p "test_real_solver_paths.py" -v
```

Run the full suite:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Conditional real-solver smoke tests are skipped automatically unless the local toolchain is installed and explicitly enabled.

## Current Limitations

- XFOIL support is best when using built-in NACA shapes or local coordinate files without complicated preprocessing.
- Hardened path validation only covers request-controlled local paths. Operator-controlled environment variables still need ordinary deployment hygiene.
- SU2 support expects the user to provide a working base config and mesh; mesh generation and case setup are not automated yet.
- HF execution is still synchronous. The `slurm` backend seam exists, but actual submission and result collection are not implemented.
- Choosing `hf_execution_backend=slurm` is intentionally unsupported today and fails early with an explicit message instead of silently pretending to submit jobs.
- SQLite currently stores full `ExperimentState` JSON snapshots, which is simple for MVP use but not optimized for analytics queries.
- Postgres and MLflow remain optional and are not exercised in the default test path.
