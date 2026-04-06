# Runbook

## Local Development

### 1. Install and verify

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

### 2. Inspect solver availability

```powershell
cfd-agent check-solvers
```

Expected local default:

- `mock-lf` and `mock-hf` available
- `xfoil` and `su2` disabled unless explicitly enabled

### 3. Validate one request

```powershell
cfd-agent validate-request --request-file .\examples\mock_experiment_request.json
```

### 4. Run the example workflow

```powershell
cfd-agent run --request-file .\examples\mock_experiment_request.json --output summary
cfd-agent benchmark --request-file .\examples\mock_experiment_request.json --output report
```

### 5. Serve the API

```powershell
cfd-agent serve --host 127.0.0.1 --port 8000
```

## Enabling XFOIL

```powershell
$env:CFD_AGENT_ENABLE_XFOIL = "true"
$env:CFD_AGENT_XFOIL_BIN = "C:\\path\\to\\xfoil.exe"
```

Request notes:

- choose `lf_solver.adapter_name = "xfoil"`
- prefer a NACA-style geometry name, or provide `geometry.coordinates_uri`
- set `lf_solver.settings.work_root` or `CFD_AGENT_XFOIL_WORK_ROOT` if you want stable XFOIL artifacts for debugging

Validation:

```powershell
cfd-agent check-solvers
cfd-agent validate-request --request-file .\your_request.json
```

## Enabling SU2

```powershell
$env:CFD_AGENT_ENABLE_SU2 = "true"
$env:CFD_AGENT_SU2_BIN = "C:\\path\\to\\SU2_CFD.exe"
$env:CFD_AGENT_SU2_CONFIG_TEMPLATE = "C:\\path\\to\\base.cfg"
```

Request notes:

- choose `hf_solver.adapter_name = "su2"`
- provide `hf_solver.settings.config_template` if not using the environment variable
- set `hf_solver.settings.work_root` if you want stable per-anchor case directories beneath a known root
- ensure the base config already references a valid mesh and solver setup

## Hardened API / Path Policy

The default repo workflow assumes a trusted local operator. That means request payloads may point at local files that already exist on the same machine.

If you expose the API to less-trusted callers, disable unrestricted request paths and set allowlists:

```powershell
$env:CFD_AGENT_ALLOW_TRUSTED_LOCAL_PATHS = "false"
$env:CFD_AGENT_ALLOWED_INPUT_ROOTS = "C:\\cfd\\inputs;C:\\cfd\\templates"
$env:CFD_AGENT_ALLOWED_OUTPUT_ROOTS = "C:\\cfd\\work"
```

In hardened mode:

- `geometry.coordinates_uri` must stay within an allowed input root
- `hf_solver.settings.config_template` must stay within an allowed input root
- `lf_solver.settings.work_root` and `hf_solver.settings.work_root` must stay within an allowed output root
- unsafe request paths are rejected before execution starts

## Future HPC / Slurm Path

The orchestration layer already depends on an execution backend abstraction, so the future Slurm path should plug in beneath `HighFidelityExecutionBackend` rather than changing the workflow graph.

Current status:

- `hf_execution_backend=slurm` is a documented placeholder only
- backend construction fails fast with `NotImplementedError`
- supported execution today is still `hf_execution_backend=local`

Recommended rollout:

1. render one case directory per HF anchor
2. submit a Slurm job array or per-anchor jobs
3. persist submission IDs and working directories as artifacts
4. poll job states and collect result files
5. translate Slurm outcomes into the same normalized `SolverAdapterResult` contract

What still needs implementation:

- `sbatch` submission builder
- job-status polling
- timeout and cancellation policy
- artifact staging back into local storage
- retry policy for preemption and node failures

## Operating Assumptions

- mock mode is the default and should remain the safest development path
- real-solver execution should be enabled only after local validation passes
- holdout benchmarking is currently most reliable when holdout AoA points come from the LF sweep grid
