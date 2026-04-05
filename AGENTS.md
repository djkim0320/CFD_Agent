# AGENTS.md

## Scope
- Work inside the existing `CFD_Agent` architecture; do not rewrite the project from scratch.
- Preserve the mock-first local workflow unless a task explicitly requires real external tools.
- Keep diffs narrow, typed, and reviewable.

## Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
$env:PYTHONPATH = "src"
```

## Common Test Commands
- Narrow tests:
```powershell
python -m unittest discover -s tests -p "test_high_fidelity_pipeline.py" -v
python -m unittest discover -s tests -p "test_runtime_verification_policy.py" -v
python -m unittest discover -s tests -p "test_storage_backends.py" -v
```
- Full suite:
```powershell
python -m unittest discover -s tests -v
```

## Solver Gating
- Default supported local path:
  - LF: `mock-lf`
  - HF: `mock-hf`
  - HF execution backend: `local`
- Real solver adapters are opt-in:
  - XFOIL: set `CFD_AGENT_ENABLE_XFOIL=true`
  - SU2: set `CFD_AGENT_ENABLE_SU2=true`
- `CFD_AGENT_HF_EXECUTION_BACKEND=slurm` is not implemented yet and should remain unsupported until a real submission/polling path exists.

## Working Rules
- Inspect the current repository before editing.
- Preserve public APIs where possible.
- Add focused regression tests for any behavior change.
- Do not hardcode secrets or machine-specific absolute paths.
- Document new public module boundaries briefly.

## Done Criteria
- Run the narrowest useful tests for the changed area.
- Keep mock-only local development working.
- End with:
  1. changed files
  2. commands run
  3. tests run and results
  4. remaining risks / TODOs
