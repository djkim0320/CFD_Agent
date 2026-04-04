# Current Implementation Status and Next Steps

## Implemented End-to-End Path

The current repository supports the following end-to-end development flow:

1. validate a request and local solver capabilities
2. run an LF sweep across the full AoA range
3. detect linear, nonlinear, and stall-transition regions
4. select initial HF anchors
5. run HF anchors through mock or real adapters
6. fit an additive discrepancy correction model
7. verify the corrected polar and optionally refine HF anchors
8. persist metadata and artifacts
9. inspect results through API or CLI
10. benchmark LF vs corrected vs HF on holdout points

## Completed Delivery Slices

### Slice 1: Project Scaffold

- src-layout package
- FastAPI app
- CLI entry point
- import and smoke tests

### Slice 2: Domain and Settings

- typed public schemas
- single `ExperimentState` execution object
- local environment loading

### Slice 3: Solver Contracts

- LF and HF adapter interfaces
- deterministic mock solvers
- normalized solver result contracts

### Slice 4: LF Sweep

- full AoA grid evaluation
- raw polar persistence
- derivative and curvature features
- regime detection heuristics

### Slice 5: Initial HF Execution

- explicit initial anchor policy
- HF runner with retries and failure reporting
- local execution backend seam

### Slice 6: Correction Modeling

- additive discrepancy model
- per-target prediction and uncertainty
- corrected polar assembly

### Slice 7: Verification and Adaptive Refinement

- convergence and sanity checks
- uncertainty-threshold enforcement
- adaptive anchor scoring
- structured `pass / needs_more_hf / fail` output

### Slice 8: Orchestration and Agent Tooling

- LangGraph workflow
- deterministic mock LLM path
- API and CLI experiment surfaces

### Slice 9: Persistence and Tracking

- SQLite repository
- local filesystem artifact store
- optional Postgres and MLflow seams

### Slice 10: Real Solver and Validation Utilities

- environment-gated XFOIL subprocess path
- environment-gated SU2 subprocess path
- request-aware solver routing
- holdout benchmark reporting
- request and solver validation CLI utilities

## Local Development Runbook Summary

- default to `mock-lf` and `mock-hf`
- use SQLite and local artifacts
- use `cfd-agent validate-request` before switching to real solvers
- use `cfd-agent check-solvers` to confirm external binaries are enabled and discoverable
- use `cfd-agent benchmark` to compare LF vs corrected performance on holdouts

Detailed commands are documented in [README.md](../README.md) and [runbook.md](runbook.md).

## Recommended Near-Term Backlog

### 1. Finish Slurm Execution

- implement submission, polling, cancellation, and artifact collection
- keep orchestration unchanged by extending the existing backend seam

### 2. Harden SU2 Case Setup

- add explicit mesh and case validators
- add clearer template requirements
- support richer history-column aliasing and run log capture

### 3. Improve Real-Solver Robustness

- more tolerant XFOIL output parsing
- better handling for coordinate files and path normalization
- adapter-specific error categorization

### 4. Improve Persistence Queryability

- normalize SQLite tables beyond whole-state JSON snapshots
- add migration support
- improve report and benchmark indexing

### 5. Expand Verification

- interpolation-aware holdout comparisons
- calibration checks for predictive uncertainty
- richer physical sanity rules near stall

### 6. Productionization

- async job execution
- durable queueing
- API-level auth and tenancy if needed
- MLflow run lifecycle and richer artifact registration

## Honest Current Limitations

- SU2 integration still depends on a user-provided working config template and mesh.
- The Slurm backend is only a seam today, not an implemented backend.
- Real solver integration is intentionally opt-in and not part of the default test path.
- Holdout benchmarking currently expects holdout AoA values that match or closely align with the LF sweep grid.
