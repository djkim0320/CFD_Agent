# AGENTS.md

## Mission
Build an LLM-orchestrated multi-fidelity aerodynamic analysis and design automation framework.

## MVP scope
- Start with 2D airfoil analysis first.
- Run a low-fidelity solver across a full AoA range.
- Run a high-fidelity solver only on selected AoA anchor points.
- Train a correction model that predicts HF-equivalent CL/CD/CM across the full AoA range with uncertainty.
- Support iterative refinement when uncertainty or verification thresholds are not satisfied.
- Keep real external solver integrations optional; mock solvers must exist so the project runs locally and in CI.

## Preferred stack
- Python 3.11+
- FastAPI
- Pydantic v2
- LangGraph
- scikit-learn for the first surrogate/correction model
- MLflow for optional experiment tracking
- SQLite/local file store for dev, extensible to Postgres later
- XFOIL adapter interface for LF
- SU2 adapter interface for HF

## Working rules
- Inspect the existing repository before making changes.
- Extend the current structure if it already exists; do not force a rewrite.
- Keep changes narrow and reviewable.
- Do not touch unrelated files.
- Never hardcode secrets or machine-specific absolute paths.
- Keep public interfaces typed.
- Add tests for changed behavior.
- Run the narrowest useful tests after each task.
- Prefer deterministic mock data for tests.
- Document every new public module briefly.
- End each task with:
  1. changed files
  2. commands run
  3. test results
  4. remaining risks / TODOs