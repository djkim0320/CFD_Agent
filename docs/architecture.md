# Multi-Fidelity Aerodynamic Analysis Architecture

## Current System

The repository now contains a runnable MVP for 2D airfoil studies with:

- mock LF and HF solvers for local and CI use
- environment-gated XFOIL and SU2 adapters
- LangGraph orchestration
- additive discrepancy correction with uncertainty
- verification and adaptive HF refinement
- SQLite metadata plus filesystem artifacts
- FastAPI and CLI entry points

The system remains 2D-airfoil-first, but the schema surface keeps geometry and condition fields explicit enough to extend toward 3D wings later.

## Main Flow

1. Parse and validate the experiment request.
2. Run the LF sweep over the full AoA grid.
3. Detect aerodynamic regimes from derivative and curvature features.
4. Select initial HF anchors from sweep bounds, near-zero AoA, design AoA, curvature peaks, and stall-neighborhood points.
5. Run HF at the selected anchors.
6. Fit an additive discrepancy model for `CL`, `CD`, and `CM`.
7. Predict an HF-equivalent corrected polar across the full LF AoA sweep with uncertainty.
8. Verify convergence, sanity checks, uncertainty thresholds, and optional holdout performance.
9. If needed, propose more HF anchors and loop.
10. Persist artifacts and expose status, corrected polar, and report views.

## Runtime Components

- `api`: synchronous HTTP entry points for local and development usage
- `cli`: request validation, solver capability checks, experiment execution, and benchmarking
- `orchestration`: deterministic LangGraph workflow
- `solvers`: request-aware routing between mock and real adapters
- `storage`: SQLite repository plus local artifact store
- `verification`: policy decisions and holdout benchmarking

## Workflow Diagram

```mermaid
flowchart TD
    A["POST /experiments or CLI run"] --> B["Requirement parsing and workflow planning"]
    B --> C["ExperimentState persisted to SQLite"]
    C --> D["run_lf_sweep"]
    D --> E{"LF adapter"}
    E -->|"mock-lf"| F["Deterministic synthetic LF polar"]
    E -->|"xfoil"| G["XFOIL subprocess\n(batch PACC/ASEQ)"]
    F --> H["detect_regimes"]
    G --> H
    H --> I["select_initial_hf_anchors"]
    I --> J["run_hf"]
    J --> K{"HF adapter / backend"}
    K -->|"mock-hf"| L["Deterministic synthetic HF anchors"]
    K -->|"su2 + local"| M["SU2 subprocess\n(one config per anchor)"]
    K -->|"future slurm"| N["Remote submission seam"]
    L --> O["fit_correction"]
    M --> O
    O --> P["Corrected polar + uncertainty"]
    P --> Q["verify"]
    Q -->|"pass"| R["finalize_report"]
    Q -->|"needs_more_hf"| S["select_more_hf_if_needed"]
    S --> J
    Q -->|"fail"| R
    R --> T["Artifact store"]
    R --> U["Experiment report"]
    T --> V["GET /experiments/{id}"]
    U --> V
```

## Solver Integration Paths

### LF

- `mock-lf`: default deterministic synthetic path
- `xfoil`: environment-gated real path

XFOIL assumptions:

- either a NACA-style geometry name such as `naca2412`
- or a local `coordinates_uri`
- the adapter writes a batch script, runs XFOIL, and parses the generated polar table

### HF

- `mock-hf`: default deterministic synthetic path
- `su2`: environment-gated real path

SU2 assumptions:

- one external SU2 case per anchor point
- a valid config template and mesh already exist
- the adapter renders anchor-specific configs and parses the final history CSV row

## Storage Model

Metadata:

- SQLite by default
- full `ExperimentState` JSON snapshots
- persisted status, stage, and timestamps

Artifacts:

- request and state JSON
- LF polar JSON
- HF anchor results JSON
- corrected polar JSON
- verification report JSON
- solver run metadata JSON
- final report JSON and markdown

Optional hooks:

- MLflow tracker
- Postgres repository adapter

## Validation and Benchmarking

The project now includes two local validation surfaces:

- `cfd-agent check-solvers`
  - shows mock and real adapter availability and enablement
- `cfd-agent validate-request --request-file ...`
  - validates one request and summarizes selected solver paths

For post-run quality checks:

- `cfd-agent benchmark --request-file ...`
  - executes the workflow
  - chooses explicit or deterministic default holdout AoA points
  - compares LF baseline vs corrected predictions against fresh HF holdout evaluations

## Known Boundaries

- The orchestration layer is deterministic and synchronous for the local path.
- The `slurm` backend is still a future execution seam, not a finished scheduler integration.
- SU2 integration depends on user-provided case setup details rather than automated mesh generation.
- Real solver support is deliberately opt-in so mock-only development remains safe and reproducible.
