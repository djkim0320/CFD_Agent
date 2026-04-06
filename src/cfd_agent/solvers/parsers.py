"""Shared parser and normalized-result builders for solver adapters."""

from __future__ import annotations

import csv
from io import StringIO
import re
from typing import Sequence

from cfd_agent.domain import (
    AerodynamicCoefficients,
    AnalysisRequest,
    Fidelity,
    HFAnchorRequest,
    HFAnchorResult,
    PolarCurve,
    PolarPoint,
    SampleSource,
    SolverRunMetadata,
    SolverRunStatus,
)
from cfd_agent.solvers.contracts import (
    CapturedProcessOutput,
    ParsedPolarRecord,
    SolverAdapterResult,
)


REQUIRED_COLUMNS = {"aoa_deg", "cl", "cd", "cm"}
SU2_CL_COLUMNS = ("CL", "CLift", "CL_TOTAL", "LIFT", "CLift(Total)")
SU2_CD_COLUMNS = ("CD", "CDrag", "CD_TOTAL", "DRAG", "CDrag(Total)")
SU2_CM_COLUMNS = ("CMZ", "CM_Z", "CMz", "CM_PITCH", "CMy", "CMY")


def parse_csv_polar_records(text: str) -> list[ParsedPolarRecord]:
    """Parse a simple CSV-formatted polar output into normalized rows."""
    normalized_text = text.strip()
    if not normalized_text:
        msg = "solver output is empty"
        raise ValueError(msg)

    reader = csv.DictReader(StringIO(normalized_text))
    fieldnames = set(reader.fieldnames or [])
    if not REQUIRED_COLUMNS.issubset(fieldnames):
        msg = "solver output must include aoa_deg, cl, cd, and cm columns"
        raise ValueError(msg)

    records: list[ParsedPolarRecord] = []
    for row in reader:
        if row is None or not any((value or "").strip() for value in row.values()):
            continue
        records.append(
            ParsedPolarRecord(
                aoa_deg=float(row["aoa_deg"]),
                cl=float(row["cl"]),
                cd=float(row["cd"]),
                cm=float(row["cm"]),
            )
        )

    if not records:
        msg = "solver output did not contain any aerodynamic rows"
        raise ValueError(msg)

    return records


def parse_xfoil_polar_records(text: str) -> list[ParsedPolarRecord]:
    """Parse an XFOIL polar table into normalized records."""
    normalized_text = text.strip()
    if not normalized_text:
        msg = "xfoil polar output is empty"
        raise ValueError(msg)

    numeric_rows: list[ParsedPolarRecord] = []
    for line in normalized_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "---")):
            continue
        if "alpha" in stripped.lower() and "cl" in stripped.lower():
            continue
        if not re.match(r"^[+-]?\d", stripped):
            continue

        parts = stripped.split()
        if len(parts) < 5:
            continue

        numeric_rows.append(
            ParsedPolarRecord(
                aoa_deg=float(parts[0]),
                cl=float(parts[1]),
                cd=float(parts[2]),
                cm=float(parts[4]),
            )
        )

    if not numeric_rows:
        msg = "xfoil polar output did not contain any aerodynamic rows"
        raise ValueError(msg)

    return numeric_rows


def parse_su2_history_record(text: str, *, aoa_deg: float) -> ParsedPolarRecord:
    """Parse the final SU2 history CSV row into one normalized record."""
    normalized_text = text.strip()
    if not normalized_text:
        msg = "su2 history output is empty"
        raise ValueError(msg)

    reader = csv.DictReader(StringIO(normalized_text))
    rows = [row for row in reader if row is not None and any((value or "").strip() for value in row.values())]
    if not rows:
        msg = "su2 history output did not contain any aerodynamic rows"
        raise ValueError(msg)

    last_row = rows[-1]
    normalized_lookup = {key.strip().upper(): value for key, value in last_row.items() if key is not None}

    def lookup(columns: Sequence[str], coefficient_name: str) -> float:
        for column in columns:
            if column.upper() in normalized_lookup:
                return float(normalized_lookup[column.upper()])
        msg = f"su2 history output is missing a {coefficient_name} column"
        raise ValueError(msg)

    return ParsedPolarRecord(
        aoa_deg=aoa_deg,
        cl=lookup(SU2_CL_COLUMNS, "CL"),
        cd=lookup(SU2_CD_COLUMNS, "CD"),
        cm=lookup(SU2_CM_COLUMNS, "CM"),
    )


def build_low_fidelity_result(
    *,
    analysis_id: str,
    request: AnalysisRequest,
    solver_name: str,
    solver_version: str,
    records: Sequence[ParsedPolarRecord],
    wall_time_seconds: float,
    captured_output: CapturedProcessOutput | None = None,
    artifacts_uri: str | None = None,
) -> SolverAdapterResult:
    """Build the normalized LF result schema from parsed aerodynamic records."""
    run_id = f"{analysis_id}-{solver_name}-lf-sweep"
    points = [
        PolarPoint(
            condition=request.operating_point.model_copy(update={"aoa_deg": record.aoa_deg}),
            coefficients=AerodynamicCoefficients(cl=record.cl, cd=record.cd, cm=record.cm),
            source=SampleSource.LOW_FIDELITY,
            run_id=run_id,
        )
        for record in records
    ]

    run_metadata = SolverRunMetadata(
        run_id=run_id,
        analysis_id=analysis_id,
        solver_name=solver_name,
        solver_version=solver_version,
        fidelity=Fidelity.LOW,
        status=SolverRunStatus.SUCCEEDED,
        condition=None,
        wall_time_seconds=wall_time_seconds,
        artifacts_uri=artifacts_uri,
        settings_snapshot=request.lf_solver.settings,
    )

    return SolverAdapterResult(
        solver_name=solver_name,
        solver_version=solver_version,
        fidelity=Fidelity.LOW,
        source=SampleSource.LOW_FIDELITY,
        requested_aoa_deg=[record.aoa_deg for record in records],
        polar_curve=PolarCurve(
            source=SampleSource.LOW_FIDELITY,
            label=f"{solver_name} sweep",
            points=points,
        ),
        solver_runs=[run_metadata],
        captured_output=captured_output,
    )


def build_high_fidelity_result(
    *,
    analysis_id: str,
    request: AnalysisRequest,
    solver_name: str,
    solver_version: str,
    anchor_requests: Sequence[HFAnchorRequest],
    records: Sequence[ParsedPolarRecord],
    wall_time_seconds_per_anchor: float,
    captured_output: CapturedProcessOutput | None = None,
) -> SolverAdapterResult:
    """Build the normalized HF result schema from parsed aerodynamic records."""
    record_by_aoa = {round(record.aoa_deg, 8): record for record in records}
    requested_aoa_deg = [anchor.condition.aoa_deg for anchor in anchor_requests]

    points: list[PolarPoint] = []
    run_records: list[SolverRunMetadata] = []
    anchor_results: list[HFAnchorResult] = []

    for index, anchor_request in enumerate(anchor_requests):
        aoa_key = round(anchor_request.condition.aoa_deg, 8)
        if aoa_key not in record_by_aoa:
            msg = f"missing aerodynamic record for anchor AoA {anchor_request.condition.aoa_deg}"
            raise ValueError(msg)

        record = record_by_aoa[aoa_key]
        run_id = f"{analysis_id}-{solver_name}-hf-{index:03d}"
        point = PolarPoint(
            condition=anchor_request.condition,
            coefficients=AerodynamicCoefficients(cl=record.cl, cd=record.cd, cm=record.cm),
            source=SampleSource.HIGH_FIDELITY,
            run_id=run_id,
        )
        run_metadata = SolverRunMetadata(
            run_id=run_id,
            analysis_id=analysis_id,
            solver_name=solver_name,
            solver_version=solver_version,
            fidelity=Fidelity.HIGH,
            status=SolverRunStatus.SUCCEEDED,
            condition=anchor_request.condition,
            iteration_index=anchor_request.iteration_index,
            wall_time_seconds=wall_time_seconds_per_anchor,
            settings_snapshot=request.hf_solver.settings,
        )

        points.append(point)
        run_records.append(run_metadata)
        anchor_results.append(
            HFAnchorResult(
                anchor_request=anchor_request,
                run_metadata=run_metadata,
                polar_point=point,
            )
        )

    return SolverAdapterResult(
        solver_name=solver_name,
        solver_version=solver_version,
        fidelity=Fidelity.HIGH,
        source=SampleSource.HIGH_FIDELITY,
        requested_aoa_deg=requested_aoa_deg,
        polar_curve=PolarCurve(
            source=SampleSource.HIGH_FIDELITY,
            label=f"{solver_name} anchors",
            points=points,
        ),
        solver_runs=run_records,
        anchor_results=anchor_results,
        captured_output=captured_output,
    )
