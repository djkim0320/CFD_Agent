"""Normalized solver result contracts shared by all adapters."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, model_validator

from cfd_agent.domain import (
    Fidelity,
    HFAnchorResult,
    PolarCurve,
    SampleSource,
    SolverRunMetadata,
)


MODEL_CONFIG = ConfigDict(extra="forbid")


class SolverCommand(BaseModel):
    """Declarative subprocess command specification."""

    model_config = MODEL_CONFIG

    executable: str = Field(min_length=1)
    arguments: list[str] = Field(default_factory=list)
    working_directory: str | None = None
    environment: dict[str, str] = Field(default_factory=dict)
    stdin_text: str | None = None
    timeout_seconds: NonNegativeFloat | None = None


class CapturedProcessOutput(BaseModel):
    """Normalized subprocess output captured from a real solver wrapper."""

    model_config = MODEL_CONFIG

    command: SolverCommand
    return_code: int
    stdout: str = ""
    stderr: str = ""
    duration_seconds: NonNegativeFloat = 0.0


class ParsedPolarRecord(BaseModel):
    """Normalized parsed aerodynamic row used by real and mock adapters."""

    model_config = MODEL_CONFIG

    aoa_deg: float
    cl: float
    cd: NonNegativeFloat
    cm: float


class SolverAdapterResult(BaseModel):
    """Single normalized result schema returned by every solver adapter."""

    model_config = MODEL_CONFIG

    solver_name: str = Field(min_length=1)
    solver_version: str
    fidelity: Fidelity
    source: SampleSource
    requested_aoa_deg: list[float] = Field(default_factory=list)
    polar_curve: PolarCurve
    solver_runs: list[SolverRunMetadata] = Field(default_factory=list)
    anchor_results: list[HFAnchorResult] = Field(default_factory=list)
    captured_output: CapturedProcessOutput | None = None

    @model_validator(mode="after")
    def validate_result(self) -> "SolverAdapterResult":
        """Ensure the normalized result stays internally consistent."""
        expected_source = (
            SampleSource.LOW_FIDELITY if self.fidelity == Fidelity.LOW else SampleSource.HIGH_FIDELITY
        )
        if self.source != expected_source:
            msg = "source does not match the declared solver fidelity"
            raise ValueError(msg)

        if not self.solver_runs:
            msg = "solver_runs must contain at least one run record"
            raise ValueError(msg)

        for run in self.solver_runs:
            if run.fidelity != self.fidelity:
                msg = "all solver run records must match the adapter fidelity"
                raise ValueError(msg)

        point_aoa_deg = [round(point.condition.aoa_deg, 8) for point in self.polar_curve.points]
        expected_aoa_deg = [round(value, 8) for value in self.requested_aoa_deg]

        if expected_aoa_deg and sorted(point_aoa_deg) != sorted(expected_aoa_deg):
            msg = "polar curve AoA values must match the requested AoA values"
            raise ValueError(msg)

        for point in self.polar_curve.points:
            if point.source != self.source:
                msg = "all polar points must use the result source"
                raise ValueError(msg)

        if self.fidelity == Fidelity.LOW and self.anchor_results:
            msg = "low-fidelity results must not contain HF anchor results"
            raise ValueError(msg)

        if self.fidelity == Fidelity.HIGH and self.anchor_results:
            if len(self.anchor_results) != len(self.polar_curve.points):
                msg = "high-fidelity anchor results must align with the HF polar points"
                raise ValueError(msg)

        return self
