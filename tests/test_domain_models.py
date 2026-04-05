"""Validation and serialization tests for core domain schemas."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

from pydantic import ValidationError

from cfd_agent.domain import (
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    AirfoilGeometryParameters,
    AnalysisRequest,
    AoASweepRequest,
    CorrectedPolarCurve,
    CorrectedPolarPoint,
    ExperimentResult,
    ExperimentState,
    ExperimentStatus,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    HFAnchorResult,
    PolarCurve,
    PolarPoint,
    SampleSource,
    SolverRunMetadata,
    SolverRunStatus,
    SolverSpec,
    VerificationReport,
    VerificationStatus,
)


def make_request() -> AnalysisRequest:
    """Create a representative analysis request."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.5,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=2.0, mach=0.15, reynolds=2_000_000.0),
        aoa_sweep=AoASweepRequest(start_aoa_deg=-4.0, stop_aoa_deg=10.0, step_aoa_deg=3.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
    )


class DomainModelTests(unittest.TestCase):
    """Focused unit tests for domain validation and serialization."""

    def test_flight_condition_rejects_negative_reynolds(self) -> None:
        """Negative Reynolds numbers should fail validation."""
        with self.assertRaises(ValidationError):
            FlightCondition(aoa_deg=3.0, mach=0.1, reynolds=-1.0)

    def test_aoa_sweep_values_include_requested_stop(self) -> None:
        """Sweep values should preserve the requested stop AoA."""
        sweep = AoASweepRequest(start_aoa_deg=-5.0, stop_aoa_deg=5.0, step_aoa_deg=4.0)
        self.assertEqual(sweep.values(), [-5.0, -1.0, 3.0, 5.0])

    def test_analysis_request_rejects_wrong_solver_roles(self) -> None:
        """LF and HF solver fidelities should not be swappable."""
        with self.assertRaises(ValidationError):
            AnalysisRequest(
                geometry=AirfoilGeometryParameters(name="naca0012"),
                operating_point=FlightCondition(aoa_deg=0.0, mach=0.05, reynolds=800_000.0),
                aoa_sweep=AoASweepRequest(
                    start_aoa_deg=-2.0, stop_aoa_deg=8.0, step_aoa_deg=1.0
                ),
                lf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="wrong"),
                hf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="wrong"),
            )

    def test_solver_spec_accepts_nested_settings_payload(self) -> None:
        """Solver settings should support nested JSON-like config for future adapters."""
        solver_spec = SolverSpec(
            fidelity=Fidelity.HIGH,
            adapter_name="su2",
            settings={
                "config_template": "cases/base.cfg",
                "config_overrides": {
                    "EXT_ITER": 500,
                    "MARKER_MONITORING": ["airfoil"],
                },
            },
        )

        payload = solver_spec.model_dump(mode="json")

        self.assertEqual(payload["settings"]["config_overrides"]["EXT_ITER"], 500)
        self.assertEqual(
            payload["settings"]["config_overrides"]["MARKER_MONITORING"],
            ["airfoil"],
        )

    def test_solver_spec_rejects_non_json_settings_payload(self) -> None:
        """Solver settings should still reject unsupported non-serializable objects."""
        with self.assertRaises(ValidationError):
            SolverSpec(
                fidelity=Fidelity.HIGH,
                adapter_name="su2",
                settings={"config_overrides": object()},
            )

    def test_polar_curve_rejects_duplicate_aoa_values(self) -> None:
        """Duplicate AoA points should fail polar-curve validation."""
        point = PolarPoint(
            condition=FlightCondition(aoa_deg=1.0, mach=0.1, reynolds=1_000_000.0),
            coefficients=AerodynamicCoefficients(cl=0.4, cd=0.01, cm=-0.02),
            source=SampleSource.LOW_FIDELITY,
        )
        with self.assertRaises(ValidationError):
            PolarCurve(source=SampleSource.LOW_FIDELITY, points=[point, point])

    def test_solver_run_metadata_rejects_inverted_timestamps(self) -> None:
        """Solver runs should not complete before they start."""
        with self.assertRaises(ValidationError):
            SolverRunMetadata(
                analysis_id="analysis-123",
                solver_name="mock-lf",
                fidelity=Fidelity.LOW,
                status=SolverRunStatus.FAILED,
                started_at=datetime(2026, 4, 5, 12, 0, tzinfo=timezone.utc),
                completed_at=datetime(2026, 4, 5, 11, 59, tzinfo=timezone.utc),
            )

    def test_high_fidelity_anchor_result_requires_hf_sample_on_success(self) -> None:
        """Successful HF anchor results should carry an HF polar point."""
        anchor_request = HFAnchorRequest(
            analysis_id="analysis-123",
            condition=FlightCondition(aoa_deg=4.0, mach=0.1, reynolds=1_000_000.0),
            selection_reason="uncertainty peak",
        )
        run_metadata = SolverRunMetadata(
            analysis_id="analysis-123",
            solver_name="mock-hf",
            fidelity=Fidelity.HIGH,
            status=SolverRunStatus.SUCCEEDED,
        )
        with self.assertRaises(ValidationError):
            HFAnchorResult(anchor_request=anchor_request, run_metadata=run_metadata)

    def test_corrected_polar_serializes_uncertainty(self) -> None:
        """Corrected polar outputs should serialize coefficient uncertainty fields."""
        curve = CorrectedPolarCurve(
            model_name="mock-correction",
            training_anchor_count=4,
            points=[
                CorrectedPolarPoint(
                    condition=FlightCondition(aoa_deg=2.0, mach=0.12, reynolds=1_500_000.0),
                    corrected_coefficients=AerodynamicCoefficients(
                        cl=0.52,
                        cd=0.013,
                        cm=-0.04,
                    ),
                    uncertainty=AerodynamicCoefficientUncertainty(
                        cl_std=0.03,
                        cd_std=0.002,
                        cm_std=0.01,
                    ),
                )
            ],
        )

        payload = curve.model_dump(mode="json")

        self.assertEqual(payload["model_name"], "mock-correction")
        self.assertEqual(payload["points"][0]["uncertainty"]["cl_std"], 0.03)
        self.assertEqual(payload["points"][0]["source"], "corrected")

    def test_experiment_state_round_trips_to_json_ready_payload(self) -> None:
        """The orchestration-facing state object should serialize nested outputs cleanly."""
        request = make_request()
        result = ExperimentResult(
            analysis_id="analysis-abc",
            status=ExperimentStatus.COMPLETED,
            verification_report=VerificationReport(
                status=VerificationStatus.PASS,
                evaluated_anchor_count=3,
                summary="Thresholds satisfied.",
            ),
        )
        state = ExperimentState(
            analysis_id="analysis-abc",
            request=request,
            status=ExperimentStatus.COMPLETED,
            current_stage="completed",
            result=result,
        )

        payload = state.model_dump(mode="json")

        self.assertEqual(payload["analysis_id"], "analysis-abc")
        self.assertEqual(payload["request"]["geometry"]["name"], "naca2412")
        self.assertEqual(payload["result"]["verification_report"]["status"], "pass")
