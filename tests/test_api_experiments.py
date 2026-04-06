"""API tests for experiment execution and inspection endpoints."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from cfd_agent.api import create_app
from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    CorrectedPolarCurve,
    ExperimentReportArtifact,
    ExperimentState,
    ExperimentStatus,
    ExperimentStatusView,
    Fidelity,
    FlightCondition,
    SolverSpec,
    VerificationStatus,
    VerificationThresholds,
)
from cfd_agent.settings import AppSettings, get_settings


def make_request() -> AnalysisRequest:
    """Create a representative request payload for API tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_deg=-6.0, stop_deg=18.0, step_deg=1.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(design_aoa_deg=6.0),
        verification_policy=VerificationThresholds(),
    )


class ExperimentApiTests(unittest.TestCase):
    """Verify the FastAPI experiment endpoints in mock mode."""

    def tearDown(self) -> None:
        """Clear cached settings after each test."""
        get_settings.cache_clear()

    def test_experiment_endpoints_run_and_return_domain_models(self) -> None:
        """The API should create and expose experiments through the new routes."""
        request = make_request()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = AppSettings(
                storage_root=root / "artifacts",
                database_url=f"sqlite:///{(root / 'cfd_agent.db').as_posix()}",
            )
            client = TestClient(create_app(settings=settings))

            create_response = client.post("/experiments", json=request.model_dump(mode="json"))
            self.assertEqual(create_response.status_code, 201)
            created_state = ExperimentState.model_validate(create_response.json())
            self.assertEqual(created_state.status, ExperimentStatus.COMPLETED)
            self.assertIsNotNone(created_state.report)
            self.assertIsNotNone(created_state.corrected_polar)
            self.assertIsNotNone(created_state.verification_report)
            self.assertEqual(created_state.verification_report.status, VerificationStatus.PASS)

            get_response = client.get(f"/experiments/{created_state.analysis_id}")
            self.assertEqual(get_response.status_code, 200)
            fetched_state = ExperimentState.model_validate(get_response.json())
            self.assertEqual(fetched_state.analysis_id, created_state.analysis_id)

            status_response = client.get(f"/experiments/{created_state.analysis_id}/status")
            self.assertEqual(status_response.status_code, 200)
            status_view = ExperimentStatusView.model_validate(status_response.json())
            self.assertEqual(status_view.status, ExperimentStatus.COMPLETED)
            self.assertEqual(status_view.verification_status, VerificationStatus.PASS)

            polar_response = client.get(f"/experiments/{created_state.analysis_id}/polar")
            self.assertEqual(polar_response.status_code, 200)
            polar = CorrectedPolarCurve.model_validate(polar_response.json())
            self.assertGreater(len(polar.points), 0)

            report_response = client.get(f"/experiments/{created_state.analysis_id}/report")
            self.assertEqual(report_response.status_code, 200)
            report = ExperimentReportArtifact.model_validate(report_response.json())
            self.assertEqual(report.analysis_id, created_state.analysis_id)
            self.assertIn(created_state.analysis_id, report.markdown)

    def test_api_rejects_unsafe_request_paths_in_hardened_mode(self) -> None:
        """Hardened API mode should reject request-controlled paths outside the allowlist."""
        request = make_request()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            allowed_input = root / "allowed_inputs"
            allowed_output = root / "allowed_outputs"
            allowed_input.mkdir()
            allowed_output.mkdir()
            outside_output = root / "outside_outputs" / "hf_runs"
            settings = AppSettings(
                storage_root=root / "artifacts",
                database_url=f"sqlite:///{(root / 'cfd_agent.db').as_posix()}",
                allow_trusted_local_paths=False,
                allowed_input_roots=[allowed_input],
                allowed_output_roots=[allowed_output],
            )
            client = TestClient(create_app(settings=settings))
            hardened_request = request.model_copy(
                update={
                    "hf_solver": SolverSpec(
                        fidelity=Fidelity.HIGH,
                        adapter_name="mock-hf",
                        settings={"work_root": str(outside_output)},
                    )
                }
            )

            response = client.post("/experiments", json=hardened_request.model_dump(mode="json"))

            self.assertEqual(response.status_code, 422)
            self.assertIn("hf_solver.settings['work_root']", response.json()["detail"])
