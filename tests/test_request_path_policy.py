"""Focused tests for request-controlled filesystem path hardening."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    Fidelity,
    FlightCondition,
    SolverSpec,
    VerificationThresholds,
)
from cfd_agent.path_policy import RequestPathPolicy, UnsafeRequestPathError


def make_request() -> AnalysisRequest:
    """Create a representative request for path-policy tests."""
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


class RequestPathPolicyTests(unittest.TestCase):
    """Verify hardened request path allowlists for local filesystem paths."""

    def test_policy_allows_paths_within_configured_roots(self) -> None:
        """Configured input and output roots should allow local request paths."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_root = root / "inputs"
            output_root = root / "outputs"
            input_root.mkdir()
            output_root.mkdir()
            coordinate_path = input_root / "airfoil.dat"
            config_template = input_root / "base.cfg"
            coordinate_path.write_text("0.0 0.0\n1.0 0.0\n", encoding="utf-8")
            config_template.write_text("AOA = {{AOA_DEG}}\n", encoding="utf-8")

            request = make_request().model_copy(
                update={
                    "geometry": make_request().geometry.model_copy(
                        update={"coordinates_uri": str(coordinate_path)}
                    ),
                    "lf_solver": SolverSpec(
                        fidelity=Fidelity.LOW,
                        adapter_name="xfoil",
                        settings={"work_root": str(output_root / "lf_runs")},
                    ),
                    "hf_solver": SolverSpec(
                        fidelity=Fidelity.HIGH,
                        adapter_name="su2",
                        settings={
                            "config_template": str(config_template),
                            "work_root": str(output_root / "hf_runs"),
                        },
                    ),
                }
            )
            policy = RequestPathPolicy(
                allow_trusted_local_paths=False,
                allowed_input_roots=[input_root],
                allowed_output_roots=[output_root],
            )

            policy.validate_request(request)

    def test_policy_rejects_paths_outside_allowlist(self) -> None:
        """Hardened mode should reject request paths that escape configured roots."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            allowed_input = root / "allowed_inputs"
            disallowed_input = root / "outside_inputs"
            allowed_input.mkdir()
            disallowed_input.mkdir()
            bad_coordinate_path = disallowed_input / "airfoil.dat"
            bad_coordinate_path.write_text("0.0 0.0\n", encoding="utf-8")
            request = make_request().model_copy(
                update={
                    "geometry": make_request().geometry.model_copy(
                        update={"coordinates_uri": str(bad_coordinate_path)}
                    )
                }
            )
            policy = RequestPathPolicy(
                allow_trusted_local_paths=False,
                allowed_input_roots=[allowed_input],
                allowed_output_roots=[root / "allowed_outputs"],
            )

            with self.assertRaises(UnsafeRequestPathError) as context:
                policy.validate_request(request)

            self.assertIn("geometry.coordinates_uri", str(context.exception))
            self.assertIn("allowed input roots", str(context.exception))
