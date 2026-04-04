"""Tests for real-solver wrappers, routing, and conditional external integration."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    SolverSpec,
    VerificationPolicy,
)
from cfd_agent.settings import AppSettings
from cfd_agent.solvers import (
    RoutedHighFidelitySolver,
    RoutedLowFidelitySolver,
    XfoilLowFidelitySolver,
    build_high_fidelity_solver,
    build_low_fidelity_solver,
    collect_solver_adapter_statuses,
    parse_su2_history_record,
    parse_xfoil_polar_records,
)


def make_request() -> AnalysisRequest:
    """Create a representative request for solver-path tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_deg=-4.0, stop_deg=8.0, step_deg=2.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(),
        verification_policy=VerificationPolicy(),
    )


class RealSolverPathTests(unittest.TestCase):
    """Verify real-wrapper parsing and request-aware solver routing."""

    def test_parse_xfoil_polar_records_from_standard_table(self) -> None:
        """XFOIL polar tables should parse into normalized records."""
        text = """
            XFOIL Version 6.99

             alpha      CL        CD       CDp       CM    Top_Xtr  Bot_Xtr
            ---------------------------------------------------------------
             -2.000   -0.1612   0.00811   0.00400  -0.0410   0.9500   0.6100
              0.000    0.0415   0.00795   0.00390  -0.0418   0.9300   0.5800
              4.000    0.4520   0.01042   0.00510  -0.0462   0.7200   0.3000
        """

        records = parse_xfoil_polar_records(text)

        self.assertEqual(len(records), 3)
        self.assertAlmostEqual(records[1].aoa_deg, 0.0)
        self.assertAlmostEqual(records[2].cl, 0.4520)
        self.assertAlmostEqual(records[0].cm, -0.0410)

    def test_parse_su2_history_record_from_csv(self) -> None:
        """SU2 history CSV rows should parse using common coefficient headers."""
        text = """ITER,CL,CD,CMz\n1,0.15,0.010,-0.020\n2,0.18,0.011,-0.021\n"""

        record = parse_su2_history_record(text, aoa_deg=3.5)

        self.assertAlmostEqual(record.aoa_deg, 3.5)
        self.assertAlmostEqual(record.cl, 0.18)
        self.assertAlmostEqual(record.cd, 0.011)
        self.assertAlmostEqual(record.cm, -0.021)

    def test_collect_solver_statuses_reports_mock_and_external_adapters(self) -> None:
        """Local validation should report both mock and optional real adapters."""
        statuses = collect_solver_adapter_statuses(AppSettings())
        by_name = {status.adapter_name: status for status in statuses}

        self.assertIn("mock-lf", by_name)
        self.assertIn("xfoil", by_name)
        self.assertIn("mock-hf", by_name)
        self.assertIn("su2", by_name)
        self.assertEqual(by_name["mock-lf"].mode, "mock")
        self.assertEqual(by_name["xfoil"].mode, "external")

    def test_routed_solvers_delegate_to_requested_mock_adapters(self) -> None:
        """Request-aware routing should preserve the current mock-only default path."""
        request = make_request()
        settings = AppSettings()
        anchor_requests = [
            HFAnchorRequest(
                analysis_id="analysis-test",
                condition=request.operating_point.model_copy(update={"aoa_deg": 2.0}),
                selection_reason="test",
            )
        ]

        lf_result = RoutedLowFidelitySolver(settings).run_sweep("analysis-test", request)
        hf_result = RoutedHighFidelitySolver(settings).run_anchor_points(
            "analysis-test",
            request,
            anchor_requests,
        )

        self.assertEqual(lf_result.solver_name, "mock-lf")
        self.assertEqual(hf_result.solver_name, "mock-hf")

    @unittest.skipUnless(
        XfoilLowFidelitySolver().is_enabled() and XfoilLowFidelitySolver().executable_exists(),
        "XFOIL is not enabled or not installed.",
    )
    def test_xfoil_subprocess_smoke_when_available(self) -> None:
        """Run a tiny XFOIL sweep only when the local executable is available."""
        request = make_request().model_copy(
            update={
                "lf_solver": SolverSpec(
                    fidelity=Fidelity.LOW,
                    adapter_name="xfoil",
                    timeout_seconds=30.0,
                )
            }
        )

        result = build_low_fidelity_solver(AppSettings(), "xfoil").run_sweep("analysis-test", request)

        self.assertGreaterEqual(len(result.polar_curve.points), 3)

    @unittest.skipUnless(
        build_high_fidelity_solver(AppSettings(), "su2").is_enabled()
        and build_high_fidelity_solver(AppSettings(), "su2").executable_exists()
        and os.getenv("CFD_AGENT_SU2_CONFIG_TEMPLATE"),
        "SU2 is not enabled or its config template is unavailable.",
    )
    def test_su2_subprocess_smoke_when_available(self) -> None:
        """Run one small SU2 anchor only when the local executable and template are available."""
        template_path = Path(str(os.environ["CFD_AGENT_SU2_CONFIG_TEMPLATE"]))
        if not template_path.exists():
            self.skipTest("SU2 config template path does not exist.")

        request = make_request().model_copy(
            update={
                "hf_solver": SolverSpec(
                    fidelity=Fidelity.HIGH,
                    adapter_name="su2",
                    timeout_seconds=120.0,
                    settings={"config_template": str(template_path)},
                )
            }
        )
        anchor_request = [
            HFAnchorRequest(
                analysis_id="analysis-test",
                condition=request.operating_point.model_copy(update={"aoa_deg": 2.0}),
                selection_reason="su2-smoke",
            )
        ]

        result = build_high_fidelity_solver(AppSettings(), "su2").run_anchor_points(
            "analysis-test",
            request,
            anchor_request,
        )
        self.assertEqual(result.solver_name, "su2")
