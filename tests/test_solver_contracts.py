"""Contract tests for solver adapter normalized output schemas."""

from __future__ import annotations

import unittest

from cfd_agent.domain import (
    AirfoilGeometryParameters,
    AnalysisRequest,
    AnchorPolicy,
    AoASweepRequest,
    Fidelity,
    FlightCondition,
    HFAnchorRequest,
    SampleSource,
    SolverSpec,
    VerificationPolicy,
)
from cfd_agent.solvers import (
    AdapterDisabledError,
    CapturedProcessOutput,
    MockHighFidelitySolver,
    MockLowFidelitySolver,
    SolverAdapterResult,
    SolverCommand,
    Su2HighFidelitySolver,
    XfoilLowFidelitySolver,
)
from cfd_agent.solvers.synthetic import hf_coefficients, lf_coefficients, make_csv_rows


def make_request() -> AnalysisRequest:
    """Create a representative analysis request for solver contract tests."""
    return AnalysisRequest(
        geometry=AirfoilGeometryParameters(
            name="naca2412",
            chord_m=1.0,
            max_thickness_ratio=0.12,
            max_camber_ratio=0.02,
        ),
        operating_point=FlightCondition(aoa_deg=0.0, mach=0.12, reynolds=1_200_000.0),
        aoa_sweep=AoASweepRequest(start_aoa_deg=-4.0, stop_aoa_deg=12.0, step_aoa_deg=4.0),
        lf_solver=SolverSpec(fidelity=Fidelity.LOW, adapter_name="mock-lf"),
        hf_solver=SolverSpec(fidelity=Fidelity.HIGH, adapter_name="mock-hf"),
        anchor_policy=AnchorPolicy(),
        verification_policy=VerificationPolicy(),
    )


def make_anchor_requests() -> list[HFAnchorRequest]:
    """Create representative HF anchor requests."""
    return [
        HFAnchorRequest(
            analysis_id="analysis-test",
            condition=FlightCondition(aoa_deg=aoa_deg, mach=0.12, reynolds=1_200_000.0),
            selection_reason="contract-test",
        )
        for aoa_deg in (-2.0, 4.0, 10.0)
    ]


class SolverContractTests(unittest.TestCase):
    """Verify that all solver adapters normalize results into the same schema."""

    def assert_normalized_result(
        self,
        result: SolverAdapterResult,
        *,
        expected_source: SampleSource,
        expected_point_count: int,
    ) -> None:
        """Assert the shared normalized result schema across adapters."""
        self.assertIsInstance(result, SolverAdapterResult)
        self.assertEqual(result.source, expected_source)
        self.assertEqual(result.polar_curve.source, expected_source)
        self.assertEqual(len(result.polar_curve.points), expected_point_count)
        self.assertEqual(len(result.requested_aoa_deg), expected_point_count)
        self.assertGreaterEqual(len(result.solver_runs), 1)
        for point in result.polar_curve.points:
            self.assertEqual(point.source, expected_source)
            self.assertGreaterEqual(point.coefficients.cd, 0.0)

    def test_mock_low_fidelity_solver_contract(self) -> None:
        """The LF mock should return a normalized sweep result."""
        request = make_request()
        solver = MockLowFidelitySolver()

        result = solver.run_sweep("analysis-test", request)

        self.assert_normalized_result(
            result,
            expected_source=SampleSource.LOW_FIDELITY,
            expected_point_count=len(request.aoa_sweep.values()),
        )
        self.assertLess(result.solver_runs[0].wall_time_seconds or 0.0, 0.2)
        self.assertLess(
            result.polar_curve.points[0].coefficients.cl,
            result.polar_curve.points[-1].coefficients.cl,
        )

    def test_mock_high_fidelity_solver_contract(self) -> None:
        """The HF mock should return normalized anchor results and higher cost metadata."""
        request = make_request()
        anchors = make_anchor_requests()
        solver = MockHighFidelitySolver()

        result = solver.run_anchor_points("analysis-test", request, anchors)

        self.assert_normalized_result(
            result,
            expected_source=SampleSource.HIGH_FIDELITY,
            expected_point_count=len(anchors),
        )
        self.assertEqual(len(result.anchor_results), len(anchors))
        self.assertGreater(result.solver_runs[0].wall_time_seconds or 0.0, 0.1)

    def test_xfoil_parser_returns_normalized_schema(self) -> None:
        """The XFOIL skeleton parser should normalize CSV output without running XFOIL."""
        request = make_request()
        aoa_values = request.aoa_sweep.values()
        coefficients = [
            lf_coefficients(
                request.geometry,
                request.operating_point.model_copy(update={"aoa_deg": aoa_deg}),
            )
            for aoa_deg in aoa_values
        ]
        output = CapturedProcessOutput(
            command=SolverCommand(executable="xfoil", arguments=["--polar-csv"]),
            return_code=0,
            stdout=make_csv_rows(aoa_values, coefficients),
            duration_seconds=0.14,
        )

        result = XfoilLowFidelitySolver().parse_process_output("analysis-test", request, output)

        self.assert_normalized_result(
            result,
            expected_source=SampleSource.LOW_FIDELITY,
            expected_point_count=len(aoa_values),
        )
        self.assertEqual(result.captured_output, output)

    def test_su2_parser_returns_normalized_schema(self) -> None:
        """The SU2 skeleton parser should normalize CSV output without running SU2."""
        request = make_request()
        anchors = make_anchor_requests()
        coefficients = [hf_coefficients(request.geometry, anchor.condition) for anchor in anchors]
        output = CapturedProcessOutput(
            command=SolverCommand(executable="SU2_CFD", arguments=["--anchor-csv"]),
            return_code=0,
            stdout=make_csv_rows([anchor.condition.aoa_deg for anchor in anchors], coefficients),
            duration_seconds=0.8,
        )

        result = Su2HighFidelitySolver().parse_process_output(
            "analysis-test",
            request,
            anchors,
            output,
        )

        self.assert_normalized_result(
            result,
            expected_source=SampleSource.HIGH_FIDELITY,
            expected_point_count=len(anchors),
        )
        self.assertEqual(len(result.anchor_results), len(anchors))

    def test_subprocess_wrappers_are_disabled_by_default(self) -> None:
        """Real subprocess wrappers should refuse execution unless enabled explicitly."""
        request = make_request()
        with self.assertRaises(AdapterDisabledError):
            XfoilLowFidelitySolver().run_sweep("analysis-test", request)
        with self.assertRaises(AdapterDisabledError):
            Su2HighFidelitySolver().run_anchor_points(
                "analysis-test",
                request,
                make_anchor_requests(),
            )
