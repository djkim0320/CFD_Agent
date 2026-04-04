"""Command-line entry point for the scaffold."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from cfd_agent.domain import AnalysisRequest
from cfd_agent.orchestration import build_default_orchestrator
from cfd_agent.solvers import build_high_fidelity_solver, collect_solver_adapter_statuses
from cfd_agent.settings import get_settings
from cfd_agent.verification import HoldoutBenchmarkService


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for the scaffold."""
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="cfd-agent", description="CFD agent scaffold CLI.")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("layout", help="Print the current scaffold module layout.")

    serve_parser = subparsers.add_parser("serve", help="Run the scaffold FastAPI app.")
    serve_parser.add_argument("--host", default=settings.api_host)
    serve_parser.add_argument("--port", type=int, default=settings.api_port)
    serve_parser.add_argument("--reload", action="store_true", default=settings.api_reload)

    run_parser = subparsers.add_parser("run", help="Run one experiment from a JSON request file.")
    run_parser.add_argument("--request-file", required=True)
    run_parser.add_argument(
        "--output",
        choices=["summary", "json", "report"],
        default="summary",
    )

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run an experiment and benchmark LF vs corrected vs HF on holdout points.",
    )
    benchmark_parser.add_argument("--request-file", required=True)
    benchmark_parser.add_argument("--holdout-aoa")
    benchmark_parser.add_argument("--holdout-count", type=int, default=3)
    benchmark_parser.add_argument(
        "--output",
        choices=["summary", "json", "report"],
        default="report",
    )

    validate_parser = subparsers.add_parser(
        "validate-request",
        help="Validate one request file and summarize selected solver paths.",
    )
    validate_parser.add_argument("--request-file", required=True)

    subparsers.add_parser(
        "check-solvers",
        help="Show local mock and real solver availability.",
    )

    return parser


def _load_request(request_file: str) -> AnalysisRequest:
    """Load and validate one JSON request file."""
    request_path = Path(request_file)
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    return AnalysisRequest.model_validate(payload)


def _parse_holdout_aoa(raw_holdout_aoa: str | None) -> list[float]:
    """Parse a comma-separated holdout AoA string."""
    if raw_holdout_aoa is None or not raw_holdout_aoa.strip():
        return []
    return [float(value.strip()) for value in raw_holdout_aoa.split(",") if value.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI command and return a process status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "layout":
        print(
            "\n".join(
                [
                    "cfd_agent scaffold layout:",
                    "- domain",
                    "- schemas",
                    "- solvers",
                    "- low_fidelity",
                    "- high_fidelity",
                    "- fusion",
                    "- verification",
                    "- orchestration",
                    "- storage",
                    "- api",
                    "- cli",
                ]
            )
        )
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "cfd_agent.api.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    if args.command == "run":
        request = _load_request(args.request_file)
        orchestrator = build_default_orchestrator()
        state = orchestrator.execute_experiment(request)

        if args.output == "json":
            print(json.dumps(state.model_dump(mode="json"), indent=2))
            return 0

        if args.output == "report":
            report = state.report
            if report is None:
                print("No report available.")
            else:
                print(report.markdown)
            return 0

        verification_status = (
            state.verification_report.status.value
            if state.verification_report is not None
            else "pending"
        )
        print(
            "\n".join(
                [
                    f"analysis_id: {state.analysis_id}",
                    f"status: {state.status.value}",
                    f"verification: {verification_status}",
                    f"hf_anchors: {len(state.high_fidelity_anchor_results)}",
                ]
            )
        )
        return 0

    if args.command == "benchmark":
        request = _load_request(args.request_file)
        settings = get_settings()
        orchestrator = build_default_orchestrator(settings=settings)
        state = orchestrator.execute_experiment(request)
        holdout_aoa_deg = _parse_holdout_aoa(args.holdout_aoa)
        benchmark_service = HoldoutBenchmarkService(
            build_high_fidelity_solver(settings, request.hf_solver.adapter_name)
        )
        if not holdout_aoa_deg:
            holdout_aoa_deg = benchmark_service.select_default_holdouts(
                state,
                count=max(args.holdout_count, 1),
            )
        benchmark = benchmark_service.evaluate(state, holdout_aoa_deg=holdout_aoa_deg)

        if args.output == "json":
            print(json.dumps(benchmark.model_dump(mode="json"), indent=2))
            return 0
        if args.output == "summary":
            print(
                "\n".join(
                    [
                        f"analysis_id: {benchmark.analysis_id}",
                        f"holdouts: {', '.join(f'{value:g}' for value in benchmark.holdout_aoa_deg)}",
                        f"corrected_beats_lf: {str(benchmark.corrected_beats_lf).lower()}",
                        f"rmse_cl: {benchmark.baseline_rmse.cl:.5f} -> {benchmark.corrected_rmse.cl:.5f}",
                        f"rmse_cd: {benchmark.baseline_rmse.cd:.5f} -> {benchmark.corrected_rmse.cd:.5f}",
                        f"rmse_cm: {benchmark.baseline_rmse.cm:.5f} -> {benchmark.corrected_rmse.cm:.5f}",
                    ]
                )
            )
            return 0

        print(benchmark.markdown)
        return 0

    if args.command == "validate-request":
        request = _load_request(args.request_file)
        settings = get_settings()
        statuses = {status.adapter_name: status for status in collect_solver_adapter_statuses(settings)}
        selected_lf = statuses.get(request.lf_solver.adapter_name.lower())
        selected_hf = statuses.get(request.hf_solver.adapter_name.lower())
        lines = [
            f"geometry: {request.geometry.name}",
            f"aoa_points: {len(request.aoa_sweep.values())}",
            f"lf_solver: {request.lf_solver.adapter_name}",
            f"hf_solver: {request.hf_solver.adapter_name}",
        ]
        if selected_lf is not None:
            lines.append(
                "lf_status: "
                f"mode={selected_lf.mode} enabled={str(selected_lf.enabled).lower()} "
                f"found={str(selected_lf.executable_found).lower()}"
            )
        if selected_hf is not None:
            lines.append(
                "hf_status: "
                f"mode={selected_hf.mode} enabled={str(selected_hf.enabled).lower()} "
                f"found={str(selected_hf.executable_found).lower()}"
            )
        print("\n".join(lines))
        return 0

    if args.command == "check-solvers":
        settings = get_settings()
        for status in collect_solver_adapter_statuses(settings):
            detail = (
                f"{status.adapter_name} [{status.fidelity.value}] "
                f"mode={status.mode} enabled={str(status.enabled).lower()} "
                f"found={str(status.executable_found).lower()}"
            )
            print(detail)
            for note in status.notes:
                print(f"  note: {note}")
        return 0

    parser.print_help()
    return 0
