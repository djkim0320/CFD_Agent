"""LLM client abstraction, mock implementation, and optional OpenAI adapter."""

from __future__ import annotations

import json
from typing import Protocol

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from cfd_agent.domain import (
    AnalysisRequest,
    ExperimentReportArtifact,
    ExperimentStatus,
    VerificationStatus,
)
from cfd_agent.orchestration.models import (
    ReportGenerationRequest,
    RequirementParseSource,
    RequirementParsingRequest,
    RequirementParsingResult,
    WorkflowPlanningRequest,
    WorkflowPlanningResult,
)
from cfd_agent.orchestration.prompts import (
    REPORT_GENERATION_INSTRUCTIONS,
    REQUIREMENT_PARSING_INSTRUCTIONS,
)
from cfd_agent.settings import AppSettings, LLMBackend


DEFAULT_WORKFLOW_NODES = [
    "parse_spec",
    "initial_sampling",
    "lf_sweep",
    "initial_hf_seeds",
    "trend_assessment",
    "build_vf_backbone",
    "build_additive_bridge_if_possible",
    "optional_gradient_path",
    "compute_dfi_surface",
    "choose_hybrid_infill_batch",
    "decide_lf_or_hf_per_candidate",
    "update_surrogate_dfi_and_ccf",
    "verify",
    "finalize_report",
]


class ExperimentLLMClient(Protocol):
    """Narrow abstraction for agent-facing orchestration helpers."""

    def parse_requirements(self, request: RequirementParsingRequest) -> RequirementParsingResult:
        """Return a structured analysis request plus parsing metadata."""

    def plan_workflow(self, request: WorkflowPlanningRequest) -> WorkflowPlanningResult:
        """Return a concise deterministic workflow plan."""

    def generate_report(self, request: ReportGenerationRequest) -> ExperimentReportArtifact:
        """Return a report artifact for the completed workflow."""


class _OpenAIRequirementParseOutput(BaseModel):
    """Structured output returned by the production requirement parser."""

    model_config = ConfigDict(extra="forbid")

    analysis_request: AnalysisRequest
    summary: str
    assumptions: list[str] = Field(default_factory=list)


class MockExperimentLLMClient:
    """Deterministic local client used for tests and offline development."""

    def parse_requirements(self, request: RequirementParsingRequest) -> RequirementParsingResult:
        """Return the structured request from either direct input or JSON text."""
        if request.structured_request is not None:
            analysis_request = request.structured_request
            source = RequirementParseSource.STRUCTURED
        else:
            analysis_request = self._parse_request_text(request.request_text)
            source = RequirementParseSource.JSON_PROMPT

        return RequirementParsingResult(
            analysis_request=analysis_request,
            source=source,
            summary=self._summarize_request(analysis_request),
            assumptions=[
                "Requirement parsing is deterministic in local mode.",
                "Raw text parsing expects a JSON object compatible with AnalysisRequest.",
            ],
        )

    def plan_workflow(self, request: WorkflowPlanningRequest) -> WorkflowPlanningResult:
        """Return the canonical deterministic workflow plan."""
        analysis_request = request.analysis_request
        max_iterations = analysis_request.verification_policy.max_iterations
        return WorkflowPlanningResult(
            planned_nodes=list(DEFAULT_WORKFLOW_NODES),
            supports_adaptive_refinement=True,
            summary=(
                "Run LF sampling, execute initial HF seeds, assess trend adequacy, build the blended variable-fidelity stack, "
                f"compute DFI-guided adaptive infill, and verify for up to {max_iterations} rounds."
            ),
        )

    def generate_report(self, request: ReportGenerationRequest) -> ExperimentReportArtifact:
        """Build a concise deterministic markdown report."""
        experiment_state = request.experiment_state
        verification_report = experiment_state.verification_report
        verification_status = (
            verification_report.status.value
            if verification_report is not None
            else VerificationStatus.PENDING.value
        )
        final_status = experiment_state.status.value
        hf_anchor_count = len(experiment_state.high_fidelity_anchor_results)
        recommendations = self._recommendations(request)
        markdown = "\n".join(
            [
                f"# Experiment {experiment_state.analysis_id}",
                "",
                f"- Final status: `{final_status}`",
                f"- Verification: `{verification_status}`",
                f"- HF anchors evaluated: `{hf_anchor_count}`",
                f"- Current iteration: `{experiment_state.current_iteration}`",
                "",
                request.requirement_summary or "Requirement summary unavailable.",
                request.workflow_summary or "Workflow plan summary unavailable.",
                "",
                "## Recommendations",
                *[f"- {item}" for item in recommendations],
            ]
        )
        return ExperimentReportArtifact(
            analysis_id=experiment_state.analysis_id,
            title=f"Experiment {experiment_state.analysis_id}",
            summary=(
                f"{experiment_state.request.geometry.name} completed with "
                f"status {final_status} and verification {verification_status}."
            ),
            markdown=markdown,
            recommendations=recommendations,
        )

    @staticmethod
    def _parse_request_text(request_text: str | None) -> AnalysisRequest:
        """Parse a JSON payload into an AnalysisRequest."""
        if request_text is None:
            msg = "request_text is required when structured_request is not provided"
            raise ValueError(msg)
        payload = json.loads(request_text)
        geometry = payload.get("geometry")
        if isinstance(geometry, dict):
            geometry.pop("reference_area_m2", None)
        return AnalysisRequest.model_validate(payload)

    @staticmethod
    def _summarize_request(request: AnalysisRequest) -> str:
        """Return a deterministic one-line request summary."""
        sweep = request.aoa_sweep
        operating_point = request.operating_point
        return (
            f"Analyze {request.geometry.name} from {sweep.start_aoa_deg:g} to "
            f"{sweep.stop_aoa_deg:g} deg at Mach {operating_point.mach:g} and "
            f"Re={operating_point.reynolds:g}."
        )

    @staticmethod
    def _recommendations(request: ReportGenerationRequest) -> list[str]:
        """Return deterministic recommendations based on the final state."""
        experiment_state = request.experiment_state
        verification_report = experiment_state.verification_report
        if experiment_state.status == ExperimentStatus.FAILED:
            return ["Inspect solver failures and verification thresholds before rerunning."]
        if verification_report is None:
            return ["Verification data was unavailable; inspect the orchestration trace."]
        if verification_report.status == VerificationStatus.PASS:
            return ["The experiment satisfied the current stopping policy."]
        if verification_report.status == VerificationStatus.NEEDS_MORE_HF:
            return [
                "Run the proposed adaptive HF anchors to reduce uncertainty in the flagged regions."
            ]
        return ["Verification failed; review physical sanity and uncertainty thresholds."]


class OpenAIExperimentLLMClient(MockExperimentLLMClient):
    """Optional production adapter backed by the OpenAI Responses API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
        )
        self._model = model

    def parse_requirements(self, request: RequirementParsingRequest) -> RequirementParsingResult:
        """Use OpenAI for raw requirement parsing while preserving structured passthrough."""
        if request.structured_request is not None:
            return super().parse_requirements(request)
        if request.request_text is None:
            msg = "request_text is required when structured_request is not provided"
            raise ValueError(msg)

        response = self._client.responses.parse(
            model=self._model,
            instructions=REQUIREMENT_PARSING_INSTRUCTIONS,
            input=request.request_text,
            text_format=_OpenAIRequirementParseOutput,
        )
        parsed = response.output_parsed
        if parsed is None:
            msg = "OpenAI requirement parsing did not return structured output"
            raise RuntimeError(msg)

        return RequirementParsingResult(
            analysis_request=parsed.analysis_request,
            source=RequirementParseSource.JSON_PROMPT,
            summary=parsed.summary,
            assumptions=parsed.assumptions,
        )

    def generate_report(self, request: ReportGenerationRequest) -> ExperimentReportArtifact:
        """Use OpenAI to generate a concise final experiment report."""
        experiment_state = request.experiment_state
        response = self._client.responses.parse(
            model=self._model,
            instructions=REPORT_GENERATION_INSTRUCTIONS,
            input=json.dumps(
                {
                    "analysis_id": experiment_state.analysis_id,
                    "requirement_summary": request.requirement_summary,
                    "workflow_summary": request.workflow_summary,
                    "experiment_state": experiment_state.model_dump(mode="json"),
                    "correction_model_metadata": request.correction_model_metadata,
                    "adaptive_refinement": (
                        request.adaptive_refinement.model_dump(mode="json")
                        if request.adaptive_refinement is not None
                        else None
                    ),
                }
            ),
            text_format=ExperimentReportArtifact,
        )
        parsed = response.output_parsed
        if parsed is None:
            msg = "OpenAI report generation did not return structured output"
            raise RuntimeError(msg)
        return parsed.model_copy(update={"analysis_id": experiment_state.analysis_id})


def build_llm_client(settings: AppSettings) -> ExperimentLLMClient:
    """Build the configured LLM client, defaulting to deterministic mock mode."""
    if settings.llm_backend == LLMBackend.MOCK:
        return MockExperimentLLMClient()
    if settings.llm_backend == LLMBackend.OPENAI:
        api_key = settings.openai_api_key
        if api_key is None:
            msg = "OPENAI_API_KEY or CFD_AGENT_OPENAI_API_KEY must be set when llm_backend=openai"
            raise ValueError(msg)
        return OpenAIExperimentLLMClient(
            api_key=api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    msg = f"Unsupported llm_backend: {settings.llm_backend}"
    raise ValueError(msg)


LLMClient = ExperimentLLMClient
MockLLMClient = MockExperimentLLMClient
