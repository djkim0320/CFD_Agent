"""Typed agent-facing tools for orchestration support tasks."""

from __future__ import annotations

from cfd_agent.orchestration.llm import ExperimentLLMClient
from cfd_agent.orchestration.models import (
    GeneratedExperimentReport,
    ReportGenerationRequest,
    RequirementParsingRequest,
    RequirementParsingResult,
    WorkflowPlanningRequest,
    WorkflowPlanningResult,
)


class RequirementParserTool:
    """Typed tool wrapper for experiment requirement parsing."""

    def __init__(self, client: ExperimentLLMClient) -> None:
        self._client = client

    def run(self, request: RequirementParsingRequest) -> RequirementParsingResult:
        """Return a structured analysis request plus parsing metadata."""
        return self._client.parse_requirements(request)


class WorkflowPlannerTool:
    """Typed tool wrapper for workflow planning."""

    def __init__(self, client: ExperimentLLMClient) -> None:
        self._client = client

    def run(self, request: WorkflowPlanningRequest) -> WorkflowPlanningResult:
        """Return the deterministic workflow plan."""
        return self._client.plan_workflow(request)


class ReportGeneratorTool:
    """Typed tool wrapper for experiment report generation."""

    def __init__(self, client: ExperimentLLMClient) -> None:
        self._client = client

    def run(self, request: ReportGenerationRequest) -> GeneratedExperimentReport:
        """Return the final report artifact."""
        return self._client.generate_report(request)
