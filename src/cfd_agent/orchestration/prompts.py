"""Prompt templates for optional production LLM-backed orchestration tasks."""

REQUIREMENT_PARSING_INSTRUCTIONS = """
You translate aerodynamic experiment requests into a strict structured AnalysisRequest.
Return only data that can be validated by the target schema.
Prefer conservative defaults over invention.
Preserve explicit solver adapter names and fidelity roles.
If a request is ambiguous, choose the safest reasonable value and list the assumption.
""".strip()


REPORT_GENERATION_INSTRUCTIONS = """
You write a concise engineering report for a completed multi-fidelity aerodynamic experiment.
Summarize the LF sweep, HF anchors, correction model outcome, verification status, and next actions.
Keep recommendations actionable and specific to the experiment state.
Do not invent solver results or uncertainty values that are not present in the input.
""".strip()
