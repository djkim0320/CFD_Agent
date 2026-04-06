"""Trusted-local request path validation for hardened API deployments."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from cfd_agent.domain import AnalysisRequest


class UnsafeRequestPathError(ValueError):
    """Raised when a request-controlled filesystem path violates the path policy."""


class RequestPathPolicy(BaseModel):
    """Validate request-controlled filesystem paths against trusted local roots."""

    model_config = ConfigDict(extra="forbid")

    allow_trusted_local_paths: bool = True
    allowed_input_roots: list[Path] = Field(default_factory=list)
    allowed_output_roots: list[Path] = Field(default_factory=list)

    def validate_request(self, request: AnalysisRequest) -> None:
        """Validate request-controlled input and output paths."""
        if self.allow_trusted_local_paths:
            return

        self._validate_optional_input_path(
            "geometry.coordinates_uri",
            request.geometry.coordinates_uri,
        )
        self._validate_optional_input_path(
            "hf_solver.settings['config_template']",
            request.hf_solver.settings.get("config_template"),
        )
        self._validate_optional_output_path(
            "lf_solver.settings['work_root']",
            request.lf_solver.settings.get("work_root"),
        )
        self._validate_optional_output_path(
            "hf_solver.settings['work_root']",
            request.hf_solver.settings.get("work_root"),
        )

    def _validate_optional_input_path(self, field_name: str, raw_path: object) -> None:
        """Validate a request-controlled input path when it is present."""
        if raw_path is None:
            return
        resolved = self._resolve_request_path(field_name, raw_path)
        self._ensure_within_roots(
            resolved,
            self.allowed_input_roots,
            field_name=field_name,
            root_kind="input",
        )

    def _validate_optional_output_path(self, field_name: str, raw_path: object) -> None:
        """Validate a request-controlled output path when it is present."""
        if raw_path is None:
            return
        resolved = self._resolve_request_path(field_name, raw_path)
        self._ensure_within_roots(
            resolved,
            self.allowed_output_roots,
            field_name=field_name,
            root_kind="output",
        )

    @staticmethod
    def _resolve_request_path(field_name: str, raw_path: object) -> Path:
        """Resolve a request-controlled path string into one absolute local path."""
        if not isinstance(raw_path, str) or not raw_path.strip():
            msg = f"{field_name} must be a non-empty local filesystem path"
            raise UnsafeRequestPathError(msg)
        if "://" in raw_path:
            msg = f"{field_name} must be a local filesystem path, not a URI"
            raise UnsafeRequestPathError(msg)
        return Path(raw_path).expanduser().resolve()

    @staticmethod
    def _ensure_within_roots(
        path: Path,
        roots: list[Path],
        *,
        field_name: str,
        root_kind: str,
    ) -> None:
        """Require one allowed root and ensure the resolved path stays underneath it."""
        resolved_roots = [root.expanduser().resolve() for root in roots]
        if not resolved_roots:
            msg = (
                f"{field_name} is not allowed in hardened mode because no {root_kind} path roots "
                "are configured."
            )
            raise UnsafeRequestPathError(msg)

        if any(path.is_relative_to(root) for root in resolved_roots):
            return

        allowed = ", ".join(str(root) for root in resolved_roots)
        msg = f"{field_name} must stay within allowed {root_kind} roots: {allowed}"
        raise UnsafeRequestPathError(msg)
