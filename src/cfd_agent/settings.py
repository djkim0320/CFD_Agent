"""Application settings and local environment loading helpers."""

from __future__ import annotations

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field


class RuntimeEnvironment(StrEnum):
    """Runtime environments supported by the local settings loader."""

    LOCAL = "local"
    TEST = "test"
    DEVELOPMENT = "development"
    PRODUCTION = "production"


class LLMBackend(StrEnum):
    """Optional LLM backends supported by the application."""

    MOCK = "mock"
    OPENAI = "openai"


class AppSettings(BaseModel):
    """Application configuration with sensible local-development defaults."""

    model_config = ConfigDict(extra="forbid")

    app_name: str = "CFD Agent"
    environment: RuntimeEnvironment = RuntimeEnvironment.LOCAL
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_reload: bool = False
    log_level: str = "INFO"
    storage_root: Path = Path("artifacts")
    database_url: str = "sqlite:///./artifacts/cfd_agent.db"
    default_low_fidelity_adapter: str = "mock-lf"
    default_high_fidelity_adapter: str = "mock-hf"
    allow_trusted_local_paths: bool = True
    allowed_input_roots: list[Path] = Field(default_factory=list)
    allowed_output_roots: list[Path] = Field(default_factory=list)
    hf_execution_backend: str = "local"
    hf_work_root: Path = Path("artifacts/hf_jobs")
    hf_slurm_partition: str | None = None
    llm_backend: LLMBackend = LLMBackend.MOCK
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str | None = None
    openai_api_key: str | None = None
    enable_mlflow: bool = False
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "cfd-agent"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AppSettings":
        """Load settings from environment variables using the `CFD_AGENT_` prefix."""
        source = env if env is not None else os.environ
        mapping = {
            "app_name": "CFD_AGENT_APP_NAME",
            "environment": "CFD_AGENT_ENVIRONMENT",
            "api_host": "CFD_AGENT_API_HOST",
            "api_port": "CFD_AGENT_API_PORT",
            "api_reload": "CFD_AGENT_API_RELOAD",
            "log_level": "CFD_AGENT_LOG_LEVEL",
            "storage_root": "CFD_AGENT_STORAGE_ROOT",
            "database_url": "CFD_AGENT_DATABASE_URL",
            "default_low_fidelity_adapter": "CFD_AGENT_DEFAULT_LOW_FIDELITY_ADAPTER",
            "default_high_fidelity_adapter": "CFD_AGENT_DEFAULT_HIGH_FIDELITY_ADAPTER",
            "allow_trusted_local_paths": "CFD_AGENT_ALLOW_TRUSTED_LOCAL_PATHS",
            "allowed_input_roots": "CFD_AGENT_ALLOWED_INPUT_ROOTS",
            "allowed_output_roots": "CFD_AGENT_ALLOWED_OUTPUT_ROOTS",
            "hf_execution_backend": "CFD_AGENT_HF_EXECUTION_BACKEND",
            "hf_work_root": "CFD_AGENT_HF_WORK_ROOT",
            "hf_slurm_partition": "CFD_AGENT_HF_SLURM_PARTITION",
            "llm_backend": "CFD_AGENT_LLM_BACKEND",
            "llm_timeout_seconds": "CFD_AGENT_LLM_TIMEOUT_SECONDS",
            "openai_model": "CFD_AGENT_OPENAI_MODEL",
            "openai_base_url": "CFD_AGENT_OPENAI_BASE_URL",
            "openai_api_key": "CFD_AGENT_OPENAI_API_KEY",
            "enable_mlflow": "CFD_AGENT_ENABLE_MLFLOW",
            "mlflow_tracking_uri": "CFD_AGENT_MLFLOW_TRACKING_URI",
            "mlflow_experiment_name": "CFD_AGENT_MLFLOW_EXPERIMENT_NAME",
        }
        raw_values = {
            field_name: source[env_name]
            for field_name, env_name in mapping.items()
            if env_name in source
        }
        if "OPENAI_API_KEY" in source and "openai_api_key" not in raw_values:
            raw_values["openai_api_key"] = source["OPENAI_API_KEY"]
        if "allowed_input_roots" in raw_values:
            raw_values["allowed_input_roots"] = cls._split_path_roots(
                str(raw_values["allowed_input_roots"])
            )
        if "allowed_output_roots" in raw_values:
            raw_values["allowed_output_roots"] = cls._split_path_roots(
                str(raw_values["allowed_output_roots"])
            )
        return cls.model_validate(raw_values)

    @staticmethod
    def _split_path_roots(raw_value: str) -> list[Path]:
        """Parse a platform-delimited root list from one environment variable."""
        return [Path(item) for item in raw_value.split(os.pathsep) if item.strip()]

    def build_request_path_policy(self):
        """Build the request path policy used by orchestration and API execution."""
        from cfd_agent.path_policy import RequestPathPolicy

        return RequestPathPolicy(
            allow_trusted_local_paths=self.allow_trusted_local_paths,
            allowed_input_roots=list(self.allowed_input_roots),
            allowed_output_roots=list(self.allowed_output_roots),
        )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings for the current process."""
    return AppSettings.from_env()
