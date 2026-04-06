"""Tests for application settings loading."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

from cfd_agent.settings import AppSettings, LLMBackend, RuntimeEnvironment, get_settings


class SettingsTests(unittest.TestCase):
    """Verify settings defaults and environment overrides."""

    def tearDown(self) -> None:
        """Clear cached settings after each test."""
        get_settings.cache_clear()

    def test_default_settings_are_local_friendly(self) -> None:
        """Defaults should be suitable for local development."""
        settings = AppSettings.from_env({})
        self.assertEqual(settings.environment, RuntimeEnvironment.LOCAL)
        self.assertEqual(settings.api_host, "127.0.0.1")
        self.assertEqual(settings.api_port, 8000)
        self.assertEqual(settings.storage_root, Path("artifacts"))
        self.assertEqual(settings.hf_execution_backend, "local")
        self.assertEqual(settings.llm_backend, LLMBackend.MOCK)

    def test_environment_overrides_are_parsed(self) -> None:
        """String environment values should coerce into typed settings fields."""
        settings = AppSettings.from_env(
            {
                "CFD_AGENT_ENVIRONMENT": "test",
                "CFD_AGENT_API_PORT": "9001",
                "CFD_AGENT_API_RELOAD": "true",
                "CFD_AGENT_STORAGE_ROOT": "tmp/artifacts",
                "CFD_AGENT_DEFAULT_HIGH_FIDELITY_ADAPTER": "mock-hf-ci",
                "CFD_AGENT_ALLOW_TRUSTED_LOCAL_PATHS": "false",
                "CFD_AGENT_ALLOWED_INPUT_ROOTS": os.pathsep.join(["tmp/inputs", "tmp/common"]),
                "CFD_AGENT_ALLOWED_OUTPUT_ROOTS": "tmp/outputs",
                "CFD_AGENT_HF_EXECUTION_BACKEND": "slurm",
                "CFD_AGENT_ENABLE_MLFLOW": "true",
                "CFD_AGENT_MLFLOW_EXPERIMENT_NAME": "cfd-agent-test",
            }
        )
        self.assertEqual(settings.environment, RuntimeEnvironment.TEST)
        self.assertEqual(settings.api_port, 9001)
        self.assertTrue(settings.api_reload)
        self.assertEqual(settings.storage_root, Path("tmp/artifacts"))
        self.assertEqual(settings.default_high_fidelity_adapter, "mock-hf-ci")
        self.assertFalse(settings.allow_trusted_local_paths)
        self.assertEqual(settings.allowed_input_roots, [Path("tmp/inputs"), Path("tmp/common")])
        self.assertEqual(settings.allowed_output_roots, [Path("tmp/outputs")])
        self.assertEqual(settings.hf_execution_backend, "slurm")
        self.assertTrue(settings.enable_mlflow)
        self.assertEqual(settings.mlflow_experiment_name, "cfd-agent-test")

    def test_cached_settings_can_be_refreshed(self) -> None:
        """The cached accessor should repopulate after cache clear."""
        first = get_settings()
        get_settings.cache_clear()
        second = get_settings()
        self.assertEqual(first.model_dump(mode="json"), second.model_dump(mode="json"))
