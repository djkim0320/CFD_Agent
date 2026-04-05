"""Shared JSON-like config aliases for nested solver and backend settings.

Public experiment schemas remain in ``cfd_agent.domain.models``. This module only
holds reusable config typing so ``models.py`` can stay focused on the public
schema surface while still supporting future nested solver configuration.
"""

from pydantic import JsonValue


SolverSettingValue = JsonValue
SolverSettings = dict[str, JsonValue]

__all__ = ["SolverSettingValue", "SolverSettings"]
