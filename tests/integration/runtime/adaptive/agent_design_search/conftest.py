# © Artur Czarnecki. All rights reserved.

"""ADAS search tests are LAB compositions: the env-composed owner is explicitly non-production (in-memory)."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.agent_design_search import search_controller
from intergrax.runtime.execution.budget.owner_accounting_factory import build_owner_accounting_from_environment


@pytest.fixture(autouse=True)
def _lab_owner_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        search_controller,
        "build_owner_accounting_from_environment",
        lambda **kwargs: build_owner_accounting_from_environment(**{**kwargs, "production_mode": False}),
    )
