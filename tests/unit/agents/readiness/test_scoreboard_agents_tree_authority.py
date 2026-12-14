# © Artur Czarnecki. All rights reserved.

"""EDER-F-0116: the scoreboard imports only packages located under the repository agents/ tree."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import pytest
from intergrax.agents.readiness import scoreboard

pytestmark = [pytest.mark.unit]

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_tier3_name_in_inventory_is_refused_before_import(monkeypatch: pytest.MonkeyPatch) -> None:
    # "applications" is a Tier-3 tree that exists in the repository but not under agents/.
    tier3 = next(p.name for p in (REPO_ROOT / "applications").iterdir() if p.is_dir() and p.name.isidentifier())
    assert not (REPO_ROOT / "agents" / tier3).exists()
    inventory = {"agents": [{"agent_module": f"agents.{tier3}.manifest"}]}
    calls: list[str] = []

    def _recording(name: str, package: str | None = None) -> ModuleType:
        calls.append(name)
        raise AssertionError(f"import attempted: {name}")

    monkeypatch.setattr(importlib, "import_module", _recording)
    with pytest.raises(RuntimeError, match="agents/ tree"):
        scoreboard._load_agent_instance(
            f"agents.{tier3}.manifest",
            REPO_ROOT / "agents" / "echo" / "echo_agent.py",
            inventory=inventory,
        )
    assert calls == []


def test_real_agents_package_is_accepted() -> None:
    inventory = {"agents": [{"agent_module": "agents.echo.echo_agent"}]}
    assert scoreboard._require_inventoried_module("agents.echo.echo_agent", inventory) == "echo.echo_agent"
