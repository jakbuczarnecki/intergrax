"""Governance tests never reach GitHub: the goal engine's wait probes see no answer (offline), so every PR, SHA
and CI wait stays live unless a test answers it itself (``hook_modules`` lists both names the engine is loaded by)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

import pytest
from scripts.hooks import igx_reconcile

HOOKS = Path(igx_reconcile.__file__).resolve().parent


def hook_modules() -> list[ModuleType]:
    """``scripts.hooks.igx_reconcile`` and ``igx_reconcile``: the hooks import the engine by its bare name."""
    if str(HOOKS) not in sys.path:
        sys.path.insert(0, str(HOOKS))
    return [igx_reconcile, importlib.import_module("igx_reconcile")]


@pytest.fixture(autouse=True)
def _offline_wait_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in hook_modules():
        monkeypatch.setattr(mod, "_gh_json", lambda args, cwd: None)
