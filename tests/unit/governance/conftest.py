"""Governance tests never reach GitHub: the goal engine's wait probes see no answer (offline), so every PR, SHA
and CI wait stays live unless a test answers it itself."""

from __future__ import annotations

import sys

import pytest
from scripts.hooks import igx_reconcile


@pytest.fixture(autouse=True)
def _offline_wait_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in (igx_reconcile, sys.modules.get("igx_reconcile")):
        if mod is not None:
            monkeypatch.setattr(mod, "_gh_json", lambda args, cwd: None)
