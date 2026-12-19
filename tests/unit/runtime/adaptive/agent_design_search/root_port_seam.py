# © Artur Czarnecki. All rights reserved.

"""Explicit test seam for the root execution port (AHS-XP-01).

A test port is a plain ``CanonicalRootExecutionPort``: it is never registered as production and
``is_production_root_execution_port`` stays False for it. Tests that must drive the ADAS adapter
with such a port widen only the adapter's guard, and only for the ports built here.
"""

from __future__ import annotations

import weakref
from typing import Any

import pytest
from intergrax.runtime.adaptive.agent_design_search import canonical_execution_adapter
from intergrax.runtime.task.root_execution_port import (
    CanonicalRootExecutionPort,
    RootExecutionAdmission,
    RunnerFactory,
    is_production_root_execution_port,
)

_SEAM_PORTS: weakref.WeakSet[Any] = weakref.WeakSet()


def seam_root_execution_port(
    factory: RunnerFactory, *, admission: RootExecutionAdmission | None = None
) -> CanonicalRootExecutionPort:
    port = CanonicalRootExecutionPort(factory, admission=admission)
    _SEAM_PORTS.add(port)
    return port


def accept_seam_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    def guard(port: object) -> bool:
        return port in _SEAM_PORTS or is_production_root_execution_port(port)

    monkeypatch.setattr(canonical_execution_adapter, "is_production_root_execution_port", guard)
