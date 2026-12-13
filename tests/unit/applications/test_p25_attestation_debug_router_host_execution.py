# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P25: attestation_demo mounts the debug router on the host's own execution."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.debug.app import create_debug_app as real_create_debug_app

from attestation_demo.host import factory as factory_module
from attestation_demo.host.factory import create_attestation_demo_application

pytestmark = pytest.mark.unit


def test_debug_router_is_built_on_the_host_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INTERGRAX_DURABLE_QUEUE", "memory")
    seen: dict[str, object] = {}

    def spy(**kwargs):  # type: ignore[no-untyped-def]
        seen.update(kwargs)
        return real_create_debug_app(**kwargs)

    monkeypatch.setattr(factory_module, "create_debug_app", spy)

    create_attestation_demo_application(
        db_path=tmp_path / "a.db",
        checkpoints_db_path=tmp_path / "cp.db",
    )

    assert seen["host_execution"] is not None
    assert seen["hitl_service"] is not None
