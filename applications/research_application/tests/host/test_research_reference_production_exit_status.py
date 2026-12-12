# © Artur Czarnecki. All rights reserved.

"""Research reference production: a failed hosted run exits non-zero.

Composition and activation are replaced by inert doubles (their trust admission is a separate concern);
the real hosted supervisor runs with an app factory that refuses, and its result must set the exit status.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from research_application.host import main as host_main

pytestmark = [pytest.mark.unit]


def test_failed_hosted_startup_exits_non_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RESEARCH_CONTINUATION_STATE_FILE", str(tmp_path / "continuation.state"))
    composition = SimpleNamespace(
        memory_admission_evidence=None,
        agent_platform_runtime=SimpleNamespace(stores=None),
    )
    projection_input = SimpleNamespace(
        manifest=SimpleNamespace(environment=None),
        runtime_revision=SimpleNamespace(runtime_revision_id="rev"),
    )
    launcher = SimpleNamespace(deploy_and_activate=lambda *_a, **_k: None)

    def _failing_app(**_kwargs: object) -> object:
        raise RuntimeError("research app factory refused")

    monkeypatch.setattr(host_main, "_qualify_reference_memory_providers", lambda: None)
    monkeypatch.setattr(host_main, "create_reference_production_process_composition", lambda **_k: composition)
    monkeypatch.setattr(
        host_main,
        "build_research_reference_lifecycle_input",
        lambda *_a, **_k: (projection_input, SimpleNamespace(artifact_locator=None)),
    )
    monkeypatch.setattr(
        host_main,
        "wire_governed_reference_production_launcher",
        lambda *_a, **_k: (launcher, SimpleNamespace(principal=None)),
    )
    monkeypatch.setattr(host_main, "prepare_reference_runtime_materialization", lambda *_a, **_k: None)
    monkeypatch.setattr(host_main, "create_research_process_app", _failing_app)

    with pytest.raises(SystemExit) as exited:
        host_main.run_reference_production()

    assert exited.value.code not in (0, None)
