# © Artur Czarnecki. All rights reserved.

"""Research reference production: real activation without a trust stub, and a failed hosted run exits non-zero."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_application.host import main as research_main

pytestmark = [pytest.mark.unit]


def test_failed_hosted_startup_exits_non_zero_after_real_activation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RESEARCH_CONTINUATION_STATE_FILE", str(tmp_path / "research-continuation.state"))
    monkeypatch.setenv("RESEARCH_REFERENCE_PRODUCTION", "true")
    activations: list[object] = []
    original_wire = research_main.wire_governed_reference_production_launcher

    def _track(*args: object, **kwargs: object) -> object:
        launcher, governance = original_wire(*args, **kwargs)  # type: ignore[arg-type]
        original_deploy = launcher.deploy_and_activate

        def _deploy(*a: object, **k: object) -> object:
            result = original_deploy(*a, **k)
            activations.append(result)
            return result

        launcher.deploy_and_activate = _deploy  # type: ignore[method-assign]
        return launcher, governance

    def _failing_app(**_kwargs: object) -> object:
        raise RuntimeError("research app factory refused")

    monkeypatch.setattr(research_main, "wire_governed_reference_production_launcher", _track)
    monkeypatch.setattr(research_main, "create_research_process_app", _failing_app)

    with pytest.raises(SystemExit) as exited:
        research_main.run()

    assert len(activations) == 1
    assert exited.value.code not in (0, None)
