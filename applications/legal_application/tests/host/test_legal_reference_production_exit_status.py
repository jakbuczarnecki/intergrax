# © Artur Czarnecki. All rights reserved.

"""Legal reference production: real activation without a trust stub, and a failed hosted run exits non-zero."""

from __future__ import annotations

from pathlib import Path

import pytest

from legal_application.host import main as legal_main

pytestmark = [pytest.mark.unit]


def _configure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LEGAL_CONTINUATION_STATE_FILE", str(tmp_path / "legal-continuation.state"))
    monkeypatch.setenv("LEGAL_REFERENCE_PRODUCTION", "true")


def test_failed_hosted_startup_exits_non_zero_after_real_activation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure(monkeypatch, tmp_path)
    activations: list[object] = []
    original_activate = legal_main.wire_governed_reference_production_launcher

    def _track(*args: object, **kwargs: object) -> object:
        launcher, governance = original_activate(*args, **kwargs)  # type: ignore[arg-type]
        original_deploy = launcher.deploy_and_activate

        def _deploy(*a: object, **k: object) -> object:
            result = original_deploy(*a, **k)
            activations.append(result)
            return result

        launcher.deploy_and_activate = _deploy  # type: ignore[method-assign]
        return launcher, governance

    def _failing_app(**_kwargs: object) -> object:
        raise RuntimeError("legal app factory refused")

    monkeypatch.setattr(legal_main, "wire_governed_reference_production_launcher", _track)
    monkeypatch.setattr(legal_main, "create_legal_process_app", _failing_app)

    with pytest.raises(SystemExit) as exited:
        legal_main.run()

    # The real host composed its trust admission: activation was reached and not refused.
    assert len(activations) == 1
    assert exited.value.code not in (0, None)
