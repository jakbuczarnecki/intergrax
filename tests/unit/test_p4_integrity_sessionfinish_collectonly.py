# © Artur Czarnecki. All rights reserved.

"""The P4 integrity pass-evidence check is skipped for ``--collect-only`` and kept for real runs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.unit import conftest as unit_conftest

pytestmark = pytest.mark.unit


def _session(*, collectonly: bool) -> SimpleNamespace:
    item = SimpleNamespace(nodeid=f"{unit_conftest._P4_INTEGRITY_MATRIX_MODULE}::test_any")
    config = SimpleNamespace(
        option=SimpleNamespace(collectonly=collectonly),
        pluginmanager=SimpleNamespace(get_plugin=lambda _name: None),
    )
    return SimpleNamespace(items=[item], config=config, exitstatus=0)


def test_collect_only_does_not_require_pass_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unit_conftest, "P4_INTEGRITY_PASSED_TEST_IDS", set())
    session = _session(collectonly=True)
    unit_conftest.pytest_sessionfinish(session, 0)  # type: ignore[arg-type]
    assert session.exitstatus == 0


def test_real_run_with_missing_evidence_still_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unit_conftest, "P4_INTEGRITY_PASSED_TEST_IDS", set())
    session = _session(collectonly=False)
    unit_conftest.pytest_sessionfinish(session, 0)  # type: ignore[arg-type]
    assert session.exitstatus == 1
