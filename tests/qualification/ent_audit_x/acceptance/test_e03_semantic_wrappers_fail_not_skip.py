# © Artur Czarnecki. All rights reserved.

"""PT-E03 (EQOA-A6-006): in certifying mode a skipped acceptance wrapper is a failure."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.qualification.ent_audit_x.integration import test_semantic_gate_execution as gate_matrix

pytest_plugins = ["pytester"]

HOOK_SOURCE = (Path(__file__).parent / "conftest.py").read_text(encoding="utf-8")

CALL_SKIP = """
import pytest

def test_wrapper():
    pytest.skip("semantic gate off")
"""
MARK_SKIP = """
import pytest

@pytest.mark.skip(reason="semantic gate off")
def test_wrapper():
    pass
"""
MODULE_SKIP = """
import pytest

pytest.skip("semantic gate off", allow_module_level=True)
"""
XFAIL = """
import pytest

def test_wrapper():
    pytest.xfail("known")
"""


def _run(pytester: pytest.Pytester, source: str) -> pytest.RunResult:
    pytester.makeconftest(HOOK_SOURCE)
    module = pytester.makepyfile(source)
    return pytester.runpytest("-p", "no:randomly", module)


@pytest.mark.parametrize("source", [CALL_SKIP, MARK_SKIP], ids=["call", "mark"])
def test_certifying_mode_fails_a_skipped_item(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    monkeypatch.setenv("ENT_AUDIT_X_CERTIFYING", "1")
    result = _run(pytester, source)
    assert result.ret != 0
    assert result.parseoutcomes().get("skipped", 0) == 0
    result.stdout.fnmatch_lines(["*semantic gate off*"])


def test_certifying_mode_fails_a_skipped_module(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENT_AUDIT_X_CERTIFYING", "1")
    result = _run(pytester, MODULE_SKIP)
    assert result.ret != 0
    assert result.parseoutcomes().get("skipped", 0) == 0
    result.stdout.fnmatch_lines(["*semantic gate off*"])


def test_default_mode_keeps_skips(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENT_AUDIT_X_CERTIFYING", raising=False)
    result = _run(pytester, CALL_SKIP)
    result.assert_outcomes(skipped=1)
    assert result.ret == 0


def test_certifying_mode_leaves_xfail_unchanged(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENT_AUDIT_X_CERTIFYING", "1")
    result = _run(pytester, XFAIL)
    result.assert_outcomes(xfailed=1)
    assert result.ret == 0


@pytest.mark.parametrize(
    ("certifying", "outcome"),
    [("1", pytest.fail.Exception), ("0", pytest.skip.Exception)],
    ids=["certifying", "default"],
)
def test_gate_matrix_without_its_variable(
    monkeypatch: pytest.MonkeyPatch, certifying: str, outcome: type[BaseException]
) -> None:
    monkeypatch.setenv("ENT_AUDIT_X_CERTIFYING", certifying)
    monkeypatch.delenv("ENT_AUDIT_X_GATE_MATRIX", raising=False)
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception)) as caught:
        gate_matrix.test_semantic_gate_matrix_optional("ENT-A-DEBT-01")
    assert caught.type is outcome
