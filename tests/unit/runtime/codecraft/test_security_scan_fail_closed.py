# © Artur Czarnecki. All rights reserved.

"""The pre-execution security scan fails closed when the scanner raises."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.runtime.codecraft.orchestrator import CodeCraftOrchestrator
from intergrax.tools.providers.codecraft import service

pytestmark = [pytest.mark.unit]


class _RaisingScanner:
    def scan_repo(self, repo_path: str) -> object:
        raise RuntimeError("scanner unavailable")


class _CleanScanner:
    def scan_repo(self, repo_path: str) -> object:
        return SimpleNamespace(status="clean")


def _orchestrator(scanner: object | None) -> CodeCraftOrchestrator:
    orchestrator = object.__new__(CodeCraftOrchestrator)
    orchestrator._ctx = SimpleNamespace(security_scanner=scanner)  # type: ignore[attr-defined]
    return orchestrator


@pytest.mark.parametrize("code", ["print('hello')", "import os\nos.system('x')", "eval('1')"])
def test_orchestrator_scan_exception_fails_closed(code: str) -> None:
    assert _orchestrator(_RaisingScanner())._security_scan_passed(code) is False


@pytest.mark.parametrize("code", ["print('hello')", "import os\nos.system('x')", "eval('1')"])
def test_service_scan_exception_fails_closed(code: str) -> None:
    ctx = SimpleNamespace(security_scanner=_RaisingScanner())
    assert service._security_scan_passed(ctx, code) is False  # type: ignore[arg-type]


def test_absent_scanner_fails_closed() -> None:
    assert _orchestrator(None)._security_scan_passed("print(1)") is False
    assert service._security_scan_passed(SimpleNamespace(security_scanner=None), "print(1)") is False  # type: ignore[arg-type]


def test_scanner_clean_status_passes() -> None:
    assert _orchestrator(_CleanScanner())._security_scan_passed("print(1)") is True
