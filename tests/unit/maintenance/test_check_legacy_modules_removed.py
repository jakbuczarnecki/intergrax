# © Artur Czarnecki. All rights reserved.

"""Exit codes of ``check_legacy_modules_removed`` (Phase CLEAN)."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.maintenance import check_legacy_modules_removed as audit

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SCANNED_FILE = "agents/sample.py"


def _write(repo_root: Path, rel: str, source: str) -> None:
    target = repo_root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")


@pytest.fixture
def repo_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the script's repository root at an empty temporary tree."""
    fake_script = tmp_path / "scripts" / "maintenance" / "check_legacy_modules_removed.py"
    monkeypatch.setattr(audit, "__file__", str(fake_script))
    return tmp_path


def test_clean_tree_passes(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(repo_root, _SCANNED_FILE, "# import intergrax.chains\nimport intergrax.tools\n")

    assert audit.main() == 0
    assert "legacy module removal audit: OK" in capsys.readouterr().out


@pytest.mark.parametrize("module", audit.REMOVED_MODULES)
def test_restored_module_fails(
    repo_root: Path,
    capsys: pytest.CaptureFixture[str],
    module: str,
) -> None:
    _write(repo_root, module, "")

    assert audit.main() == 1
    assert f"removed module still present: {module}" in capsys.readouterr().out


@pytest.mark.parametrize("forbidden", audit.FORBIDDEN_IMPORTS)
def test_forbidden_import_fails(
    repo_root: Path,
    capsys: pytest.CaptureFixture[str],
    forbidden: str,
) -> None:
    _write(repo_root, _SCANNED_FILE, f"{forbidden}\n")

    assert audit.main() == 1
    assert f"{_SCANNED_FILE}:1: {forbidden}" in capsys.readouterr().out
