# © Artur Czarnecki. All rights reserved.

"""NT-BND-04: the Tier-0 import audit covers every intergrax subpackage (fail-closed).

The audit script is copied into a synthetic repository tree and run as a subprocess, so
the behaviour is checked without touching the real tree.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "maintenance" / "check_intergrax_no_applications_imports.py"


def _run_audit(tmp_path: Path, files: dict[str, str]) -> subprocess.CompletedProcess[str]:
    target = tmp_path / "scripts" / "maintenance"
    target.mkdir(parents=True)
    shutil.copy(_SCRIPT, target / _SCRIPT.name)
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(target / _SCRIPT.name)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_clean_tree_exits_zero(tmp_path: Path) -> None:
    result = _run_audit(tmp_path, {"intergrax/memory/ok.py": "import os\n"})
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    "rel",
    [
        "intergrax/runtime/seed.py",
        "intergrax/memory/seed.py",
        "intergrax/hosting/seed.py",
        "intergrax/platform/nested/seed.py",
        "intergrax/brand_new_subpackage/seed.py",
    ],
)
@pytest.mark.parametrize("stmt", ["import applications.demo\n", "from applications.demo import x\n"])
def test_seeded_tier3_import_fails_in_any_intergrax_subpackage(tmp_path: Path, rel: str, stmt: str) -> None:
    result = _run_audit(tmp_path, {rel: stmt})
    assert result.returncode == 1, result.stdout
    assert rel in result.stdout


def test_intergrax_applications_allowed_outside_named_roots(tmp_path: Path) -> None:
    result = _run_audit(tmp_path, {"intergrax/cli/ok.py": "from intergrax.applications import x\n"})
    assert result.returncode == 0, result.stdout


def test_intergrax_applications_still_banned_in_named_roots(tmp_path: Path) -> None:
    result = _run_audit(tmp_path, {"intergrax/runtime/seed.py": "from intergrax.applications import x\n"})
    assert result.returncode == 1, result.stdout


def test_test_directories_are_skipped(tmp_path: Path) -> None:
    result = _run_audit(tmp_path, {"intergrax/memory/tests/t.py": "import applications.demo\n"})
    assert result.returncode == 0, result.stdout
