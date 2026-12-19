"""AFS-W3-07: the RW gates scan tracked or new sources, never gitignored copies."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from tests.unit.architecture import test_rw_gates_plugin_contracts as plugin_gate
from tests.unit.architecture import test_rw_gates_production_only_bypass as bypass_gate
from tests.unit.architecture import test_rw_gates_transport_semantics as transport_gate
from tests.unit.architecture.rw_gates_scan_files import keep_scanned, rglob_py

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_IGNORED = "applications/demo/docker/runtime-context/intergrax/debug/router.py"
_TRACKED = "intergrax/tracked_violation.py"
_UNTRACKED = "agents/new_violation.py"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def seeded_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("**/docker/runtime-context/\n", encoding="utf-8")
    for rel in (_IGNORED, _TRACKED, _UNTRACKED):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", ".gitignore", _TRACKED)
    return tmp_path


def test_plain_walk_sees_the_ignored_copy_but_the_gate_listing_does_not(seeded_repo: Path) -> None:
    assert seeded_repo / _IGNORED in set(seeded_repo.rglob("*.py"))

    names = {p.relative_to(seeded_repo).as_posix() for p in rglob_py(seeded_repo, seeded_repo)}

    assert _IGNORED not in names
    assert {_TRACKED, _UNTRACKED} <= names


def test_keep_scanned_drops_ignored_glob_results(seeded_repo: Path) -> None:
    globbed = (seeded_repo / "applications").rglob("*.py")

    assert keep_scanned(globbed, seeded_repo) == []


def test_transport_product_modules_skip_ignored_copy_and_keep_tracked(seeded_repo: Path) -> None:
    (seeded_repo / "applications" / "demo" / "mcp").mkdir(parents=True, exist_ok=True)
    modules = {p.relative_to(seeded_repo).as_posix() for p in transport_gate._product_modules(seeded_repo)}

    assert _IGNORED not in modules
    assert _TRACKED in modules


def test_ignored_runtime_context_violation_is_flagged_by_old_walk_not_by_gate_scan(tmp_path: Path) -> None:
    """RED contrast: the pre-fix walk (``rglob``) flags the ignored copy, the gate scan does not."""
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("**/docker/runtime-context/\n", encoding="utf-8")
    violation = "from fastapi import APIRouter\n"
    copy = tmp_path / "applications/demo/docker/runtime-context/intergrax/debug/router.py"
    real = tmp_path / "intergrax/debug/router.py"
    for path in (copy, real):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(violation, encoding="utf-8")
    (tmp_path / "agents").mkdir()
    _git(tmp_path, "add", ".gitignore", "intergrax/debug/router.py")

    old_walk = {p for name in transport_gate._PRODUCT_ROOTS for p in (tmp_path / name).rglob("*.py")}
    old_flagged = {p for p in old_walk if transport_gate.imports_framework(p.read_text(encoding="utf-8"))}
    new_flagged = transport_gate._rule3(tmp_path)

    assert copy in old_flagged
    assert copy not in new_flagged
    assert new_flagged == {real}


def test_seeded_tracked_violation_is_still_detected_by_each_gate() -> None:
    assert list(plugin_gate._llm_registration_bypasses("intergrax/x.py", "G = 'intergrax.llm_providers'\n"))
    assert list(
        bypass_gate._production_only_bypasses(
            "intergrax/x.py", "def f(production_mode):\n    if production_mode:\n        pass\n"
        )
    )
    assert transport_gate.imports_framework("import fastapi\n")
