# © Artur Czarnecki. All rights reserved.

"""AFS-W2-03 — static closed-world gate for NOT_COMPOSED capabilities."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.gates.not_composed_closed_world import (
    KIND_ATTR_ASSIGN,
    KIND_KEYWORD,
    KIND_METHOD,
    KIND_SYMBOL,
    MANIFEST_REL,
    Entry,
    check_closed_world,
)
from scripts.gates.not_composed_declarations import DECLARATIONS

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEF = "intergrax/cap/impl.py"
_CONSUMER = "applications/app/host.py"

_DEF_SOURCE = """
class Service:
    artifact_store: object | None = None

    def __init__(self, *, retry_policy=None, store=None):
        self.retry_policy = retry_policy

    def retire(self):
        return None


def entry_point():
    return 1
"""

_PLAIN_DECLARATIONS = {
    "EX-T-01": (
        Entry(KIND_SYMBOL, "entry_point", (_DEF,)),
        Entry(KIND_METHOD, "retire", (_DEF,), owner="Service"),
        Entry(KIND_KEYWORD, "Service", (_DEF,), keyword="retry_policy"),
        Entry(KIND_ATTR_ASSIGN, "Service", (_DEF,), keyword="artifact_store"),
    )
}


def _tree(tmp_path: Path, consumer: str | None, *, marked: tuple[str, ...] = ("EX-T-01",)) -> Path:
    (tmp_path / "intergrax/cap").mkdir(parents=True)
    (tmp_path / _DEF).write_text(_DEF_SOURCE, encoding="utf-8")
    (tmp_path / "intergrax/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "intergrax/cap/__init__.py").write_text("", encoding="utf-8")
    manifest = tmp_path / MANIFEST_REL
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"not_composed": [{"id": i, "mark": "NOT_COMPOSED"} for i in marked]}),
        encoding="utf-8",
    )
    if consumer is not None:
        (tmp_path / _CONSUMER).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / _CONSUMER).write_text(consumer, encoding="utf-8")
    return tmp_path


def _messages(root: Path) -> list[str]:
    return [v.render() for v in check_closed_world(root, _PLAIN_DECLARATIONS)]


def test_real_tree_closed_world_holds() -> None:
    violations = check_closed_world(_REPO_ROOT, DECLARATIONS)
    assert [v.render() for v in violations] == []


def test_real_tree_declarations_cover_the_eight_ex_ids() -> None:
    assert sorted(DECLARATIONS) == [
        "EX-D1-03",
        "EX-D1-05",
        "EX-D1-06",
        "EX-D2-03",
        "EX-D3-02",
        "EX-D5-02",
        "EX-D7-02",
        "EX-D8-02",
    ]


def test_clean_seeded_tree_passes(tmp_path: Path) -> None:
    root = _tree(tmp_path, "def unrelated():\n    return 1\n")
    assert _messages(root) == []


@pytest.mark.parametrize(
    ("consumer", "needle"),
    [
        ("from intergrax.cap.impl import entry_point\n", "imports entry_point"),
        ("from intergrax.cap.impl import *\n", "wildcard import"),
        ("from intergrax.cap import impl\nimpl.entry_point()\n", "attribute access impl.entry_point"),
        ("import intergrax.cap.impl\nintergrax.cap.impl.entry_point()\n", "attribute access"),
        ("def f(reg):\n    reg.retire()\n", "attribute access .retire"),
        ("def f(o):\n    return getattr(o, 'retire')\n", "getattr"),
        ("from intergrax.cap.impl import Service as S\nS(retry_policy=1)\n", "passes retry_policy="),
        ("def f(ctx):\n    ctx.artifact_store = object()\n", "assignment to .artifact_store"),
        ("import importlib\nimportlib.import_module('intergrax.cap.impl.entry_point')\n", "string reference"),
    ],
)
def test_seeded_composition_fails_with_file_and_line(tmp_path: Path, consumer: str, needle: str) -> None:
    root = _tree(tmp_path, consumer)
    messages = _messages(root)
    assert any(needle in m and m.startswith(f"{_CONSUMER}:") for m in messages), messages


def test_alias_import_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, "import intergrax.cap.impl as m\nm.entry_point()\n")
    messages = _messages(root)
    assert any("attribute access m.entry_point" in m and m.startswith(f"{_CONSUMER}:2:") for m in messages), messages


def test_from_import_alias_fails_at_import_line(tmp_path: Path) -> None:
    root = _tree(tmp_path, "from intergrax.cap.impl import entry_point as ep\nep()\n")
    messages = _messages(root)
    assert any(m.startswith(f"{_CONSUMER}:1:") and "imports entry_point" in m for m in messages), messages


def test_relative_import_alias_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, None)
    (root / "intergrax/cap/sibling.py").write_text("from . import impl as i\ni.entry_point()\n", encoding="utf-8")
    messages = _messages(root)
    assert any(m.startswith("intergrax/cap/sibling.py:2:") for m in messages), messages


def test_reference_inside_definition_site_is_allowed(tmp_path: Path) -> None:
    root = _tree(tmp_path, None)
    (root / _DEF).write_text(_DEF_SOURCE + "\n_x = entry_point()\n", encoding="utf-8")
    assert _messages(root) == []


def test_test_files_are_not_production(tmp_path: Path) -> None:
    root = _tree(tmp_path, None)
    (root / "applications/app/tests").mkdir(parents=True)
    (root / "applications/app/tests/test_x.py").write_text(
        "from intergrax.cap.impl import entry_point\n", encoding="utf-8"
    )
    assert _messages(root) == []


def test_stale_symbol_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, None)
    (root / _DEF).write_text("def renamed_entry_point():\n    return 1\n", encoding="utf-8")
    messages = _messages(root)
    assert any("stale declaration" in m and "entry_point" in m for m in messages), messages
    assert any("stale declaration" in m and "Service.retire" in m for m in messages), messages


def test_missing_definition_file_is_stale(tmp_path: Path) -> None:
    root = _tree(tmp_path, None)
    (root / _DEF).unlink()
    assert any("stale declaration" in m for m in _messages(root))


def test_declared_capability_without_manifest_mark_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, None, marked=())
    messages = _messages(root)
    assert any("EX-T-01" in m and "not marked NOT_COMPOSED" in m for m in messages), messages


def test_cli_closed_world_passes_on_real_tree() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.gates.check_not_composed_reachability", "--closed-world"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "closed world holds" in result.stdout


def test_cli_closed_world_fails_on_seeded_tree(tmp_path: Path) -> None:
    root = _tree(tmp_path, "from intergrax.cap.impl import entry_point\n")
    # the seeded tree has no real declarations: reuse the real table against an empty-ish tree to see the fail path
    result = subprocess.run(
        [sys.executable, "-m", "scripts.gates.check_not_composed_reachability", "--closed-world", "--root", str(root)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "DENIED" in result.stderr
