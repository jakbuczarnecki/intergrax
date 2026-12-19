# © Artur Czarnecki. All rights reserved.

"""FRZ-TYP-06 ratchet — ``# type: ignore`` and ``cast(`` on the frozen contract surface (test-only gate).

Every site must be inside the ceiling and carry a per-site justification entry in
``typ06_type_ignore_cast_ceiling.v1.json``. The scan lives here (no change under scripts/).
"""

from __future__ import annotations

import ast
import io
import json
import re
import shutil
import tokenize
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_SURFACE = _REPO / "intergrax" / "contracts"
_CEILING_FILE = Path(__file__).with_name("typ06_type_ignore_cast_ceiling.v1.json")
_IGNORE_RE = re.compile(r"#\s*type:\s*ignore")


def _site_key(rel: str, kind: str, line_text: str) -> str:
    return f"{rel}|{kind}|{' '.join(line_text.split())}"


def scan_sites(surface_root: Path) -> list[dict[str, Any]]:
    sites: list[dict[str, Any]] = []
    for path in sorted(surface_root.rglob("*.py")):
        rel = path.relative_to(surface_root).as_posix()
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and _IGNORE_RE.search(tok.string):
                line_no = tok.start[0]
                sites.append(
                    {
                        "kind": "type_ignore",
                        "path": rel,
                        "line": line_no,
                        "key": _site_key(rel, "type_ignore", lines[line_no - 1]),
                    }
                )
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_cast = (isinstance(func, ast.Name) and func.id == "cast") or (
                isinstance(func, ast.Attribute) and func.attr == "cast"
            )
            if is_cast:
                sites.append(
                    {
                        "kind": "cast",
                        "path": rel,
                        "line": node.lineno,
                        "key": _site_key(rel, "cast", lines[node.lineno - 1]),
                    }
                )
    return sites


def evaluate(surface_root: Path, ceiling: dict[str, Any]) -> list[str]:
    sites = scan_sites(surface_root)
    violations: list[str] = []
    justified = {entry["key"] for entry in ceiling.get("justifications", []) if str(entry.get("reason", "")).strip()}
    for kind, limit in sorted(ceiling["ceilings"].items()):
        count = sum(1 for s in sites if s["kind"] == kind)
        if count > limit:
            violations.append(f"{kind}: ceiling={limit} current={count}")
    for s in sites:
        if s["key"] not in justified:
            violations.append(f"unjustified {s['kind']} site {s['path']}:{s['line']}")
    return violations


def _load_ceiling() -> dict[str, Any]:
    return json.loads(_CEILING_FILE.read_text(encoding="utf-8"))


def _copy_surface(tmp_path: Path) -> Path:
    dest = tmp_path / "contracts"
    shutil.copytree(_SURFACE, dest, ignore=shutil.ignore_patterns("__pycache__"))
    return dest


def test_typ06_real_surface_equals_ceiling_and_is_justified() -> None:
    assert evaluate(_SURFACE, _load_ceiling()) == []


def test_typ06_seeded_type_ignore_fails(tmp_path: Path) -> None:
    root = _copy_surface(tmp_path)
    target = next(root.rglob("*.py"))
    target.write_text(
        target.read_text(encoding="utf-8") + "\nX_SEEDED: int = 'a'  # type: ignore[assignment]\n", encoding="utf-8"
    )
    violations = evaluate(root, _load_ceiling())
    assert any("type_ignore" in v for v in violations), violations


def test_typ06_seeded_cast_fails(tmp_path: Path) -> None:
    root = _copy_surface(tmp_path)
    target = next(root.rglob("*.py"))
    target.write_text(
        target.read_text(encoding="utf-8") + "\nfrom typing import cast as _cast\nX_SEEDED = _cast(int, 'a')\n"
        "import typing\nY_SEEDED = typing.cast(int, 'b')\n",
        encoding="utf-8",
    )
    violations = evaluate(root, _load_ceiling())
    assert any("cast" in v for v in violations), violations


def test_typ06_site_without_justification_fails(tmp_path: Path) -> None:
    root = _copy_surface(tmp_path)
    target = next(root.rglob("*.py"))
    target.write_text(target.read_text(encoding="utf-8") + "\nX_SEEDED: int = 'a'  # type: ignore\n", encoding="utf-8")
    raised = dict(_load_ceiling())
    raised["ceilings"] = {"cast": 0, "type_ignore": 1}
    violations = evaluate(root, raised)
    assert any("unjustified" in v for v in violations), violations
