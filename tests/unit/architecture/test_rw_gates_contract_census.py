"""T-IGX-043-J contract census gate (NT-OWN-02-1).

Two ``intergrax`` classes with the same annotated field set (three fields or more)
are a duplicate contract. A new duplicate needs an entry in ``_RATIFIED``.
The baseline file freezes the duplicates present when the gate landed: they are
NOT ratified, they may only shrink.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_BASELINE = Path(__file__).with_name("rw_gates_contract_census_unratified.txt")
_MIN_FIELDS = 3
# Group line ("path::Class | path::Class") -> reason the duplication is intended.
_RATIFIED: dict[str, str] = {}


def _duplicate_groups(sources: Iterable[tuple[str, str]]) -> set[str]:
    by_fields: defaultdict[tuple[str, ...], list[str]] = defaultdict(list)
    for path, source in sources:
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ClassDef):
                continue
            fields = tuple(
                sorted(
                    f"{item.target.id}:{ast.unparse(item.annotation)}"
                    for item in node.body
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                )
            )
            if len(fields) >= _MIN_FIELDS:
                by_fields[fields].append(f"{path}::{node.name}")
    return {" | ".join(sorted(owners)) for owners in by_fields.values() if len(owners) > 1}


def _product_sources() -> Iterable[tuple[str, str]]:
    for file in sorted((_REPO / "intergrax").rglob("*.py")):
        yield file.relative_to(_REPO).as_posix(), file.read_text(encoding="utf-8-sig")


def test_nt_own_02_1_no_unratified_duplicate_contract() -> None:
    current = _duplicate_groups(_product_sources())
    baseline = set(_BASELINE.read_text(encoding="utf-8").split("\n")) - {""}
    assert sorted(current - baseline - set(_RATIFIED)) == [], "new duplicate contract"
    assert sorted((baseline | set(_RATIFIED)) - current) == [], "stale entry: remove it"


def test_nt_own_02_1_census_detects_seeded_second_contract() -> None:
    canonical = "class Ref:\n    tenant_id: str\n    run_id: str\n    digest: str\n"
    seeded = canonical.replace("class Ref", "class RefCopy")
    groups = _duplicate_groups([("a.py", canonical), ("b.py", seeded)])
    assert groups == {"a.py::Ref | b.py::RefCopy"}
