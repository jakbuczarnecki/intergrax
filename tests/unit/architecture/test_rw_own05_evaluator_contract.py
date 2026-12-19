# © Artur Czarnecki. All rights reserved.

"""RW-plan architecture guard NT-OWN-05-1 (PDC-D5-R005): one evaluator contract.

Ruling R18: ``intergrax.eval.evaluators.Evaluator`` is the sole evaluator contract (member shape
``evaluator_id`` + ``kind`` + ``evaluate``). The other ``*Evaluator`` Protocols are domain ports and
must not repeat that member shape. Pure guard: it tightens or loosens no existing gate.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CANONICAL = "intergrax/eval/evaluators.py"
_SHAPE = frozenset({"evaluator_id", "kind", "evaluate"})


def _members(node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(item.name)
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            names.add(item.target.id)
    return names


def _scan(*extra_roots: Path) -> tuple[list[str], list[str]]:
    """Return (modules defining a class named ``Evaluator``, modules defining a contract-shaped class)."""
    roots = [(_REPO_ROOT / name, _REPO_ROOT) for name in ("intergrax", "agents", "applications")]
    roots += [(extra, extra) for extra in extra_roots]
    named: list[str] = []
    shaped: list[str] = []
    for root, base in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            relative = path.relative_to(base).as_posix()
            if "/tests/" in relative or "/docker/runtime-context/" in relative:
                continue
            text = path.read_text(encoding="utf-8")
            if "evaluator_id" not in text and "class Evaluator" not in text:
                continue
            for node in ast.walk(ast.parse(text)):
                if not isinstance(node, ast.ClassDef):
                    continue
                if node.name == "Evaluator":
                    named.append(relative)
                if _SHAPE <= _members(node):
                    shaped.append(f"{relative}:{node.name}")
    return named, shaped


def test_nt_own_05_1_evaluator_contract_has_one_owner() -> None:
    named, shaped = _scan()
    assert named == [_CANONICAL]
    assert shaped == [f"{_CANONICAL}:Evaluator"], shaped


def test_canonical_evaluator_is_a_protocol() -> None:
    tree = ast.parse((_REPO_ROOT / _CANONICAL).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Evaluator")
    assert any(isinstance(b, ast.Name) and b.id == "Protocol" for b in node.bases)


def test_seeded_second_evaluator_contract_is_detected(tmp_path: Path) -> None:
    rogue = tmp_path / "agents" / "rogue" / "evaluator_port.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text(
        "from typing import Protocol\n\n"
        "class Evaluator(Protocol):\n"
        "    evaluator_id: str\n    kind: str\n    def evaluate(self, subject): ...\n",
        encoding="utf-8",
    )
    named, shaped = _scan(tmp_path)
    assert "agents/rogue/evaluator_port.py" in named
    assert "agents/rogue/evaluator_port.py:Evaluator" in shaped


def test_seeded_differently_named_clone_is_detected(tmp_path: Path) -> None:
    rogue = tmp_path / "intergrax" / "x" / "clone.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text(
        "class RunEvaluator:\n"
        "    @property\n    def evaluator_id(self): ...\n"
        "    @property\n    def kind(self): ...\n"
        "    def evaluate(self, subject): ...\n",
        encoding="utf-8",
    )
    _, shaped = _scan(tmp_path)
    assert "intergrax/x/clone.py:RunEvaluator" in shaped
