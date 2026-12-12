# © Artur Czarnecki. All rights reserved.

"""ECS-S5-39 (EDER-N-0001): the LocalSearch step is the only production binder of the source scope."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_PRODUCTION_ROOTS = ("intergrax", "agents", "applications")
_BINDER = "agents/local_search/steps/search_job.py"
_CONTRACT = "intergrax/contracts/rag_retrieval_source_scope.py"
_REEXPORT = "intergrax/tools/providers/rag/source_scope_transport.py"

# Every way to set the scope: the two public writers and the context variable itself.
_WRITERS = frozenset(
    {
        "bind_rag_retrieval_source_scope",
        "rag_retrieval_source_scope",
        "_RAG_RETRIEVAL_SOURCE_SCOPE",
    }
)


def _writer_references(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found.update(alias.name for alias in node.names if alias.name in _WRITERS)
        elif isinstance(node, ast.Name) and node.id in _WRITERS:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in _WRITERS:
            found.add(node.attr)
    return found


def _production_references() -> dict[str, set[str]]:
    references: dict[str, set[str]] = {}
    for root in _PRODUCTION_ROOTS:
        for path in (_REPO / root).rglob("*.py"):
            relative = path.relative_to(_REPO)
            if {"tests", "node_modules", ".venv"} & set(relative.parts):
                continue
            text = path.read_text(encoding="utf-8-sig")
            if "rag_retrieval_source_scope" not in text.lower():
                continue
            found = _writer_references(ast.parse(text, filename=relative.as_posix()))
            if found:
                references[relative.as_posix()] = found
    return references


def test_local_search_step_is_the_only_production_binder() -> None:
    references = _production_references()
    assert "bind_rag_retrieval_source_scope" in references.get(_BINDER, set())
    assert sorted(set(references) - {_BINDER, _CONTRACT, _REEXPORT}) == []


def test_reexport_module_does_not_bind() -> None:
    tree = ast.parse((_REPO / _REEXPORT).read_text(encoding="utf-8-sig"))
    assert [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)] == []


@pytest.mark.parametrize(
    "source",
    [
        "from intergrax.contracts.rag_retrieval_source_scope import bind_rag_retrieval_source_scope as b",
        "scope_module.bind_rag_retrieval_source_scope(state)",
        "with rag_retrieval_source_scope(state):\n    pass",
        "scope_module._RAG_RETRIEVAL_SOURCE_SCOPE.set(state)",
    ],
)
def test_detector_sees_every_writer_form(source: str) -> None:
    assert _writer_references(ast.parse(source))
