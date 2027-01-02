# © Artur Czarnecki. All rights reserved.

"""Injection through retrieved text has no path: neither package reaches a retrieval component.

When this fails, a retrieval path was added: REQ-SFX-029 then needs hostile documents in that path.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPOSITORY = Path(__file__).resolve().parents[4]
_PACKAGES = ("agents/scenario_factory", "applications/scenario_studio_application")
_RETRIEVAL = frozenset(
    {
        "rag",
        "knowledge",
        "vendor_knowledge",
        "websearch",
        "retrieval",
        "vector_store",
        "vectorstore",
        "embeddings",
    }
)

#: The register of tenant connections and its durable store live in the same platform package but retrieve no text.
_CONNECTION_REGISTER = (
    "intergrax.runtime.vendor_knowledge.tenant_connections.",
    "intergrax.runtime.vendor_knowledge.tenant_connection_document_store.",
)


def _sources(package: str) -> list[Path]:
    root = _REPOSITORY / package
    skipped = {"tests", "web", ".venv", "build"}
    return [path for path in root.rglob("*.py") if not skipped & set(path.relative_to(root).parts)]


def _imported(source: str) -> Iterator[str]:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield from (f"{node.module or ''}.{alias.name}" for alias in node.names)


def _retrieval_imports(source: str) -> list[str]:
    return [
        name
        for name in _imported(source)
        if _RETRIEVAL & set(name.split(".")) and not name.startswith(_CONNECTION_REGISTER)
    ]


@pytest.mark.parametrize("package", _PACKAGES)
def test_no_module_imports_a_retrieval_component(package: str) -> None:
    sources = _sources(package)
    assert sources

    found = {
        path.relative_to(_REPOSITORY).as_posix(): _retrieval_imports(path.read_text(encoding="utf-8"))
        for path in sources
    }

    assert {name: imports for name, imports in found.items() if imports} == {}


@pytest.mark.parametrize(
    "source",
    [
        "from intergrax.rag import x",
        "import intergrax.knowledge",
        "from a import rag",
        "import a.vendor_knowledge",
        "from intergrax.runtime.vendor_knowledge import tenant_connections",
        "from intergrax.runtime.vendor_knowledge import tenant_connection_document_store",
        "from intergrax.runtime.vendor_knowledge.retrieval import x",
    ],
)
def test_the_check_sees_a_retrieval_import(source: str) -> None:
    assert _retrieval_imports(source)
