# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""The neutral ``ObservabilityBackend`` port names no query language and no vendor API path."""

from __future__ import annotations

import ast
import inspect
import re

import pytest
from intergrax.integrations.contracts import observability_backend

pytestmark = pytest.mark.unit

_QUERY_LANGUAGES = frozenset(
    {"cypher", "esql", "flux", "jql", "kql", "logql", "lucene", "nrql", "promql", "spl", "sql", "traceql"}
)
_API_PATH = re.compile(r"/api/")


def _violations(source: str) -> list[str]:
    found: list[str] = []
    words = {word.lower() for word in re.findall(r"[A-Za-z]+", source)}
    found.extend(f"module text names {language}" for language in sorted(words & _QUERY_LANGUAGES))
    if _API_PATH.search(source):
        found.append("module text names an API path")

    port = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "ObservabilityBackend"
    )
    for method in (node for node in port.body if isinstance(node, ast.FunctionDef)):
        arguments = method.args
        for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
            if set(argument.arg.lower().split("_")) & _QUERY_LANGUAGES:
                found.append(f"{method.name} parameter {argument.arg}")
    return found


def test_port_names_no_query_language() -> None:
    assert _violations(inspect.getsource(observability_backend)) == []


def test_seeded_query_language_names_are_detected() -> None:
    seeded = (
        "class ObservabilityBackend:\n"
        "    def query_instant(self, promql: str) -> None:\n"
        '        """Run a PromQL query (``/api/v1/query``)."""\n'
    )

    assert _violations(seeded) == [
        "module text names promql",
        "module text names an API path",
        "query_instant parameter promql",
    ]
