# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""The neutral ``ObservabilityBackend`` port and its generic metrics tools name no query language."""

from __future__ import annotations

import ast
import inspect
import re

import pytest
from intergrax.integrations.contracts import observability_backend
from intergrax.tools.providers.observability.bundle import register_observability_tools
from intergrax.tools.providers.observability.service import (
    METRICS_QUERY_INSTANT_TOOL_ID,
    METRICS_QUERY_RANGE_TOOL_ID,
)
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext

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


def _named_languages(texts: dict[str, str]) -> list[str]:
    return [
        f"{where} names {language}"
        for where, text in texts.items()
        for language in sorted({word.lower() for word in re.findall(r"[A-Za-z]+", text)} & _QUERY_LANGUAGES)
    ]


def _generic_metrics_tool_texts() -> dict[str, str]:
    registry = ToolRegistry()
    register_observability_tools(registry, ToolWiringContext())
    texts: dict[str, str] = {}
    for tool_id in (METRICS_QUERY_INSTANT_TOOL_ID, METRICS_QUERY_RANGE_TOOL_ID):
        contract = registry.get(tool_id).contract
        texts[f"{tool_id} description"] = contract.description
        texts[f"{tool_id} description_short"] = contract.description_short
        for name, field in contract.input_schema.model_fields.items():
            texts[f"{tool_id} field {name}"] = field.description or ""
    return texts


def test_generic_metrics_tools_name_no_query_language() -> None:
    assert _named_languages(_generic_metrics_tool_texts()) == []


def test_seeded_tool_description_naming_a_language_is_detected() -> None:
    seeded = _generic_metrics_tool_texts()
    seeded[f"{METRICS_QUERY_INSTANT_TOOL_ID} field query"] = "PromQL instant query."

    assert _named_languages(seeded) == ["metrics.query_instant field query names promql"]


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


def test_generic_metrics_tools_carry_no_vendor_tag() -> None:
    registry = ToolRegistry()
    register_observability_tools(registry, ToolWiringContext())
    for tool_id in (METRICS_QUERY_INSTANT_TOOL_ID, METRICS_QUERY_RANGE_TOOL_ID):
        assert registry.get(tool_id).contract.tags == ("metrics", "observability")
