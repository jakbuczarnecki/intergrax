# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05-P152/P156: the scaling policy contract and capacity runtime name no concrete backend."""

import ast
import re
from pathlib import Path

import pytest
from intergrax.contracts import scaling_policy
from intergrax.runtime import capacity

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_BACKEND_NAME = re.compile(r"celery|k8s|kube|docker|nomad|sidekiq|rabbitmq|kafka|redis", re.IGNORECASE)
# Composition may bind a named backend to a neutral slot: it imports the provider
# package and reads that provider's environment variable. Nothing else is exempt.
_PROVIDER_PACKAGE = "intergrax.integrations.providers."
_ENVIRONMENT_VARIABLE = re.compile(r"INTERGRAX_[A-Z0-9_]+")


def _backend_named(source: str) -> list[str]:
    """Return every identifier, value and docstring of a module that names a concrete backend."""
    declared: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            declared.append(node.id)
        elif isinstance(node, ast.ClassDef):
            declared.append(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            declared.append(node.value)
    return [text for text in declared if _BACKEND_NAME.search(text)]


def test_scaling_policy_contract_names_no_concrete_backend() -> None:
    source = Path(scaling_policy.__file__).read_text(encoding="utf-8")

    assert _backend_named(source) == []


def test_backend_name_scan_reports_seeded_member_and_value() -> None:
    seeded = 'class Target(str, Enum):\n    CELERY_POOL = "pool"\n    DEPLOYMENT = "scale_k8s_deployment"\n'

    assert _backend_named(seeded) == ["CELERY_POOL", "scale_k8s_deployment"]


def _backend_tokens(source: str) -> list[str]:
    """Return every identifier and string token of a runtime module that names a backend."""
    nodes = list(ast.walk(ast.parse(source)))
    bound = {
        alias.asname or alias.name
        for node in nodes
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(_PROVIDER_PACKAGE)
        for alias in node.names
    }
    declared: list[str] = []
    for node in nodes:
        if isinstance(node, ast.Name):
            declared.extend([] if node.id in bound else [node.id])
        elif isinstance(node, ast.Attribute):
            declared.append(node.attr)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            declared.append(node.name)
        elif isinstance(node, (ast.arg, ast.keyword)):
            declared.append(node.arg or "")
        elif isinstance(node, ast.Import):
            declared.extend(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not (node.module or "").startswith(_PROVIDER_PACKAGE):
            declared.append(node.module or "")
            declared.extend(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            declared.append(_ENVIRONMENT_VARIABLE.sub("", node.value))
    return [text for text in declared if _BACKEND_NAME.search(text)]


def test_capacity_runtime_names_no_concrete_backend() -> None:
    modules = sorted(Path(capacity.__file__).parent.rglob("*.py"))

    assert modules
    assert {path.name: _backend_tokens(path.read_text(encoding="utf-8")) for path in modules} == {
        path.name: [] for path in modules
    }


def test_capacity_runtime_scan_reports_seeded_identifiers_and_tokens() -> None:
    seeded = (
        "class CeleryScaler:\n"
        "    def read_k8s_replicas(self, *, kubernetes: int) -> None:\n"
        '        self._celery = "ecp.celery_pool"\n'
    )

    assert sorted(_backend_tokens(seeded)) == [
        "CeleryScaler",
        "_celery",
        "ecp.celery_pool",
        "kubernetes",
        "read_k8s_replicas",
    ]
