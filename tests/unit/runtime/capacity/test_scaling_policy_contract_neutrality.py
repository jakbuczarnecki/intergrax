# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05-P152: the scaling policy contract names no concrete backend."""

import ast
import re
from pathlib import Path

import pytest
from intergrax.contracts import scaling_policy

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_BACKEND_NAME = re.compile(r"celery|k8s|kube|docker|nomad|sidekiq|rabbitmq|kafka|redis", re.IGNORECASE)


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
