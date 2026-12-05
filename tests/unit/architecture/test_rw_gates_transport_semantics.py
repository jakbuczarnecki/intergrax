# © Artur Czarnecki. All rights reserved.

"""NT-BND-06-1 — transport adapters do not construct or interpret runtime events."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_SCAN_ROOTS = (
    "intergrax/queueing",
    "intergrax/hosting",
    "intergrax/integrations/providers/message_bus",
)
_SHARED_ROOT = "intergrax/applications/_shared"
_SHARED_PATTERNS = ("mcp_*.py", "fastapi_*.py", "*_http_*.py")
_EVENT_MODULE = "intergrax.runtime.events.runtime_event"
_PAYLOAD_PACKAGE = "intergrax.runtime.events.payloads"
_EVENT_CLASS = "RuntimeEvent"
_ALTERNATE_CONSTRUCTORS = ("model_construct", "model_validate", "model_validate_json")


def transport_modules(repo: Path = _REPO) -> list[Path]:
    """Every transport module in scope; a missing or empty scan scope is an error."""
    modules: set[Path] = set()
    application_mcp = sorted(path for path in repo.glob("applications/*/mcp") if path.is_dir())
    if not application_mcp:
        raise FileNotFoundError("transport scan root missing: applications/*/mcp")
    for root in (*(repo / name for name in _SCAN_ROOTS), *application_mcp):
        if not root.is_dir():
            raise FileNotFoundError(f"transport scan root missing: {root}")
        modules.update(root.rglob("*.py"))
    for pattern in _SHARED_PATTERNS:
        matched = list((repo / _SHARED_ROOT).glob(pattern))
        if not matched:
            raise FileNotFoundError(f"transport scan pattern matched nothing: {_SHARED_ROOT}/{pattern}")
        modules.update(matched)
    return sorted(modules)


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _in_payload_package(name: str) -> bool:
    return name == _PAYLOAD_PACKAGE or name.startswith(f"{_PAYLOAD_PACKAGE}.")


def transport_semantics_violations(source: str) -> list[str]:
    tree = ast.parse(source)
    violations: list[str] = []
    event_names = {_EVENT_CLASS}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                if _in_payload_package(f"{module}.{alias.name}"):
                    violations.append(f"line {node.lineno}: imports runtime payload {alias.name}")
                if alias.name == _EVENT_CLASS:
                    event_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if _in_payload_package(alias.name):
                    violations.append(f"line {node.lineno}: imports runtime payload {alias.name}")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = _dotted(node.func)
        owner, _, last = called.rpartition(".")
        if last in _ALTERNATE_CONSTRUCTORS:
            called, last = owner, owner.rpartition(".")[2]
        if called in event_names or last == _EVENT_CLASS:
            violations.append(f"line {node.lineno}: constructs {_EVENT_CLASS}")
    return violations


def transport_offenders(modules: Iterable[Path], repo: Path = _REPO) -> list[str]:
    return [
        f"{module.relative_to(repo).as_posix()}: {violation}"
        for module in modules
        for violation in transport_semantics_violations(module.read_text(encoding="utf-8"))
    ]


def test_nt_bnd_06_1_transport_adapters_hold_no_runtime_event_semantics() -> None:
    offenders = transport_offenders(transport_modules())

    assert offenders == []


@pytest.mark.parametrize(
    "source",
    [
        f"from {_EVENT_MODULE} import RuntimeEvent\nRuntimeEvent(tenant_id='t')\n",
        f"from {_EVENT_MODULE} import RuntimeEvent as Event\nEvent(tenant_id='t')\n",
        f"import {_EVENT_MODULE} as events\nevents.RuntimeEvent(tenant_id='t')\n",
        f"from {_EVENT_MODULE} import RuntimeEvent\nRuntimeEvent.model_validate({{}})\n",
        f"from {_EVENT_MODULE} import RuntimeEvent as Event\nEvent.model_construct()\n",
        f"from {_PAYLOAD_PACKAGE}.canonical import TaskLifecyclePayloadV1\n",
        f"from {_PAYLOAD_PACKAGE} import canonical\n",
        "from intergrax.runtime.events import payloads\n",
        f"import {_PAYLOAD_PACKAGE}.canonical\n",
    ],
)
def test_nt_bnd_06_1_refuses_each_semantics_form(source: str) -> None:
    assert transport_semantics_violations(source)


def test_nt_bnd_06_1_permits_identity_and_event_type_hand_off() -> None:
    source = (
        f"from {_EVENT_MODULE} import RuntimeEventType\n"
        "emit(tenant_id='t', event_type=RuntimeEventType.TASK_PROGRESS)\n"
    )

    assert transport_semantics_violations(source) == []


def test_nt_bnd_06_1_missing_scan_root_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        transport_modules(tmp_path)
