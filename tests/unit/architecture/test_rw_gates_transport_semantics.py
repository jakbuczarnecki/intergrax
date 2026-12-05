# © Artur Czarnecki. All rights reserved.

"""NT-BND-06-1 — transport adapters do not construct or interpret runtime events.

Limit: attribute reads on an unannotated value that never names the type are not detected.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator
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
_GOVERNED = ("intergrax.runtime.events", "intergrax.contracts.runtime_event")
_PERMITTED = frozenset(
    {
        ("intergrax.runtime.events.runtime_event", "RuntimeEventType"),
        ("intergrax.runtime.events.event_bus", "RuntimeEventBus"),
        ("intergrax.runtime.events.queue_lifecycle", "record_queue_lifecycle_event"),
    }
)
_EVENT_CLASS = "RuntimeEvent"
_EVENT_WORD = re.compile(rf"\b{_EVENT_CLASS}\b")
_ALTERNATE_CONSTRUCTORS = ("model_construct", "model_validate", "model_validate_json")
_DYNAMIC_IMPORTS = ("import_module", "__import__")
_SYNTHETIC_PACKAGE = "intergrax.queueing.providers"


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


def _is_governed(name: str) -> bool:
    return any(name == root or name.startswith(f"{root}.") for root in _GOVERNED)


def _absolute(module: str, level: int, package: str) -> str:
    if level == 0:
        return module
    parts = package.split(".")
    base = parts[: len(parts) - (level - 1)]
    return ".".join([*base, module] if module else base)


def _import_violations(tree: ast.Module, package: str) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_governed(alias.name):
                    yield f"line {node.lineno}: imports {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            module = _absolute(node.module or "", node.level, package)
            for alias in node.names:
                target = f"{module}.{alias.name}"
                if (_is_governed(module) or _is_governed(target)) and (module, alias.name) not in _PERMITTED:
                    yield f"line {node.lineno}: imports {target}"


def _dynamic_import_violations(tree: ast.Module, package: str) -> Iterator[str]:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _dotted(node.func).rpartition(".")[2] not in _DYNAMIC_IMPORTS:
            continue
        arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
        texts = [item.value for item in arguments if isinstance(item, ast.Constant) and isinstance(item.value, str)]
        if not texts:
            continue
        name = texts[0]
        if name.startswith("."):
            anchor = texts[1] if len(texts) > 1 else package
            name = _absolute(name.lstrip("."), len(name) - len(name.lstrip(".")), anchor)
        if _is_governed(name):
            yield f"line {node.lineno}: imports {name} dynamically"


def _annotations(tree: ast.Module) -> Iterator[ast.expr]:
    for node in ast.walk(tree):
        if isinstance(node, ast.arg | ast.AnnAssign) and node.annotation is not None:
            yield node.annotation
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.returns is not None:
            yield node.returns


def _names_event(annotation: ast.expr) -> bool:
    for node in ast.walk(annotation):
        if isinstance(node, ast.Name) and node.id == _EVENT_CLASS:
            return True
        if isinstance(node, ast.Attribute) and node.attr == _EVENT_CLASS:
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _EVENT_WORD.search(node.value):
            return True
    return False


def _construction_violations(tree: ast.Module) -> Iterator[str]:
    aliases = {_EVENT_CLASS}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            aliases.update(alias.asname for alias in node.names if alias.name == _EVENT_CLASS and alias.asname)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = _dotted(node.func)
        owner, _, method = target.rpartition(".")
        if method in _ALTERNATE_CONSTRUCTORS:
            target = owner
        if target.rpartition(".")[2] in aliases:
            yield f"line {node.lineno}: constructs {_EVENT_CLASS}"


def transport_semantics_violations(source: str, package: str = _SYNTHETIC_PACKAGE) -> list[str]:
    """Runtime-event imports, annotations and constructions that a transport module must not hold."""
    tree = ast.parse(source)
    return [
        *_import_violations(tree, package),
        *_dynamic_import_violations(tree, package),
        *(f"line {item.lineno}: annotates {_EVENT_CLASS}" for item in _annotations(tree) if _names_event(item)),
        *_construction_violations(tree),
    ]


def transport_offenders(modules: Iterable[Path], repo: Path = _REPO) -> list[str]:
    return [
        f"{module.relative_to(repo).as_posix()}: {violation}"
        for module in modules
        for violation in transport_semantics_violations(
            module.read_text(encoding="utf-8"),
            ".".join(module.relative_to(repo).parent.parts),
        )
    ]


def test_nt_bnd_06_1_transport_adapters_hold_no_runtime_event_semantics() -> None:
    offenders = transport_offenders(transport_modules())

    assert offenders == []


_CLASS_MODULE = "intergrax.runtime.events.runtime_event"


@pytest.mark.parametrize(
    "source",
    [
        f"from {_CLASS_MODULE} import RuntimeEvent\n",
        "from intergrax.runtime.events import RuntimeEventBus\n",
        "from intergrax.runtime.events.event_catalog import phase_for_event\n",
        "from intergrax.runtime.events.payloads.canonical import TaskLifecyclePayloadV1\n",
        "from intergrax.runtime.events.payloads.registry import validate_payload\n",
        "from intergrax.contracts.runtime_event import RuntimeEventEnvelope\n",
        "import intergrax.runtime.events.payloads\n",
        "import intergrax.runtime.events.runtime_event as runtime_event\n",
        "from intergrax.runtime import events\n",
        "from intergrax.runtime.events import payloads\n",
        "from intergrax.contracts import runtime_event\n",
        "from intergrax.runtime.events.runtime_event import *\n",
        "from ...runtime.events import payloads\n",
        "from ...contracts.runtime_event import RuntimeEventEnvelope\n",
        "import_module('intergrax.runtime.events.payloads')\n",
        "importlib.import_module(name='intergrax.contracts.runtime_event')\n",
        "__import__('intergrax.runtime.events')\n",
        "import_module('.events', 'intergrax.runtime')\n",
        "def forward(event: RuntimeEvent) -> None: ...\n",
        "def forward(*events: 'RuntimeEvent') -> None: ...\n",
        "def build() -> 'list[RuntimeEvent]': ...\n",
        "pending: module.RuntimeEvent | None = None\n",
        "RuntimeEvent(tenant_id='t')\n",
        f"from {_CLASS_MODULE} import RuntimeEvent as Event\nEvent(tenant_id='t')\n",
        "module.RuntimeEvent(tenant_id='t')\n",
        "RuntimeEvent.model_validate({})\n",
        "module.RuntimeEvent.model_validate_json('{}')\n",
        f"from {_CLASS_MODULE} import RuntimeEvent as Event\nEvent.model_construct()\n",
    ],
)
def test_nt_bnd_06_1_refuses_each_semantics_form(source: str) -> None:
    assert transport_semantics_violations(source)


def test_nt_bnd_06_1_permits_the_three_hand_off_bindings() -> None:
    source = (
        f"from {_CLASS_MODULE} import RuntimeEventType\n"
        "from intergrax.runtime.events.event_bus import RuntimeEventBus\n"
        "from intergrax.runtime.events.queue_lifecycle import record_queue_lifecycle_event\n"
        "def emit(bus: RuntimeEventBus, event_type: RuntimeEventType) -> None:\n"
        "    record_queue_lifecycle_event(bus, tenant_id='t', event_type=event_type)\n"
    )

    assert transport_semantics_violations(source) == []


def test_nt_bnd_06_1_missing_scan_root_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        transport_modules(tmp_path)
