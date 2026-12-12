# © Artur Czarnecki. All rights reserved.

"""NT-BND-06 — transport adapters accept typed payloads and own no runtime event semantics.

The transport inventory is computed from three rules (PLAN_T-IGX-043-J section 12.2), so a new adapter is read
without a list edit. Limits, stated and not claimed: attribute reads on an unannotated value that never names the
type, a persistence handle reached without a ``RuntimeEventPersistence`` annotation or through an alias, computed
dynamic imports, and routes registered without a decorator are not detected.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest
from tests.unit.architecture.rw_gates_scan_files import keep_scanned, rglob_py

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_PRODUCT_ROOTS = ("intergrax", "applications", "agents")
_SCAN_ROOTS = (
    "intergrax/queueing",
    "intergrax/hosting",
    "intergrax/integrations/providers/message_bus",
)
_SHARED_ROOT = "intergrax/applications/_shared"
_SHARED_PATTERNS = ("mcp_*.py", "fastapi_*.py", "*_http_*.py")
_RULE2_ROOTS = ("intergrax/fastapi_core",)
_RULE2_GLOBS = ("applications/*/serving", "applications/*/hosting")
_FRAMEWORKS = (
    "fastapi",
    "starlette",
    "sse_starlette",
    "aiohttp",
    "flask",
    "django",
    "tornado",
    "websockets",
    "uvicorn",
    "http.server",
    "socketserver",
    "mcp",
    "fastmcp",
    "grpc",
    "celery",
    "aio_pika",
    "pika",
    "kafka",
    "aiokafka",
    "nats",
    "azure.servicebus",
)
_GOVERNED = ("intergrax.runtime.events", "intergrax.contracts.runtime_event")
_PERMITTED = frozenset(
    {
        ("intergrax.runtime.events.runtime_event", "RuntimeEventType"),
        ("intergrax.runtime.events.event_bus", "RuntimeEventBus"),
        ("intergrax.runtime.events.queue_lifecycle", "record_queue_lifecycle_event"),
        ("intergrax.runtime.events.persistence_contract", "RuntimeEventPersistence"),
        ("intergrax.runtime.events.transport_read", "RuntimeEventView"),
        ("intergrax.runtime.events.transport_read", "read_task_runtime_event_views"),
        ("intergrax.runtime.events.tool_event_summary", "RUNTIME_EVENT_SUMMARY_KEY"),
        ("intergrax.runtime.events.tool_event_summary", "read_tool_event_summary"),
    }
)
_EVENT_CLASS = "RuntimeEvent"
_EVENT_WORD = re.compile(rf"\b{_EVENT_CLASS}\b")
_HANDLE_CLASS = "RuntimeEventPersistence"
_HANDLE_WORD = re.compile(rf"\b{_HANDLE_CLASS}\b")
_ALTERNATE_CONSTRUCTORS = ("model_construct", "model_validate", "model_validate_json")
_DYNAMIC_IMPORTS = ("import_module", "__import__")
_SYNTHETIC_PACKAGE = "intergrax.queueing.providers"
_HANDLER_DECORATORS = frozenset(
    {
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "head",
        "options",
        "trace",
        "api_route",
        "route",
        "websocket",
        "tool",
        "resource",
    }
)
_UNTYPED_PAYLOADS = frozenset({"dict", "Any", "object", "Mapping"})


def _is_test_module(path: Path, repo: Path) -> bool:
    parts = path.relative_to(repo).parts
    name = parts[-1]
    return "tests" in parts[:-1] or name == "conftest.py" or name.startswith("test_") or name.endswith("_test.py")


def _product_modules(repo: Path) -> list[Path]:
    modules: list[Path] = []
    for name in _PRODUCT_ROOTS:
        root = repo / name
        if not root.is_dir():
            raise FileNotFoundError(f"transport scan root missing: {name}")
        modules.extend(path for path in rglob_py(root, repo) if not _is_test_module(path, repo))
    return modules


def _rule1(repo: Path) -> set[Path]:
    modules: set[Path] = set()
    application_mcp = sorted(path for path in repo.glob("applications/*/mcp") if path.is_dir())
    if not application_mcp:
        raise FileNotFoundError("transport scan root missing: applications/*/mcp")
    for root in (*(repo / name for name in _SCAN_ROOTS), *application_mcp):
        if not root.is_dir():
            raise FileNotFoundError(f"transport scan root missing: {root}")
        modules.update(rglob_py(root, repo))
    for pattern in _SHARED_PATTERNS:
        matched = keep_scanned((repo / _SHARED_ROOT).glob(pattern), repo)
        if not matched:
            raise FileNotFoundError(f"transport scan pattern matched nothing: {_SHARED_ROOT}/{pattern}")
        modules.update(matched)
    return {path for path in modules if not _is_test_module(path, repo)}


def _rule2(repo: Path) -> set[Path]:
    roots = [repo / name for name in _RULE2_ROOTS]
    for pattern in _RULE2_GLOBS:
        matched = sorted(path for path in repo.glob(pattern) if path.is_dir())
        if not matched:
            raise FileNotFoundError(f"transport scan root missing: {pattern}")
        roots.extend(matched)
    modules: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"transport scan root missing: {root}")
        modules.update(path for path in rglob_py(root, repo) if not _is_test_module(path, repo))
    return modules


def _is_framework(name: str) -> bool:
    return any(name == framework or name.startswith(f"{framework}.") for framework in _FRAMEWORKS)


def _literal_arguments(call: ast.Call) -> list[str]:
    arguments = [*call.args, *(keyword.value for keyword in call.keywords)]
    return [item.value for item in arguments if isinstance(item, ast.Constant) and isinstance(item.value, str)]


def imports_framework(source: str) -> bool:
    """Rule 3: a static or literal dynamic import of a server or broker framework."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(_is_framework(alias.name) for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if _is_framework(node.module) or any(_is_framework(f"{node.module}.{alias.name}") for alias in node.names):
                return True
        if isinstance(node, ast.Call) and _dotted(node.func).rpartition(".")[2] in _DYNAMIC_IMPORTS:
            texts = _literal_arguments(node)
            if texts and _is_framework(texts[0]):
                return True
    return False


def _rule3(repo: Path) -> set[Path]:
    return {path for path in _product_modules(repo) if imports_framework(path.read_text(encoding="utf-8"))}


def transport_inventory(repo: Path = _REPO) -> dict[str, set[Path]]:
    """Modules selected by each rule of section 12.2; a missing root, pattern or empty rule is an error."""
    inventory = {"rule1": _rule1(repo), "rule2": _rule2(repo), "rule3": _rule3(repo)}
    for rule, modules in inventory.items():
        if not modules:
            raise FileNotFoundError(f"transport inventory {rule} matched nothing")
    return inventory


def transport_modules(repo: Path = _REPO) -> list[Path]:
    """Every transport module in scope (union of the three rules)."""
    return sorted(set().union(*transport_inventory(repo).values()))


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
        texts = _literal_arguments(node)
        if not texts:
            continue
        name = texts[0]
        if name.startswith("."):
            anchor = texts[1] if len(texts) > 1 else package
            name = _absolute(name.lstrip("."), len(name) - len(name.lstrip(".")), anchor)
        if _is_governed(name):
            yield f"line {node.lineno}: imports {name} dynamically"


def _annotations(tree: ast.AST) -> Iterator[ast.expr]:
    for node in ast.walk(tree):
        if isinstance(node, ast.arg | ast.AnnAssign) and node.annotation is not None:
            yield node.annotation
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.returns is not None:
            yield node.returns


def _names_class(annotation: ast.expr, name: str, word: re.Pattern[str]) -> bool:
    for node in ast.walk(annotation):
        if isinstance(node, ast.Name) and node.id == name:
            return True
        if isinstance(node, ast.Attribute) and node.attr == name:
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and word.search(node.value):
            return True
    return False


def _names_event(annotation: ast.expr) -> bool:
    return _names_class(annotation, _EVENT_CLASS, _EVENT_WORD)


def _names_handle(annotation: ast.expr) -> bool:
    return _names_class(annotation, _HANDLE_CLASS, _HANDLE_WORD)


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


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """Nodes of ``scope`` that do not belong to a nested function, lambda or class."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, _SCOPES):
            pending.extend(ast.iter_child_nodes(node))


def _parameters(function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> list[ast.arg]:
    arguments = function.args
    extras = [item for item in (arguments.vararg, arguments.kwarg) if item is not None]
    return [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *extras]


def _scope_handle_names(
    function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    inherited: set[str],
) -> set[str]:
    """Handle names visible in ``function``: closure names not shadowed by a parameter, plus its own handles."""
    names = set(inherited)
    for parameter in _parameters(function):
        names.discard(parameter.arg)
        if parameter.annotation is not None and _names_handle(parameter.annotation):
            names.add(parameter.arg)
    for node in _own_nodes(function):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and _names_handle(node.annotation):
            names.add(node.target.id)
    return names


def _handle_fields(cls: ast.ClassDef) -> set[str]:
    """Class fields and ``self`` fields annotated ``RuntimeEventPersistence``."""
    fields: set[str] = set()
    for node in ast.walk(cls):
        if not isinstance(node, ast.AnnAssign) or not _names_handle(node.annotation):
            continue
        if isinstance(node.target, ast.Name) and node in cls.body:
            fields.add(node.target.id)
        elif isinstance(node.target, ast.Attribute) and _dotted(node.target.value) == "self":
            fields.add(node.target.attr)
    return fields


def _uses_handle(value: ast.expr, names: set[str], fields: set[str]) -> bool:
    if isinstance(value, ast.Name):
        return value.id in names
    return isinstance(value, ast.Attribute) and _dotted(value.value) == "self" and value.attr in fields


def _handle_use_lines(scope: ast.AST, names: set[str], fields: set[str]) -> Iterator[int]:
    """Attribute access or ``getattr`` on a handle in ``scope``; nested scopes inherit the visible handles."""
    for node in _own_nodes(scope):
        if isinstance(node, ast.Attribute) and _uses_handle(node.value, names, fields):
            yield node.lineno
        elif (
            isinstance(node, ast.Call)
            and _dotted(node.func) == "getattr"
            and node.args
            and _uses_handle(node.args[0], names, fields)
        ):
            yield node.lineno
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            yield from _handle_use_lines(node, _scope_handle_names(node, names), fields)
        elif isinstance(node, ast.ClassDef):
            yield from _handle_use_lines(node, names, _handle_fields(node))


def _handle_use_violations(tree: ast.Module) -> Iterator[str]:
    module_names = {
        node.target.id
        for node in tree.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and _names_handle(node.annotation)
    }
    for lineno in sorted(set(_handle_use_lines(tree, module_names, set()))):
        yield f"line {lineno}: uses a {_HANDLE_CLASS} handle"


def transport_semantics_violations(source: str, package: str = _SYNTHETIC_PACKAGE) -> list[str]:
    """Runtime-event imports, annotations, constructions and handle uses that a transport module must not hold."""
    tree = ast.parse(source)
    return [
        *_import_violations(tree, package),
        *_dynamic_import_violations(tree, package),
        *(f"line {item.lineno}: annotates {_EVENT_CLASS}" for item in _annotations(tree) if _names_event(item)),
        *_construction_violations(tree),
        *_handle_use_violations(tree),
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

    assert offenders == [], "transport modules holding runtime event semantics:\n" + "\n".join(offenders)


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
        "from intergrax.runtime.events.transport_read import _view_from_event\n",
        "from intergrax.runtime.events.tool_event_summary import build_runtime_event_summary\n",
        "from intergrax.runtime.events.tool_event_summary import collect_runtime_events\n",
        "from intergrax.runtime.events.persistence_contract import RuntimeEventPersistenceIntegrityError\n",
        "import intergrax.runtime.events.persistence_contract as persistence_contract\n",
    ],
)
def test_nt_bnd_06_1_refuses_each_semantics_form(source: str) -> None:
    assert transport_semantics_violations(source)


@pytest.mark.parametrize(
    "source",
    [
        "def read(store: RuntimeEventPersistence) -> None:\n    store.list_for_task('t', tenant_id='x')\n",
        "def read(store: 'RuntimeEventPersistence') -> None:\n    store.list_for_run('t', tenant_id='x')\n",
        "def read(store: RuntimeEventPersistence | None) -> object:\n    return store.list_for_task\n",
        "def read(store: 'RuntimeEventPersistence | None') -> object:\n    return store.list_for_task\n",
        "def read(store: Optional[RuntimeEventPersistence]) -> object:\n    return store.list_for_task\n",
        "def read(store: module.RuntimeEventPersistence) -> object:\n    return store.list_for_task\n",
        "def read(store: RuntimeEventPersistence) -> object:\n    return getattr(store, 'list_for_task')\n",
        "def read(factory) -> None:\n    store: RuntimeEventPersistence = factory()\n    store.append(1)\n",
        "async def read(store: RuntimeEventPersistence) -> None:\n    await store.list_for_task('t')\n",
        "def outer(store: RuntimeEventPersistence):\n"
        "    def inner():\n"
        "        return store.list_for_task('t')\n"
        "    return inner\n",
        "store: RuntimeEventPersistence = make()\nstore.list_for_task('t')\n",
        "class Service:\n"
        "    def __init__(self, store: RuntimeEventPersistence) -> None:\n"
        "        self._store: RuntimeEventPersistence = store\n"
        "    def read(self) -> object:\n"
        "        return self._store.list_for_task('t')\n",
        "class Service:\n"
        "    store: RuntimeEventPersistence | None = None\n"
        "    def read(self) -> object:\n"
        "        return getattr(self.store, 'list_for_run')\n",
    ],
)
def test_nt_bnd_06_1_refuses_runtime_event_handle_use(source: str) -> None:
    assert any("handle" in item for item in transport_semantics_violations(source))


def test_nt_bnd_06_1_permits_the_three_hand_off_bindings() -> None:
    source = (
        f"from {_CLASS_MODULE} import RuntimeEventType\n"
        "from intergrax.runtime.events.event_bus import RuntimeEventBus\n"
        "from intergrax.runtime.events.queue_lifecycle import record_queue_lifecycle_event\n"
        "from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence\n"
        "from intergrax.runtime.events.transport_read import RuntimeEventView, read_task_runtime_event_views\n"
        "from intergrax.runtime.events.tool_event_summary import (\n"
        "    RUNTIME_EVENT_SUMMARY_KEY,\n"
        "    read_tool_event_summary,\n"
        ")\n"
        "def emit(bus: RuntimeEventBus, event_type: RuntimeEventType) -> None:\n"
        "    record_queue_lifecycle_event(bus, tenant_id='t', event_type=event_type)\n"
        "def views(store: RuntimeEventPersistence | None) -> list[RuntimeEventView]:\n"
        "    if store is None:\n"
        "        return []\n"
        "    return list(read_task_runtime_event_views(store, task_id='t', tenant_id='x', limit=5))\n"
        "def summary(store: RuntimeEventPersistence | None, metadata: dict[str, object]) -> None:\n"
        "    metadata[RUNTIME_EVENT_SUMMARY_KEY] = read_tool_event_summary(\n"
        "        store, task_id='t', run_id='r', candidate_run_ids={'t'}, tenant_id='x'\n"
        "    )\n"
        "class Holder:\n"
        "    def __init__(self, store: RuntimeEventPersistence | None) -> None:\n"
        "        self._store: RuntimeEventPersistence | None = store\n"
        "    def forward(self) -> RuntimeEventPersistence | None:\n"
        "        return self._store\n"
        "def routes(store: RuntimeEventPersistence | None) -> object:\n"
        "    def events(store: RuntimeEventPersistence | None = None) -> object:\n"
        "        return store\n"
        "    def experiments(store: ExperimentStore) -> object:\n"
        "        return store.list_experiments()\n"
        "    return events, experiments\n"
    )

    assert transport_semantics_violations(source) == []


def test_nt_bnd_06_1_missing_scan_root_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        transport_modules(tmp_path)


def _write(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _synthetic_repository(root: Path) -> dict[str, Path]:
    rule1 = {
        "queue": _write(root / "intergrax/queueing/adapter.py"),
        "hosting": _write(root / "intergrax/hosting/host.py"),
        "bus": _write(root / "intergrax/integrations/providers/message_bus/bus.py"),
        "app_mcp": _write(root / "applications/demo/mcp/server.py"),
        "shared_mcp": _write(root / f"{_SHARED_ROOT}/mcp_surface.py"),
        "shared_fastapi": _write(root / f"{_SHARED_ROOT}/fastapi_surface.py"),
        "shared_http": _write(root / f"{_SHARED_ROOT}/demo_http_client.py"),
    }
    rule2 = {
        "fastapi_core": _write(root / "intergrax/fastapi_core/app_factory.py"),
        "serving": _write(root / "applications/demo/serving/router.py"),
        "app_hosting": _write(root / "applications/demo/hosting/host.py"),
    }
    rule3 = {
        "static": _write(root / "intergrax/debug/router.py", "from fastapi import APIRouter\n"),
        "submodule": _write(root / "agents/demo/server.py", "from http import server\n"),
        "dynamic": _write(root / "intergrax/brokers/consumer.py", "import_module('aio_pika')\n"),
    }
    _write(root / "intergrax/debug/store.py", "import sqlite3\n")
    _write(root / "applications/demo/serving/tests/test_router.py", "from fastapi import APIRouter\n")
    return {**rule1, **rule2, **rule3}


def test_nt_bnd_06_2_inventory_reads_every_adapter_rule(tmp_path: Path) -> None:
    expected = _synthetic_repository(tmp_path)

    inventory = transport_inventory(tmp_path)
    selected = set(transport_modules(tmp_path))

    assert inventory["rule3"] == {expected["static"], expected["submodule"], expected["dynamic"]}
    assert {expected["fastapi_core"], expected["serving"], expected["app_hosting"]} == inventory["rule2"]
    assert selected == set(expected.values())
    assert tmp_path / "intergrax/debug/store.py" not in selected

    for name in ("static", "submodule", "dynamic"):
        expected[name].write_text("import json\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="rule3"):
        transport_inventory(tmp_path)


def test_nt_bnd_06_2_missing_rule_root_fails(tmp_path: Path) -> None:
    _synthetic_repository(tmp_path)
    (tmp_path / "applications/demo/hosting/host.py").unlink()
    (tmp_path / "applications/demo/hosting").rmdir()

    with pytest.raises(FileNotFoundError, match="hosting"):
        transport_inventory(tmp_path)


def test_nt_bnd_06_2_repository_rules_each_select_modules() -> None:
    inventory = transport_inventory()

    assert all(inventory.values())


def _is_handler(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in function.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute) and target.attr in _HANDLER_DECORATORS:
            return True
    return False


def _is_depends(default: ast.expr | None) -> bool:
    return isinstance(default, ast.Call) and _dotted(default.func).rpartition(".")[2] == "Depends"


def _untyped(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return True
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        return annotation.value.strip().rpartition(".")[2] in _UNTYPED_PAYLOADS
    return _dotted(annotation).rpartition(".")[2] in _UNTYPED_PAYLOADS


def _handler_parameters(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterator[tuple[ast.arg, ast.expr | None]]:
    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(arguments.defaults))
    defaults.extend(arguments.defaults)
    yield from zip(positional, defaults, strict=True)
    yield from zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
    for extra in (arguments.vararg, arguments.kwarg):
        if extra is not None:
            yield extra, None


def untyped_handler_payloads(source: str) -> tuple[int, list[str]]:
    """(decorated handlers, parameters with no typed payload annotation and no ``Depends`` default)."""
    handlers = 0
    findings: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) or not _is_handler(node):
            continue
        handlers += 1
        for parameter, default in _handler_parameters(node):
            if parameter.arg in {"self", "cls"} or _is_depends(default):
                continue
            if _untyped(parameter.annotation):
                findings.append(f"line {parameter.lineno}: {node.name}({parameter.arg}) has no typed payload")
    return handlers, findings


def test_nt_bnd_06_3_route_handlers_declare_typed_payloads() -> None:
    handlers = 0
    findings: list[str] = []
    for module in transport_modules():
        count, found = untyped_handler_payloads(module.read_text(encoding="utf-8"))
        handlers += count
        findings.extend(f"{module.relative_to(_REPO).as_posix()}: {item}" for item in found)

    assert handlers > 0
    assert findings == []


@pytest.mark.parametrize(
    "source",
    [
        "@router.post('/x')\ndef handle(body):\n    return body\n",
        "@router.post('/x')\ndef handle(body: dict):\n    return body\n",
        "@router.post('/x')\nasync def handle(body: Any):\n    return body\n",
        "@app.get('/x')\ndef handle(body: typing.Any = None):\n    return body\n",
        "@router.api_route('/x')\ndef handle(body: object):\n    return body\n",
        "@server.tool()\nasync def handle(arguments: Mapping):\n    return arguments\n",
        "@server.resource('r://x')\ndef handle(*, uri: 'dict'):\n    return uri\n",
        "@mcp.tool\ndef handle(**kwargs):\n    return kwargs\n",
    ],
)
def test_nt_bnd_06_3_refuses_untyped_handler_payload(source: str) -> None:
    handlers, findings = untyped_handler_payloads(source)

    assert handlers == 1
    assert findings


def test_nt_bnd_06_3_permits_typed_and_injected_parameters() -> None:
    source = (
        "@router.post('/x')\n"
        "def handle(\n"
        "    body: RequestModel,\n"
        "    tenant: str = Depends(scope),\n"
        "    store=Depends(get_store),\n"
        "    options: dict[str, int] | None = None,\n"
        "    principal: Annotated[Principal, Depends(auth)] = None,\n"
        ") -> None: ...\n"
        "def helper(body):\n"
        "    return body\n"
    )

    assert untyped_handler_payloads(source) == (1, [])
