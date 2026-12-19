"""Construction ownership gate S9 (PT-G01, EQOA-A3-026): closed world over runtime constructors.

Constructor set: ``RuntimeContext(...)``, ``RuntimeContext.build(...)`` and ``NexusLoop(...)``. Every
call in ``intergrax/``, ``agents/`` and ``applications/`` (tests excluded) must be listed in ``ALLOWED``
with a reason; an unlisted call and a stale entry both fail. Names are resolved through import aliases,
relative imports, module re-exports and plain assignment aliases.

Limit: the gate reads static calls. It does not follow ``getattr``, dynamic imports, subclasses or a
class passed as a value.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_ROOTS = ("intergrax", "agents", "applications")
_EXCLUDED_PARTS = frozenset({"tests", "__pycache__"})

_RUNTIME_CONTEXT_FQN = "intergrax.runtime.execution.agent_runtime_context.RuntimeContext"
_NEXUS_LOOP_FQN = "intergrax.runtime.nexus.nexus_loop.NexusLoop"
_CONSTRUCTORS = {
    _RUNTIME_CONTEXT_FQN: "RuntimeContext",
    f"{_RUNTIME_CONTEXT_FQN}.build": "RuntimeContext.build",
    _NEXUS_LOOP_FQN: "NexusLoop",
}


@dataclass(frozen=True, slots=True)
class Site:
    path: str
    scope: str
    constructor: str


# One entry per call; two calls in one scope need two entries.
ALLOWED: tuple[tuple[Site, str], ...] = (
    (
        Site(
            "applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py",
            "_build_strict_runtime_materializer._materialize",
            "RuntimeContext.build",
        ),
        "Strict external-work host composition root: attaches the host side-effect authorization boundary to the "
        "config before the build; the shared bridge has no pre-build seam for it.",
    ),
    (
        Site(
            "intergrax/applications/_shared/runtime_config_bridge.py",
            "build_runtime_context_from_environment",
            "RuntimeContext.build",
        ),
        "Canonical host composition: builds the context from the application environment profile and forwards the "
        "host governance service.",
    ),
    (
        Site("intergrax/runtime/execution/debug_lab_nexus_loop.py", "build_debug_minimal_nexus_loop", "NexusLoop"),
        "Execution Engine owner zone for the debug and experiment harness; fixed to production_mode=False.",
    ),
    (
        Site("intergrax/runtime/execution/debug_lab_nexus_loop.py", "build_lab_organization_nexus_loop", "NexusLoop"),
        "Execution Engine owner zone for the lab organization worker; fixed to production_mode=False.",
    ),
    (
        Site(
            "intergrax/runtime/execution/environment_orchestration_materialization.py",
            "materialize_host_orchestration_backend",
            "NexusLoop",
        ),
        "The single host orchestration backend materialization of the Execution Engine.",
    ),
    (
        Site(
            "intergrax/runtime/execution/lab_reference_agent_runtime.py",
            "materialize_agent_runtime_context",
            "RuntimeContext.build",
        ),
        "Runtime-owned materialization that lab reference agents delegate to instead of constructing the context.",
    ),
    (
        Site(
            "intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
            "CatalogDeclarativeToolInvoker._runtime_state",
            "RuntimeContext",
        ),
        "Catalog dispatch state: RuntimeContext.build would replace the host-bound tool invoker with a fresh catalog.",
    ),
    (
        Site(
            "intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py",
            "NexusExecutionBoundCatalogToolInvoker._runtime_state",
            "RuntimeContext",
        ),
        "Execution-bound catalog dispatch state: the direct constructor keeps the host-bound tool invoker that "
        "RuntimeContext.build would replace.",
    ),
)


@dataclass(slots=True)
class _Module:
    name: str
    tree: ast.Module
    bindings: dict[str, str] = field(default_factory=dict)
    star_sources: list[str] = field(default_factory=list)


def _module_name(relative_path: str) -> str:
    parts = relative_path.removesuffix(".py").split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _dotted(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        base = _dotted(expr.value)
        return None if base is None else f"{base}.{expr.attr}"
    return None


def _import_base(node: ast.ImportFrom, module: str, is_package: bool) -> str:
    if not node.level:
        return node.module or ""
    package = module.split(".") if is_package else module.split(".")[:-1]
    base = package[: len(package) - (node.level - 1)]
    return ".".join([*base, node.module] if node.module else base)


def _expand(module: _Module, dotted: str) -> str:
    head, _, rest = dotted.partition(".")
    target = module.bindings.get(head, head)
    return f"{target}.{rest}" if rest else target


def _load(relative_path: str, source: str) -> _Module:
    module = _Module(_module_name(relative_path), ast.parse(source, filename=relative_path))
    is_package = relative_path.endswith("__init__.py")
    for node in module.tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            module.bindings[node.name] = f"{module.name}.{node.name}"
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    module.bindings[alias.asname] = alias.name
                else:
                    head = alias.name.split(".")[0]
                    module.bindings[head] = head
        elif isinstance(node, ast.ImportFrom):
            base = _import_base(node, module.name, is_package)
            for alias in node.names:
                if alias.name == "*":
                    module.star_sources.append(base)
                else:
                    module.bindings[alias.asname or alias.name] = f"{base}.{alias.name}"
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        dotted = _dotted(value)
        if dotted is None:
            continue
        resolved = _expand(module, dotted)
        for target in targets:
            if isinstance(target, ast.Name) and resolved != target.id:
                module.bindings[target.id] = resolved
    return module


def _canonical(dotted: str, modules: Mapping[str, _Module], seen: frozenset[str] = frozenset()) -> str:
    """Follow re-export chains until ``dotted`` names the definition."""
    if dotted in _CONSTRUCTORS or dotted in seen:
        return dotted
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module = modules.get(".".join(parts[:cut]))
        if module is None:
            continue
        head, rest = parts[cut], parts[cut + 1 :]
        targets = [module.bindings[head]] if head in module.bindings else [f"{s}.{head}" for s in module.star_sources]
        for target in targets:
            resolved = _canonical(".".join([target, *rest]), modules, seen | {dotted})
            if resolved in _CONSTRUCTORS:
                return resolved
        return dotted
    return dotted


def _calls(node: ast.AST, scope: tuple[str, ...] = ()) -> list[tuple[str, ast.Call]]:
    found: list[tuple[str, ast.Call]] = []
    for child in ast.iter_child_nodes(node):
        inner = scope
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            inner = (*scope, child.name)
        elif isinstance(child, ast.Call):
            found.append((".".join(scope) or "<module>", child))
        found.extend(_calls(child, inner))
    return found


def scan_construction_sites(sources: Mapping[str, str]) -> list[Site]:
    """Return every constructor call in ``sources`` (repository-relative path to source)."""
    loaded = {path: _load(path, source) for path, source in sorted(sources.items())}
    modules = {module.name: module for module in loaded.values()}
    sites: list[Site] = []
    for path, module in loaded.items():
        for scope, call in _calls(module.tree):
            dotted = _dotted(call.func)
            if dotted is None:
                continue
            head, _, rest = dotted.partition(".")
            if head in module.bindings:
                full = _expand(module, dotted)
            elif module.star_sources:
                full = f"{module.name}.{head}.{rest}" if rest else f"{module.name}.{head}"
            else:
                full = dotted
            constructor = _CONSTRUCTORS.get(_canonical(full, modules))
            if constructor is not None:
                sites.append(Site(path, scope, constructor))
    return sites


def ownership_findings(sites: list[Site], allowed: tuple[tuple[Site, str], ...]) -> list[str]:
    found = Counter(sites)
    listed = Counter(site for site, _ in allowed)
    findings = [f"unlisted: {s.path} [{s.scope}] {s.constructor}" for s in (found - listed).elements()]
    findings += [f"stale: {s.path} [{s.scope}] {s.constructor}" for s in (listed - found).elements()]
    findings += [f"missing reason: {s.path} [{s.scope}] {s.constructor}" for s, why in allowed if not why.strip()]
    return sorted(findings)


def _product_sources() -> dict[str, str]:
    sources: dict[str, str] = {}
    for root in _ROOTS:
        for path in (_REPO / root).rglob("*.py"):
            relative = path.relative_to(_REPO)
            if not _EXCLUDED_PARTS.intersection(relative.parts):
                sources[relative.as_posix()] = path.read_text(encoding="utf-8-sig")
    return sources


def test_construction_ownership_is_closed_world() -> None:
    findings = ownership_findings(scan_construction_sites(_product_sources()), ALLOWED)
    assert findings == [], "\n".join(findings)


_REEXPORT_PATH = "intergrax/runtime/nexus/engine/runtime_context.py"


def _seeded(path: str, source: str) -> list[Site]:
    sources = {_REEXPORT_PATH: (_REPO / _REEXPORT_PATH).read_text(encoding="utf-8"), path: source}
    return scan_construction_sites(sources)


_IMPORT_FORMS = {
    "from-canonical": (
        "from intergrax.runtime.execution.agent_runtime_context import RuntimeContext\n",
        "RuntimeContext",
    ),
    "from-alias": ("from intergrax.runtime.execution.agent_runtime_context import RuntimeContext as RC\n", "RC"),
    "module-alias": ("import intergrax.runtime.execution.agent_runtime_context as arc\n", "arc.RuntimeContext"),
    "from-package": (
        "from intergrax.runtime.execution import agent_runtime_context\n",
        "agent_runtime_context.RuntimeContext",
    ),
    "qualified": (
        "import intergrax.runtime.execution.agent_runtime_context\n",
        "intergrax.runtime.execution.agent_runtime_context.RuntimeContext",
    ),
    "re-export": ("from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext as RC\n", "RC"),
    "re-export-module": ("from intergrax.runtime.nexus.engine import runtime_context as rc\n", "rc.RuntimeContext"),
    "star": ("from intergrax.runtime.nexus.engine.runtime_context import *\n", "RuntimeContext"),
    "assignment": (
        "from intergrax.runtime.execution.agent_runtime_context import RuntimeContext\nAlias = RuntimeContext\n",
        "Alias",
    ),
}


@pytest.mark.parametrize("root", _ROOTS)
@pytest.mark.parametrize("form", sorted(_IMPORT_FORMS))
def test_seeded_rogue_runtime_context_is_reported(root: str, form: str) -> None:
    header, name = _IMPORT_FORMS[form]
    path = f"{root}/rogue/module.py"
    sites = _seeded(path, f"{header}def rogue():\n    {name}(config=1)\n    {name}.build(config=1)\n")

    assert sites == [Site(path, "rogue", "RuntimeContext"), Site(path, "rogue", "RuntimeContext.build")]
    assert len(ownership_findings(sites, ())) == 2


@pytest.mark.parametrize("root", _ROOTS)
@pytest.mark.parametrize(
    ("header", "name"),
    [
        ("from intergrax.runtime.nexus.nexus_loop import NexusLoop\n", "NexusLoop"),
        ("from intergrax.runtime.nexus.nexus_loop import NexusLoop as Loop\n", "Loop"),
        ("import intergrax.runtime.nexus.nexus_loop as nl\n", "nl.NexusLoop"),
        ("from intergrax.runtime.nexus import nexus_loop\n", "nexus_loop.NexusLoop"),
    ],
)
def test_seeded_rogue_nexus_loop_is_reported(root: str, header: str, name: str) -> None:
    path = f"{root}/rogue/module.py"

    sites = _seeded(path, f"{header}class Rogue:\n    def run(self):\n        return {name}()\n")

    assert sites == [Site(path, "Rogue.run", "NexusLoop")]


def test_seeded_relative_re_export_is_reported() -> None:
    sources = {
        "agents/rogue/__init__.py": "from intergrax.runtime.nexus.nexus_loop import NexusLoop\n",
        "agents/rogue/module.py": "from . import NexusLoop as Loop\nLoop()\n",
    }

    assert scan_construction_sites(sources) == [Site("agents/rogue/module.py", "<module>", "NexusLoop")]


def test_annotations_and_unrelated_classes_are_not_reported() -> None:
    source = (
        "from intergrax.runtime.execution.agent_runtime_context import RuntimeContext\n"
        "def ok(ctx: RuntimeContext, registry):\n"
        "    return registry.build()\n"
    )
    unrelated = "class NexusLoop:\n    pass\nNexusLoop()\n"

    assert _seeded("agents/ok/module.py", source) == []
    assert _seeded("agents/ok/other.py", unrelated) == []


def test_stale_entry_extra_call_and_empty_reason_fail() -> None:
    site = Site("intergrax/a.py", "build", "NexusLoop")

    assert ownership_findings([], ((site, "reason"),)) == ["stale: intergrax/a.py [build] NexusLoop"]
    assert ownership_findings([site, site], ((site, "reason"),)) == ["unlisted: intergrax/a.py [build] NexusLoop"]
    assert ownership_findings([site], ((site, " "),)) == ["missing reason: intergrax/a.py [build] NexusLoop"]
