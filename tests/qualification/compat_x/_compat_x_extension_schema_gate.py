# © Artur Czarnecki. All rights reserved.

"""Static discovery and exact pin of runtime event payload registrations (ECS-S2-01-GATE-R1).

The COMPAT-X inventory measures the payload registry in a defined state (see
``_compat_x_clean_registry_state``); this gate covers what that state leaves out: the schemas that
register themselves outside the canonical bootstrap. Discovery is static (AST) over the product
tree, independent of import order and of the process-global registry.

Registration sites recognised
  * ``register_payload_schema(<Class>, extension=True)``: direct, extension registry;
  * ``register_payload_schema(<Class>)`` outside ``bootstrap_canonical_payload_registry``: direct,
    canonical registry (listed so a late canonical registration is not invisible);
  * ``register_extension_runtime_payload(<Class>, ...)`` and
    ``PayloadSchemaRegistry.register_runtime_extension(<Class>, ...)``: the dynamic route.

The dynamic route (``extension_sdk.py:register_extension_runtime_payload`` passes a parameter to
``register_payload_schema``) is named in ``DYNAMIC_ROUTES``; its callers are resolved to the class
they pass. A registration whose class, schema id, version or ``extension`` flag cannot be resolved
statically, a call through an unnamed parameter, and any touch of the registry dicts outside
``payload_registry.py`` are reported as ``problems`` and fail the gate.
"""

from __future__ import annotations

import ast
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
PRODUCT_ROOTS: Final[tuple[str, ...]] = ("intergrax", "agents", "applications")
_IMPORT_BASES: Final[tuple[str, ...]] = ("", "agents", "applications")
_SKIP_DIRS: Final = frozenset({"__pycache__", "tests"})

_DIRECT_FN: Final = "register_payload_schema"
_ROUTE_FNS: Final = frozenset({"register_extension_runtime_payload", "register_runtime_extension"})
_TEXT_MARKERS: Final = (_DIRECT_FN, *sorted(_ROUTE_FNS), "_EXTENSION_REGISTRY", "_PAYLOAD_REGISTRY")
_SIGNAL_ID_FNS: Final = {
    "agent_signal_schema_id": "agents.{0}.{1}.v1",
    "application_signal_schema_id": "applications.{0}.{1}.v1",
}
_PAYLOAD_REGISTRY_PATH: Final = "intergrax/runtime/events/payload_registry.py"
_SDK_PATH: Final = "intergrax/runtime/observability/extension_sdk.py"

# Functions that hand a parameter or loop variable to ``register_payload_schema``. Named, not guessed.
DYNAMIC_ROUTES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        _PAYLOAD_REGISTRY_PATH,
        "bootstrap_canonical_payload_registry",
        "canonical bootstrap over CANONICAL_PAYLOAD_TYPES",
    ),
    (_SDK_PATH, "register_extension_runtime_payload", "extension registry; callers are discovered as route sites"),
    (_SDK_PATH, "PayloadSchemaRegistry.register_runtime_extension", "forwarder to register_extension_runtime_payload"),
)

# Exact pin: schema id, version, registration site (path + enclosing scope, no line numbers).
EXTENSION_SCHEMA_PIN: Final[tuple[dict[str, Any], ...]] = (
    {
        "schema_id": "agents.external_contractor_adapter.milestone_reached.v1",
        "version": 1,
        "registry": "extension",
        "route": "extension_sdk",
        "class": "MilestoneReachedPayloadV1",
        "class_path": "agents/external_contractor_adapter/signals/example_signal.py",
        "site_path": "agents/external_contractor_adapter/signals/registry.py",
        "site_scope": "register_signal_schemas",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
    {
        "schema_id": "applications.execution_stage.observed.v1",
        "version": 1,
        "registry": "extension",
        "route": "direct",
        "class": "ApplicationExecutionStageSignalPayloadV1",
        "class_path": "intergrax/runtime/observability/application_execution_stage_signal.py",
        "site_path": "intergrax/runtime/observability/application_execution_stage_signal.py",
        "site_scope": "register_application_execution_stage_domain_signals",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
    {
        "schema_id": "applications.governed_contractor.host_ready.v1",
        "version": 1,
        "registry": "extension",
        "route": "extension_sdk",
        "class": "HostReadyPayloadV1",
        "class_path": "applications/governed_contractor_application/signals/example_signal.py",
        "site_path": "applications/governed_contractor_application/signals/registry.py",
        "site_scope": "register_signal_schemas",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
    {
        "schema_id": "intergrax.decision.lifecycle.signal.v1",
        "version": 1,
        "registry": "extension",
        "route": "direct",
        "class": "DecisionLifecycleSignalPayloadV1",
        "class_path": "intergrax/runtime/decision_lifecycle_observability.py",
        "site_path": "intergrax/runtime/decision_lifecycle_observability.py",
        "site_scope": "register_decision_lifecycle_domain_signals",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
    {
        "schema_id": "intergrax.decision.verification.signal.v1",
        "version": 1,
        "registry": "extension",
        "route": "direct",
        "class": "DecisionVerificationSignalPayloadV1",
        "class_path": "intergrax/runtime/decision_verification_observability.py",
        "site_path": "intergrax/runtime/decision_verification_observability.py",
        "site_scope": "register_decision_verification_domain_signals",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
    {
        "schema_id": "intergrax.token_optimization.signal.v1",
        "version": 1,
        "registry": "extension",
        "route": "direct",
        "class": "TokenOptimizationSignalPayloadV1",
        "class_path": "intergrax/runtime/token_optimization/domain_events.py",
        "site_path": "intergrax/runtime/token_optimization/domain_events.py",
        "site_scope": "register_token_optimization_domain_signal",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
    {
        "schema_id": "platform.security.defense_blocked.v1",
        "version": 1,
        "registry": "canonical",
        "route": "direct",
        "class": "SecurityDefenseBlockedPayloadV1",
        "class_path": "intergrax/runtime/security/payloads.py",
        "site_path": "intergrax/core/security_bootstrap.py",
        "site_scope": "register_security_payload_schemas",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
    {
        "schema_id": "platform.security.encryption_denied.v1",
        "version": 1,
        "registry": "canonical",
        "route": "direct",
        "class": "SecurityEncryptionDeniedPayloadV1",
        "class_path": "intergrax/runtime/security/payloads.py",
        "site_path": "intergrax/core/security_bootstrap.py",
        "site_scope": "register_security_payload_schemas",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
    {
        "schema_id": "security.audit_entry.v1",
        "version": 1,
        "registry": "extension",
        "route": "direct",
        "class": "SecurityAuditPayloadV1",
        "class_path": "intergrax/runtime/security/security_audit_trail.py",
        "site_path": "intergrax/runtime/security/security_audit_trail.py",
        "site_scope": "<module>",
        "version_source": "intergrax/runtime/events/payloads/base.py",
    },
)


class _Unresolved(Exception):
    pass


@dataclass(frozen=True)
class _Module:
    rel: str
    tree: ast.Module


def _rel(path: Path, repo_root: Path) -> str:
    return path.relative_to(repo_root).as_posix()


def _product_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for root in PRODUCT_ROOTS:
        base = repo_root / root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if _SKIP_DIRS.intersection(path.relative_to(repo_root).parts):
                continue
            files.append(path)
    return files


class _Loader:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self._cache: dict[str, _Module] = {}

    def load(self, rel: str) -> _Module:
        mod = self._cache.get(rel)
        if mod is None:
            source = (self.repo_root / rel).read_text(encoding="utf-8")
            mod = _Module(rel=rel, tree=ast.parse(source, filename=rel))
            self._cache[rel] = mod
        return mod

    def module_file(self, dotted: str) -> str | None:
        parts = dotted.split(".")
        for base in _IMPORT_BASES:
            root = self.repo_root / base if base else self.repo_root
            for candidate in (root.joinpath(*parts).with_suffix(".py"), root.joinpath(*parts, "__init__.py")):
                if candidate.is_file():
                    return _rel(candidate, self.repo_root)
        return None

    def import_target(self, importer: _Module, node: ast.ImportFrom) -> str | None:
        if node.level == 0:
            return self.module_file(node.module or "")
        package = Path(importer.rel).parent
        for _ in range(node.level - 1):
            package = package.parent
        dotted_parts = [*package.parts, *((node.module or "").split(".") if node.module else [])]
        candidate = self.repo_root.joinpath(*dotted_parts)
        for path in (candidate.with_suffix(".py"), candidate / "__init__.py"):
            if path.is_file():
                return _rel(path, self.repo_root)
        return None


def _find_def(loader: _Loader, mod: _Module, name: str, kind: type, depth: int = 0) -> tuple[_Module, ast.AST]:
    """Find a top-level class/assignment ``name`` in ``mod`` or through ImportFrom hops."""
    if depth > 8:
        raise _Unresolved(f"import chain too deep for {name!r} from {mod.rel}")
    for node in mod.tree.body:
        if kind is ast.ClassDef and isinstance(node, ast.ClassDef) and node.name == name:
            return mod, node
        if kind is ast.Assign:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return mod, node
            if (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == name
                and node.value
            ):
                return mod, node
    for node in ast.walk(mod.tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    target = loader.import_target(mod, node)
                    if target is None:
                        raise _Unresolved(f"cannot locate module for import of {name!r} in {mod.rel}")
                    return _find_def(loader, loader.load(target), alias.name, kind, depth + 1)
    raise _Unresolved(f"{name!r} not defined in {mod.rel}")


def _resolve_str(loader: _Loader, mod: _Module, node: ast.AST, depth: int = 0) -> str:
    if depth > 8:
        raise _Unresolved("string resolution too deep")
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        owner, found = _find_def(loader, mod, node.id, ast.Assign)
        value = found.value  # type: ignore[attr-defined]
        return _resolve_str(loader, owner, value, depth + 1)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SIGNAL_ID_FNS:
        if len(node.args) != 2 or node.keywords:
            raise _Unresolved(f"{node.func.id} call shape not literal")
        args = [_resolve_str(loader, mod, a, depth + 1) for a in node.args]
        return _SIGNAL_ID_FNS[node.func.id].format(*args)
    raise _Unresolved(f"not a static string: {ast.dump(node)[:80]}")


def _class_attr(
    loader: _Loader, mod: _Module, cls: ast.ClassDef, attr: str, depth: int = 0
) -> tuple[_Module, ast.AST | None]:
    for node in cls.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == attr for t in node.targets):
            return mod, node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == attr:
            return mod, node.value
    if depth > 8:
        raise _Unresolved(f"base chain too deep for {cls.name}")
    for base in cls.bases:
        if isinstance(base, ast.Name):
            try:
                owner, base_cls = _find_def(loader, mod, base.id, ast.ClassDef)
            except _Unresolved:
                continue
            found_mod, value = _class_attr(loader, owner, base_cls, attr, depth + 1)  # type: ignore[arg-type]
            if value is not None:
                return found_mod, value
    return mod, None


def _resolve_class(loader: _Loader, mod: _Module, name: str) -> dict[str, Any]:
    owner, node = _find_def(loader, mod, name, ast.ClassDef)
    cls: ast.ClassDef = node  # type: ignore[assignment]
    id_mod, id_node = _class_attr(loader, owner, cls, "schema_id")
    if id_node is None:
        raise _Unresolved(f"class {name} has no schema_id")
    schema_id = _resolve_str(loader, id_mod, id_node)
    ver_mod, ver_node = _class_attr(loader, owner, cls, "schema_version")
    if ver_node is None or not (isinstance(ver_node, ast.Constant) and isinstance(ver_node.value, int)):
        raise _Unresolved(f"class {name} has no static integer schema_version")
    return {
        "schema_id": schema_id,
        "version": ver_node.value,
        "class": name,
        "class_path": owner.rel,
        "version_source": ver_mod.rel,
    }


def _call_name(func: ast.AST, aliases: dict[str, str]) -> str | None:
    if isinstance(func, ast.Name):
        return aliases.get(func.id, func.id)
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


class _SiteVisitor(ast.NodeVisitor):
    def __init__(
        self,
        loader: _Loader,
        mod: _Module,
        aliases: dict[str, str],
        routes: tuple[tuple[str, str, str], ...],
    ) -> None:
        self.routes = routes
        self.loader = loader
        self.mod = mod
        self.aliases = aliases
        self.scope: list[str] = []
        self.params: list[set[str]] = []
        self.registrations: list[dict[str, Any]] = []
        self.routes_seen: list[tuple[str, str]] = []
        self.problems: list[str] = []

    def _scope(self) -> str:
        return ".".join(self.scope) or "<module>"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        names = {a.arg for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]}
        for sub in ast.walk(node):
            if isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                names.add(sub.target.id)
        self.params.append(names)
        self.generic_visit(node)
        self.params.pop()
        self.scope.pop()

    visit_FunctionDef = _visit_fn
    visit_AsyncFunctionDef = _visit_fn

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func, self.aliases)
        if name == _DIRECT_FN or name in _ROUTE_FNS:
            self._site(node, name)
        self.generic_visit(node)

    def _problem(self, node: ast.AST, why: str) -> None:
        self.problems.append(f"{self.mod.rel}:{self._scope()}: {why}")

    def _site(self, node: ast.Call, name: str) -> None:
        site = {"site_path": self.mod.rel, "site_scope": self._scope()}
        if not node.args or not isinstance(node.args[0], ast.Name):
            self._problem(node, f"{name} first argument is not a plain class name")
            return
        arg = node.args[0].id
        in_params = bool(self.params) and arg in self.params[-1]
        if in_params:
            if any(site["site_path"] == p and site["site_scope"] == s for p, s, _ in self.routes):
                self.routes_seen.append((site["site_path"], site["site_scope"]))
                return
            self._problem(node, f"{name} receives parameter {arg!r}: dynamic route not named in DYNAMIC_ROUTES")
            return
        if name == _DIRECT_FN:
            registry = "canonical"
            for kw in node.keywords:
                if kw.arg == "extension":
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                        registry = "extension" if kw.value.value else "canonical"
                    else:
                        self._problem(node, "extension flag is not a literal bool")
                        return
                elif kw.arg is None:
                    self._problem(node, "keyword unpacking in registration call")
                    return
            route = "direct"
        else:
            registry = "extension"
            route = "extension_sdk"
        try:
            resolved = _resolve_class(self.loader, self.mod, arg)
        except _Unresolved as exc:
            self._problem(node, f"class {arg!r} unresolved: {exc}")
            return
        self.registrations.append({**resolved, **site, "registry": registry, "route": route})


def _import_aliases(tree: ast.Module) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in {_DIRECT_FN, *_ROUTE_FNS} and alias.asname:
                    aliases[alias.asname] = alias.name
    return aliases


def discover(repo_root: Path = REPO_ROOT, routes: tuple[tuple[str, str, str], ...] = DYNAMIC_ROUTES) -> dict[str, Any]:
    """Discover every payload registration site under the product roots."""
    loader = _Loader(repo_root)
    registrations: list[dict[str, Any]] = []
    routes_seen: list[tuple[str, str]] = []
    problems: list[str] = []
    for path in _product_files(repo_root):
        text = path.read_text(encoding="utf-8")
        if not any(marker in text for marker in _TEXT_MARKERS):
            continue
        rel = _rel(path, repo_root)
        try:
            mod = loader.load(rel)
        except SyntaxError as exc:
            problems.append(f"{rel}: unparsable: {exc.msg}")
            continue
        if rel != _PAYLOAD_REGISTRY_PATH and any(
            isinstance(n, ast.Name) and n.id in {"_EXTENSION_REGISTRY", "_PAYLOAD_REGISTRY"} for n in ast.walk(mod.tree)
        ):
            problems.append(f"{rel}: touches the payload registry dicts directly")
        visitor = _SiteVisitor(loader, mod, _import_aliases(mod.tree), routes)
        visitor.visit(mod.tree)
        registrations.extend(visitor.registrations)
        routes_seen.extend(visitor.routes_seen)
        problems.extend(visitor.problems)
    seen = set(routes_seen)
    for rel_path, scope, _ in routes:
        if (rel_path, scope) not in seen:
            problems.append(f"named dynamic route {rel_path}:{scope} not found; the route moved or changed")
    registrations.sort(key=lambda r: (r["schema_id"], r["site_path"], r["site_scope"]))
    return {
        "gate": "compat_x.extension_payload_schemas",
        "roots": list(PRODUCT_ROOTS),
        "dynamic_routes": [{"path": p, "scope": s, "role": role} for p, s, role in routes],
        "registrations": registrations,
        "problems": sorted(problems),
    }


def _key(entry: dict[str, Any]) -> tuple[str, str, str]:
    return entry["schema_id"], entry["site_path"], entry["site_scope"]


def compare(report: dict[str, Any], pin: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> dict[str, Any]:
    """Exact comparison; result ``ok`` only without problems, additions, removals or changes."""
    current = {_key(e): e for e in report["registrations"]}
    pinned = {_key(e): e for e in pin}
    added = sorted(set(current) - set(pinned))
    removed = sorted(set(pinned) - set(current))
    changed = sorted(k for k in set(current) & set(pinned) if current[k] != pinned[k])
    duplicate = len(current) != len(report["registrations"])
    return {
        "ok": not (added or removed or changed or report["problems"] or duplicate),
        "added": [list(k) for k in added],
        "removed": [list(k) for k in removed],
        "changed": [list(k) for k in changed],
        "problems": list(report["problems"]),
        "duplicate_site_keys": duplicate,
    }


def render_json(repo_root: Path = REPO_ROOT) -> str:
    report = discover(repo_root)
    verdict = compare(report, EXTENSION_SCHEMA_PIN)
    return json.dumps({"report": report, "verdict": verdict}, indent=2, sort_keys=True)


if __name__ == "__main__":
    out = render_json()
    sys.stdout.write(out + "\n")
    sys.exit(0 if json.loads(out)["verdict"]["ok"] else 1)
