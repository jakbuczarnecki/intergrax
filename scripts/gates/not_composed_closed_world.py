# © Artur Czarnecki. All rights reserved.

"""Static closed-world check for NOT_COMPOSED capabilities (AFS-W2-03, residual of AFS-W3-14).

A capability is marked ``NOT_COMPOSED`` in the composition manifest (``not_composed`` rows of
``composition_manifest.draft.json``). This module adds the fail-closed non-composition gate that the
DS-EXC decision requires for it: the declared entry symbols of each marked capability must have no
production reference outside their declared definition sites.

Resolution is by AST (``ast`` only, nothing is imported or executed): ``import``/``from ... import``
(absolute and relative, with ``as`` aliases), attribute chains over module aliases, wildcard imports,
and keyword arguments at call sites. Production scope is ``intergrax/``, ``agents/`` and
``applications/`` with tests excluded.

Limits (static analysis cannot see): dynamic dispatch and reflection built from computed strings,
``getattr`` on a computed name, entry points loaded through packaging metadata or a plugin catalog,
calls through ``**kwargs`` expansion, and instances reached only through untyped values. Method and
keyword entries are matched by name (over-approximation): they can only produce a false positive, never
hide a reference to the declared name.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

PRODUCTION_ROOTS = ("intergrax", "agents", "applications")
MANIFEST_REL = "docs/project/maintainers/qualification/arch_freeze_program/manifests/composition_manifest.draft.json"
_TEST_DIR_NAMES = {"tests", "test", "__pycache__"}

KIND_SYMBOL = "symbol"  # module-level function or class
KIND_METHOD = "method"  # Class.method, matched by attribute name
KIND_KEYWORD = "call_keyword"  # keyword argument on a call to a function or class
KIND_ATTR_ASSIGN = "attr_assign"  # assignment to ``<expr>.<keyword>`` (name = owner class), matched by attribute name


@dataclass(frozen=True)
class Entry:
    """One declared entry symbol of a NOT_COMPOSED capability."""

    kind: str
    name: str  # symbol name, method name, or callee name for call_keyword
    sites: tuple[str, ...]  # declared definition sites (root-relative posix paths)
    owner: str | None = None  # class name for KIND_METHOD
    keyword: str | None = None  # keyword name for KIND_KEYWORD
    modules: tuple[str, ...] = field(default=())  # extra module names that re-export the symbol


@dataclass(frozen=True)
class Violation:
    ex_id: str
    path: str
    line: int
    message: str

    def render(self) -> str:
        return f"{self.path}:{self.line}: [{self.ex_id}] {self.message}"


def _module_name(rel: str) -> str:
    parts = rel[:-3].split("/") if rel.endswith(".py") else rel.split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def iter_production_files(root: Path) -> Iterable[str]:
    for top in PRODUCTION_ROOTS:
        base = root / top
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            parts = rel.split("/")
            if any(p in _TEST_DIR_NAMES for p in parts[:-1]):
                continue
            name = parts[-1]
            if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
                continue
            yield rel


def _read(root: Path, rel: str) -> str | None:
    try:
        return (root / rel).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _parse(root: Path, rel: str) -> ast.Module | None:
    text = _read(root, rel)
    if text is None:
        return None
    try:
        return ast.parse(text, filename=rel)
    except SyntaxError:
        return None


def _may_reference(src: str, entry: Entry) -> bool:
    """Sound prefilter: any reference needs the identifier (or a wildcard import) in the source text."""
    if entry.kind == KIND_KEYWORD:
        return bool(entry.keyword) and entry.keyword in src
    if entry.kind == KIND_SYMBOL:
        return entry.name in src or "import *" in src
    if entry.kind == KIND_ATTR_ASSIGN:
        return bool(entry.keyword) and entry.keyword in src
    return entry.name in src


def _resolve_from(rel: str, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module or ""
    pkg = _module_name(rel).split(".")
    if not rel.endswith("/__init__.py"):
        pkg = pkg[:-1]
    drop = node.level - 1
    if drop > len(pkg):
        return None
    base = pkg[: len(pkg) - drop] if drop else pkg
    if node.module:
        base = [*base, *node.module.split(".")]
    return ".".join(base)


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _site_modules(entry: Entry) -> set[str]:
    return {_module_name(s) for s in entry.sites} | set(entry.modules)


def _references_in_file(rel: str, tree: ast.Module, entry: Entry) -> list[tuple[int, str]]:
    """Return (line, message) for each reference of ``entry`` in one production file."""
    mods = _site_modules(entry)
    hits: list[tuple[int, str]] = []
    mod_alias: dict[str, str] = {}  # local name -> dotted module
    sym_alias: dict[str, str] = {}  # local name -> imported original name (any module)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    mod_alias[a.asname] = a.name
                else:
                    mod_alias[a.name.split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_from(rel, node)
            if resolved is None:
                continue
            for a in node.names:
                local = a.asname or a.name
                if entry.kind == KIND_KEYWORD and a.name == entry.name:
                    sym_alias[local] = a.name
                if f"{resolved}.{a.name}" in mods:
                    mod_alias[local] = f"{resolved}.{a.name}"
                if resolved in mods and entry.kind == KIND_SYMBOL:
                    if a.name == entry.name:
                        hits.append((node.lineno, f"imports {entry.name} from {resolved}"))
                    elif a.name == "*":
                        hits.append((node.lineno, f"wildcard import from {resolved} (reaches {entry.name})"))

    if entry.kind == KIND_SYMBOL:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == entry.name:
                chain = _dotted(node.value)
                if chain is None:
                    continue
                head, _, rest = chain.partition(".")
                resolved_chain = mod_alias.get(head, head) + (f".{rest}" if rest else "")
                if resolved_chain in mods:
                    hits.append(
                        (node.lineno, f"attribute access {chain}.{entry.name} -> {resolved_chain}.{entry.name}")
                    )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for m in mods:
                    if node.value in (f"{m}.{entry.name}", f"{m}:{entry.name}"):
                        hits.append((node.lineno, f"string reference {node.value!r} (dynamic import target)"))
    elif entry.kind == KIND_METHOD:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == entry.name:
                hits.append((node.lineno, f"attribute access .{entry.name} (method {entry.owner}.{entry.name})"))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"getattr", "hasattr"}
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == entry.name
            ):
                hits.append((node.lineno, f"{node.func.id}(..., {entry.name!r}) (method {entry.owner}.{entry.name})"))
    elif entry.kind == KIND_KEYWORD:
        callee_names = {entry.name} | {k for k, v in sym_alias.items() if v == entry.name}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            terminal = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
            if terminal in callee_names and any(kw.arg == entry.keyword for kw in node.keywords):
                hits.append((node.lineno, f"call to {entry.name} passes {entry.keyword}="))
    elif entry.kind == KIND_ATTR_ASSIGN:
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and t.attr == entry.keyword:
                    hits.append((node.lineno, f"assignment to .{entry.keyword} (field of {entry.name})"))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == entry.keyword
            ):
                hits.append((node.lineno, f"setattr(..., {entry.keyword!r}) (field of {entry.name})"))
    return hits


def _defined_names(tree: ast.Module) -> dict[str, ast.AST]:
    out: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out[node.target.id] = node
    return out


def _class_params(cls: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for item in cls.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            names.add(item.target.id)
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__init__":
            names |= _func_params(item)
    return names


def _func_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    a = fn.args
    return {x.arg for x in [*a.posonlyargs, *a.args, *a.kwonlyargs]}


def _stale_reason(root: Path, entry: Entry) -> str | None:
    """None when the declared symbol still exists at a declared site, else the reason."""
    for rel in entry.sites:
        tree = _parse(root, rel) if (root / rel).is_file() else None
        if tree is None:
            continue
        defined = _defined_names(tree)
        if entry.kind == KIND_SYMBOL and entry.name in defined:
            return None
        if entry.kind == KIND_METHOD:
            cls = defined.get(entry.owner or "")
            if isinstance(cls, ast.ClassDef) and any(
                isinstance(i, (ast.FunctionDef, ast.AsyncFunctionDef)) and i.name == entry.name for i in cls.body
            ):
                return None
        if entry.kind in (KIND_KEYWORD, KIND_ATTR_ASSIGN):
            node = defined.get(entry.name)
            params: set[str] = set()
            if isinstance(node, ast.ClassDef):
                params = _class_params(node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                params = _func_params(node)
            if node is not None and entry.keyword in params:
                return None
    return (
        f"declared {entry.kind} {entry.owner + '.' if entry.owner else ''}{entry.name}"
        + (f"({entry.keyword}=)" if entry.keyword else "")
        + f" not found at declared site(s) {', '.join(entry.sites)}"
    )


def manifest_not_composed_ids(root: Path) -> set[str]:
    path = root / MANIFEST_REL
    data = json.loads(path.read_text(encoding="utf-8"))
    return {row["id"] for row in data.get("not_composed", []) if row.get("mark") == "NOT_COMPOSED"}


def check_closed_world(
    root: Path,
    declarations: dict[str, Sequence[Entry]],
    *,
    marked_ids: set[str] | None = None,
) -> list[Violation]:
    """Return every violation of the closed-world rule; an empty list means the gate passes."""
    violations: list[Violation] = []
    marked = manifest_not_composed_ids(root) if marked_ids is None else marked_ids
    for ex_id in sorted(declarations):
        if ex_id not in marked:
            violations.append(
                Violation(
                    ex_id, MANIFEST_REL, 1, "capability declared here but not marked NOT_COMPOSED in the manifest"
                )
            )

    files = list(iter_production_files(root))
    sources = {rel: _read(root, rel) or "" for rel in files}

    for ex_id in sorted(declarations):
        for entry in declarations[ex_id]:
            stale = _stale_reason(root, entry)
            if stale:
                violations.append(Violation(ex_id, entry.sites[0], 1, f"stale declaration: {stale}"))
                continue
            sites = set(entry.sites)
            for rel in files:
                if rel in sites or not _may_reference(sources[rel], entry):
                    continue
                tree = _parse(root, rel)
                if tree is None:
                    continue
                for line, message in _references_in_file(rel, tree, entry):
                    violations.append(
                        Violation(ex_id, rel, line, f"production reference outside definition site: {message}")
                    )
    return violations
