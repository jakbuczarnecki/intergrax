"""ECS-S1-01 absence gate: single registry projection owner (C-GATE).

Fails closed (exit 1) when a rejected symbol appears in the product tree or when
``MaterializedRegistryProjection`` is constructed anywhere except inside
``build_registry_projection``. Output is one JSON document on stdout.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

REJECTED_SYMBOLS = (
    "_STRICT_HOST_RUNTIME_CONTEXT_BUILDER",
    "register_strict_external_work_host_runtime_context_builder",
    "_ensure_strict_external_work_runtime_context_builder_registered",
    "_materialize_registry_projection_from_registry",
)
PRODUCT_DIRS = ("intergrax", "agents", "applications")
OWNER_FUNCTION = "build_registry_projection"
PRODUCED_TYPE = "MaterializedRegistryProjection"
SKIP_PARTS = {".venv", "__pycache__", "node_modules"}
VENDORED_MARKER = "docker/runtime-context"


def _py_files(root: Path, product_dirs: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for name in product_dirs:
        base = root / name
        if base.is_dir():
            files.extend(
                p for p in base.rglob("*.py") if not SKIP_PARTS & set(p.parts) and VENDORED_MARKER not in p.as_posix()
            )
    return sorted(files)


class _CtorVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.sites: list[tuple[int, str | None]] = []
        self.defs: list[str] = []

    def _fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.defs.append(node.name)
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = _fn  # noqa: N815
    visit_AsyncFunctionDef = _fn  # noqa: N815

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        if name == PRODUCED_TYPE:
            self.sites.append((node.lineno, self.stack[-1] if self.stack else None))
        self.generic_visit(node)


def evaluate(root: Path, product_dirs: tuple[str, ...] = PRODUCT_DIRS) -> dict[str, object]:
    files = _py_files(root, product_dirs)
    symbol_hits: list[dict[str, object]] = []
    ctor_sites: list[dict[str, object]] = []
    owner_defs: list[str] = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for sym in REJECTED_SYMBOLS:
                if sym in line:
                    symbol_hits.append({"file": rel, "line": lineno, "symbol": sym})
        try:
            tree = ast.parse(text)
        except SyntaxError:
            ctor_sites.append({"file": rel, "line": 0, "function": "<unparseable>"})
            continue
        visitor = _CtorVisitor()
        visitor.visit(tree)
        owner_defs.extend(rel for d in visitor.defs if d == OWNER_FUNCTION)
        ctor_sites.extend({"file": rel, "line": ln, "function": fn} for ln, fn in visitor.sites)
    bad_sites = [s for s in ctor_sites if s["function"] != OWNER_FUNCTION]
    violations: list[str] = []
    if not files:
        violations.append("no product files scanned")
    if symbol_hits:
        violations.append("rejected symbol present")
    if bad_sites:
        violations.append("projection constructed outside owner")
    if len(owner_defs) != 1:
        violations.append(f"{OWNER_FUNCTION} definitions != 1 ({len(owner_defs)})")
    if len(ctor_sites) != 1:
        violations.append(f"{PRODUCED_TYPE} constructor sites != 1 ({len(ctor_sites)})")
    return {
        "gate": "ECS-S1-01-registry-projection-absence",
        "files_scanned": len(files),
        "rejected_symbols": list(REJECTED_SYMBOLS),
        "symbol_hits": symbol_hits,
        "constructor_sites": ctor_sites,
        "owner_definitions": owner_defs,
        "violations": violations,
        "verdict": "PASS" if not violations else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[0]) if args else Path(__file__).resolve().parents[4]
    result = evaluate(root)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
