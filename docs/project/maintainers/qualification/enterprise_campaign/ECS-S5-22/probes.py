"""ECS-S5-22 (WB08) static reachability probe for memory and context code. Read-only."""

from __future__ import annotations

import ast
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _s5_probe_lib as L  # noqa: E402

SCOPE_PREFIXES = (
    "intergrax.memory",
    "intergrax.context",
    "intergrax.runtime.context",
    "intergrax.runtime.context_lifecycle",
)
ROOT_DIRS = ("applications", "agents", "intergrax/cli", "intergrax/hosting", "intergrax/harness")


def module_name(path: Path) -> str:
    rel = path.relative_to(L.ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def parents_of(name: str) -> list[str]:
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts) + 1)]


def main() -> None:
    files = L.py_files("intergrax", "agents", "applications")
    modules = {module_name(p): p for p in files}
    edges: dict[str, set[str]] = {}
    for name, path in modules.items():
        is_pkg = path.name == "__init__.py"
        pkg = name if is_pkg else name.rpartition(".")[0]
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        targets: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    targets.add(a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base_parts = pkg.split(".") if pkg else []
                    keep = len(base_parts) - (node.level - 1)
                    base = ".".join(base_parts[: max(keep, 0)])
                    base = (base + "." + node.module) if node.module else base
                else:
                    base = node.module or ""
                if base:
                    targets.add(base)
                    for a in node.names:
                        targets.add(base + "." + a.name)
        resolved: set[str] = set()
        for t in targets:
            for cand in parents_of(t):
                if cand in modules:
                    resolved.add(cand)
        edges[name] = resolved
    roots = [n for n, p in modules.items() if any(p.relative_to(L.ROOT).as_posix().startswith(d) for d in ROOT_DIRS)]
    seen = set(roots)
    queue = deque(roots)
    while queue:
        cur = queue.popleft()
        for nxt in edges.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    scope = sorted(n for n in modules if any(n == s or n.startswith(s + ".") for s in SCOPE_PREFIXES))
    unreachable = [n for n in scope if n not in seen]
    per_prefix = {}
    for s in SCOPE_PREFIXES:
        mods = [n for n in scope if n == s or n.startswith(s + ".")]
        per_prefix[s] = {"modules": len(mods), "unreachable": len([n for n in mods if n not in seen])}
    L.emit(
        "WB08",
        "static transitive import reachability of memory and context modules from production roots",
        {
            "roots": len(roots),
            "scope_modules": len(scope),
            "reachable": len(scope) - len(unreachable),
            "unreachable": len(unreachable),
            "per_prefix": per_prefix,
            "unreachable_modules": unreachable,
        },
        "REACHABLE_ALL" if not unreachable else "PARTIAL_UNREACHABLE",
    )
    L.finish("ECS-S5-22")


if __name__ == "__main__":
    main()
