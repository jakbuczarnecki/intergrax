"""ECS-S5-23 (WB09) static probes. Read-only. Oracles are preregistered in PREREGISTRATION.md."""
# ruff: noqa: E501

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _s5_probe_lib as L  # noqa: E402

LIFECYCLE_DEFS = {"disable_skill", "remove_skill", "upgrade_skill"}
STALE = re.compile(r"(?i)(disable|remove|upgrade)[^\n]{0,100}(unsupported|not supported|untested|not tested)")
DOCS = (
    "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
    "docs/project/architecture/SKILLS.md",
)


def a2_027() -> None:
    tree = ast.parse(L.read("intergrax/skills/host_lifecycle.py"))
    defs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    present = sorted(LIFECYCLE_DEFS & defs)
    stale_lines = []
    for doc in DOCS:
        for i, line in enumerate(L.read(doc).splitlines(), 1):
            if STALE.search(line):
                stale_lines.append(f"{doc}:{i}")
    verdict = "SCOPE_NOTE_STALE" if len(present) == len(LIFECYCLE_DEFS) and stale_lines else "NO_STALE_NOTE"
    L.emit(
        "EQOA-A2-027",
        "host_lifecycle defines disable/remove/upgrade while docs still call them unsupported or untested",
        {
            "lifecycle_defs_present": present,
            "stale_doc_lines": stale_lines[:20],
            "stale_doc_line_count": len(stale_lines),
        },
        verdict,
    )


def is_uvicorn_run(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "uvicorn"
    )


def a4_040() -> None:
    direct: list[str] = []
    hosted: list[str] = []
    for p in L.py_files("applications"):
        rel = p.relative_to(L.ROOT).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        nodes = list(ast.walk(tree))
        if any(is_uvicorn_run(n) for n in nodes):
            direct.append(rel)
        if any(
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Name) and n.func.id == "run_hosted_application")
                or (isinstance(n.func, ast.Attribute) and n.func.attr == "run_hosted_application")
            )
            for n in nodes
        ):
            hosted.append(rel)
    records = []
    qual = L.ROOT / "docs/project/maintainers/qualification"
    for p in sorted(qual.rglob("*.md")):
        rel = p.relative_to(L.ROOT).as_posix()
        if "/enterprise_campaign/" in rel or "/campaign_a/" in rel or "/eqo_closure/" in rel:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if "A4-040" in text and re.search(r"(?i)(operator|D-3)[^\n]{0,80}(accept|exception|fix)", text):
            records.append(rel)
    L.emit(
        "EQOA-A4-040",
        "application modules calling uvicorn.run directly; modules calling run_hosted_application; recorded A4-040 result",
        {
            "direct_uvicorn_run_modules": direct,
            "run_hosted_application_modules": hosted,
            "a4_040_result_record_files": records[:10],
        },
        "CONFIRMED_DIRECT_UVICORN" if direct else "REFUTED_NO_DIRECT_UVICORN",
    )


if __name__ == "__main__":
    a2_027()
    a4_040()
    L.finish("ECS-S5-23")
