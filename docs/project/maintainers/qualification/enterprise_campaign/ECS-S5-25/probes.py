"""ECS-S5-25 (WB11) static probes. Read-only. Oracles are preregistered in PREREGISTRATION.md."""
# ruff: noqa: E501

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _s5_probe_lib as L  # noqa: E402

QUAL = "docs/project/maintainers/qualification"
MATRIX = f"{QUAL}/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md"


def a6_007() -> None:
    sys.path.insert(0, str(L.ROOT))
    from intergrax.platform.enterprise_audit.impact_map import (  # noqa: PLC0415
        load_default_impact_map,
        unmapped_product_paths,
    )

    synthetic = "intergrax/zz_new_product_package_probe/module.py"
    got = unmapped_product_paths(
        frozenset({synthetic}),
        prefixes=load_default_impact_map(),
        manifest_check_ids=frozenset(),
        entrypoint_covered=frozenset(),
    )
    L.emit(
        "EQOA-A6-007",
        "unmapped_product_paths on a synthetic new product package path (default-deny check)",
        {"synthetic_path": synthetic, "returned_unmapped": sorted(got)},
        "REFUTED_DEFAULT_DENY" if synthetic in got else "CONFIRMED_NEW_PACKAGE_UNMAPPED",
    )


def a7_037() -> None:
    bases = ("tests/qualification", "tests/unit/architecture", "tests/unit/runtime/architecture")
    total = 0
    reasonless = 0
    files: set[str] = set()
    for b in bases:
        for p in L.py_files(b, tests=True):
            try:
                tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            rel = p.relative_to(L.ROOT).as_posix()
            parents: dict[int, ast.AST] = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    parents[id(child)] = node
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Attribute) and node.attr in {"skip", "skipif", "xfail"}):
                    continue
                txt = ast.unparse(node)
                if not (txt.startswith("pytest.mark.") or txt == "pytest.skip"):
                    continue
                total += 1
                files.add(rel)
                parent = parents.get(id(node))
                if isinstance(parent, ast.Call) and parent.func is node:
                    has_reason = any(k.arg in {"reason", "msg"} for k in parent.keywords)
                    if txt == "pytest.skip" and parent.args:
                        has_reason = True
                else:
                    has_reason = False
                if not has_reason:
                    reasonless += 1
    reg_text = L.read("tests/qualification/ebh_7/_ebh7_skip_disposition_register.py")
    covered = {f for f in files if f in reg_text}
    outside = sorted(files - covered)
    L.emit(
        "EQOA-A7-037",
        "pytest skip/skipif/xfail markers in qualification and architecture trees: reasonless count and files outside the EBH-7 skip register",
        {
            "marker_total": total,
            "marker_without_reason": reasonless,
            "files_with_markers": len(files),
            "files_with_markers_outside_register": len(outside),
            "outside_register_sample": outside[:15],
        },
        "CONFIRMED" if (reasonless > 0 or outside) else "REFUTED",
    )


def a1_008() -> None:
    stages = [
        "EBH-2E",
        "EBH-2F",
        "EBH-2F-R1",
        "EBH-2F-R1-R1",
        "EBH-2F-R2",
        "EBH-2G-R2-R2",
        "GOV-X1-FINAL",
        "GOV-X1-GR10",
    ]
    rows = [ln for ln in L.read(MATRIX).splitlines() if ln.startswith("| FRZ-")]
    per = {}
    for s in stages:
        pat = re.compile(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])")
        per[s] = sum(1 for r in rows if pat.search(r))
    total = sum(per.values())
    if total == 0:
        verdict = "CONFIRMED_NOT_TRACEABLE"
    elif all(v > 0 for v in per.values()):
        verdict = "REFUTED_ALL_STAGES_NAMED"
    else:
        verdict = "PARTIAL_SOME_STAGES_NAMED"
    L.emit(
        "EQOA-A1-008",
        "FRZ acceptance matrix rows naming each roadmap-linked stage as a whole token",
        {"frz_rows": len(rows), "rows_naming_stage": per},
        verdict,
    )


def a7_003() -> None:
    doc = L.read(f"{QUAL}/ARCH_FREEZE_B2_DEBT_REGISTER_RECONCILIATION.md")
    ids = ["DG-001", "DG-002", "OPEN-BP-01"]
    missing = [i for i in ids if i not in doc]
    L.emit(
        "EQOA-A7-003",
        "existing PARTIAL/DEFERRED debt entries named in the FRZ-DEBT-04/05 reconciliation document",
        {"document_found": bool(doc), "entry_ids": ids, "missing_from_reconciliation": missing},
        "CONFIRMED_INVENTORY_GAP" if missing else "REFUTED_ENTRIES_ENUMERATED",
    )


def a7_007() -> None:
    pins = ["a2ed11f0", "8245b747", "202239f7"]
    out = {}
    stale = 0
    for pin in pins:
        if not L.rev_resolves(pin):
            out[pin] = "UNRESOLVABLE"
            continue
        files = [
            f
            for f in L.git("diff", "--name-only", f"{pin}..HEAD", "--", "intergrax", "agents", "applications").split()
            if f
        ]
        out[pin] = len(files)
        stale += len(files)
    unresolved = [p for p, v in out.items() if v == "UNRESOLVABLE"]
    verdict = (
        "CONFIRMED_PINS_STALE" if stale > 0 else ("PINS_UNRESOLVABLE" if unresolved else "REFUTED_NO_PRODUCT_DELTA")
    )
    L.emit(
        "EQOA-A7-007",
        "product files changed between each audited-head pin and HEAD",
        {"product_files_changed_since_pin": out},
        verdict,
    )


def a2_051() -> None:
    tracked = [f for f in L.git("ls-files").splitlines() if re.search(r"(?i)known[_-]?red", f)]
    text = L.read("docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md")
    later = [ln for ln in text.splitlines() if "COMPAT-X-R2-P0-R2" in ln and re.search(r"(?i)47", ln)]
    L.emit(
        "EQOA-A2-051",
        "tracked known-red register files and roadmap lines recording the 47-failure disposition",
        {"known_red_files": tracked[:10], "roadmap_47_lines": len(later)},
        "RED_BASIS_UNRECORDED" if not tracked else "REGISTER_PRESENT",
    )


if __name__ == "__main__":
    a6_007()
    a7_037()
    a1_008()
    a7_003()
    a7_007()
    a2_051()
    L.finish("ECS-S5-25")
