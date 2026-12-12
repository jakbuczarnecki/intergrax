"""ECS-S5-26 (WB12) static probes. Read-only. Oracles are preregistered in PREREGISTRATION.md."""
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
ROADMAP = "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"
SHA40 = re.compile(r"^[0-9a-f]{40}$")


def a3_019() -> None:
    rows = []
    for ln in L.read(MATRIX).splitlines():
        cells = [c.strip() for c in ln.split("|")]
        if len(cells) > 8 and re.match(r"FRZ-(EXE|GOV|CTL|REC|HRN)-\d+$", cells[1]) and cells[2] == "PASS":
            rows.append((cells[1], cells[7]))
    unbound = [r for r, sha in rows if not SHA40.match(sha)]
    cache: dict[str, int | str] = {}
    stale = []
    for r, sha in rows:
        if not SHA40.match(sha):
            continue
        if sha not in cache:
            if not L.rev_resolves(sha):
                cache[sha] = "UNRESOLVABLE"
            else:
                cache[sha] = len(L.git("rev-list", f"{sha}..HEAD", "--", "intergrax", "agents", "applications").split())
        if cache[sha] == "UNRESOLVABLE" or cache[sha] > 0:
            stale.append(r)
    L.emit(
        "EQOA-A3-019",
        "PASS rows of FRZ-EXE/GOV/CTL/REC/HRN: bound evidence SHA present, product commits since that SHA",
        {
            "pass_rows": len(rows),
            "rows_without_bound_sha": len(unbound),
            "rows_bound_sha_behind_product_head": len(stale),
            "distinct_bound_shas": len(cache),
        },
        "CONFIRMED_STALE_OR_UNBOUND_ROW_EVIDENCE" if (unbound or stale) else "REFUTED_ROWS_CURRENT",
    )


def a4_039() -> None:
    defs = [c for c in L.class_defs(*L.PRODUCT_DIRS) if c["name"] in {"ProofReceipt", "ProofReceiptStore"}]
    by_name: dict[str, list[str]] = {}
    for c in defs:
        by_name.setdefault(c["name"], []).append(c["path"])
    collide = {n: p for n, p in by_name.items() if len(p) > 1}
    L.emit(
        "EQOA-A4-039",
        "definitions of classes named ProofReceipt and ProofReceiptStore across intergrax, agents, applications",
        {"definitions": by_name},
        "CONFIRMED_NAME_COLLISION" if collide else "REFUTED_SINGLE_DEFINITION_EACH",
    )


def a4_047() -> None:
    files = [
        f
        for f in L.git("ls-files").splitlines()
        if f.endswith(".py")
        and re.search(r"(?i)scenario", f)
        and f.split("/")[0] in {"intergrax", "scripts", "applications"}
    ]
    groups = sorted({"/".join(f.split("/")[:3]) for f in files})
    arch = L.ROOT / "docs/project/architecture"
    owner_docs = sorted(p.name for p in arch.glob("*.md") if re.search(r"(?i)scenario[_-]?readiness", p.name))
    L.emit(
        "EQOA-A4-047",
        "scenario-named python modules grouped by three path components; architecture owner document for scenario readiness",
        {
            "scenario_module_count": len(files),
            "groups": groups[:40],
            "group_count": len(groups),
            "owner_docs": owner_docs,
        },
        "CONFIRMED_NO_OWNER_DOC" if (len(groups) >= 2 and not owner_docs) else "OWNER_DOC_PRESENT_PENDING_AUD",
    )


def a5_010() -> None:
    pin = "a7d83925"
    if not L.rev_resolves(pin):
        L.emit("EQOA-A5-010", "modules added since pin", {"pin": pin}, "PIN_UNRESOLVABLE")
        return
    added = [
        f
        for f in L.git(
            "diff", "--diff-filter=A", "--name-only", f"{pin}..HEAD", "--", "intergrax", "agents", "applications"
        ).split()
        if f.endswith(".py") and not f.endswith("__init__.py") and "/tests/" not in f
    ]
    all_defs = L.class_defs(*L.PRODUCT_DIRS)
    by_name: dict[str, set[str]] = {}
    for c in all_defs:
        by_name.setdefault(c["name"], set()).add(c["path"])
    added_set = set(added)
    collisions = {}
    for c in all_defs:
        if c["path"] in added_set and not c["name"].startswith("_"):
            others = by_name[c["name"]] - {c["path"]}
            if others:
                collisions.setdefault(c["name"], set()).update({c["path"], *others})
    L.emit(
        "EQOA-A5-010",
        "product modules added since the DUP-X acceptance pin; public class names that also exist in another product file",
        {
            "added_product_modules": len(added),
            "colliding_class_names": len(collisions),
            "collision_sample": {k: sorted(v) for k, v in list(sorted(collisions.items()))[:25]},
        },
        "CONFIRMED_CANDIDATE_DUPLICATES"
        if collisions
        else ("UNEXAMINED_NO_NAME_COLLISION" if added else "REFUTED_NO_NEW_MODULES"),
    )


def a8_020() -> None:
    def params(path: str, fn: str) -> list[str]:
        tree = ast.parse(L.read(path))
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name == fn:
                return [a.arg for a in [*n.args.args, *n.args.kwonlyargs]]
        return []

    p1 = params("intergrax/compat/langchain/documents.py", "from_langchain_document")
    p2 = params("intergrax/rag/document_loaders/compat/legacy_runtime_document.py", "from_legacy_rag_hit")
    scope_ok = bool([a for a in p1 if "tenant" in a.lower()]) and bool([a for a in p2 if "tenant" in a.lower()])
    receipts = []
    for c in L.class_defs("intergrax/runtime/token_optimization"):
        if "Receipt" in c["name"]:
            receipts.append(c)
    missing_tenant = []
    for c in receipts:
        tree = ast.parse(L.read(c["path"]))
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef) and n.name == c["name"]:
                fields = [
                    s.target.id for s in n.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
                ]
                if not any("tenant" in f.lower() for f in fields):
                    missing_tenant.append(c["name"])
    tracked = 0
    for doc in (ROADMAP, MATRIX, f"{QUAL}/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md"):
        tracked += len(re.findall(r"LANGCHAIN_INDEPENDENCE|LCI trusted", L.read(doc)))
    verdict = "REFUTED_AT_REV" if (scope_ok and not missing_tenant and tracked > 0) else "CONFIRMED"
    L.emit(
        "EQOA-A8-020",
        "trusted-scope parameters of the two LCI adapters; tenant field on token-optimization receipt classes; roadmap/FRZ tracking mentions",
        {
            "from_langchain_document_params": p1,
            "from_legacy_rag_hit_params": p2,
            "trusted_tenant_param_in_both": scope_ok,
            "token_optimization_receipt_classes": len(receipts),
            "receipt_classes_without_tenant_field": missing_tenant,
            "roadmap_or_frz_tracking_mentions": tracked,
        },
        verdict,
    )


def a2_031() -> None:
    lines = [
        f"{ROADMAP}:{i}"
        for i, ln in enumerate(L.read(ROADMAP).splitlines(), 1)
        if "NPSC-4.2" in ln and re.search(r"FAIL", ln)
    ]
    L.emit(
        "EQOA-A2-031",
        "roadmap lines that still record NPSC-4.2 as FAIL",
        {"fail_text_lines": lines[:20], "fail_text_line_count": len(lines)},
        "FAIL_TEXT_PRESENT" if lines else "NO_FAIL_TEXT",
    )


if __name__ == "__main__":
    a3_019()
    a4_039()
    a4_047()
    a5_010()
    a8_020()
    a2_031()
    L.finish("ECS-S5-26")
