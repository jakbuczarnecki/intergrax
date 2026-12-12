"""ECS-S5-30 builder/checker: Campaign C surface classification (R16), computed at one pinned product revision.

Git-derived parts (qualified-revision binding, path set, delta, change kinds, commits) are recomputed here.
The human judgement (impact per path group, class, reason, replay, owner) is read from SURFACE_JUDGEMENTS.json.

    python <this file> --write    rebuild SURFACE_CLASSIFICATION.json
    python <this file> --check    recompute and compare with the committed file (exit 1 on any difference)

Nothing is run from the product: only git plumbing and ast parsing. The base is pinned, never HEAD.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

BASE = "5da1f1462bfc8168581bba5ccc2b21e5b0f11160"
HERE = Path(__file__).resolve().parent
ROOT = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, cwd=HERE).stdout.strip()
OUT = HERE / "SURFACE_CLASSIFICATION.json"
JUDGE = HERE / "SURFACE_JUDGEMENTS.json"
Q = "docs/project/maintainers/qualification/"
CLASSES = ("NO_PRODUCT_DELTA", "TARGETED_REPLAY", "FULL_REQUAL_REQUIRED")
PRODUCT_ROOTS = ("intergrax/", "agents/", "applications/")
DIFF_ROOTS = ("intergrax", "agents", "applications", "scripts", ".github", "tests", "CODEOWNERS", "docs/CODEOWNERS")
REQUIRED = (
    "surface",
    "qualified_revision",
    "qualification_record",
    "path_set",
    "delta",
    "impact_judgement",
    "class",
    "class_reason",
    "replay_or_owner",
    "carried_findings",
    "limits",
)


# id -> parts (name, qualified revision prefix, gate regex over tracked tests/fixtures files, anchor regex over
# tracked product files), and the candidate qualification records (first one naming the revision wins).
SURFACES: list[dict] = [
    {
        "id": "TOOL-LIFE-X",
        "records": [Q + "TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md"],
        "parts": [
            (
                "TOOL-LIFE-X",
                "1548640708",
                r"^tests/.*tool_life",
                r"^intergrax/(.*tool_life|runtime/external_operations/)",
            )
        ],
    },
    {
        "id": "SKILL-X",
        "records": [Q + "SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md"],
        "parts": [("SKILL-X", "552e379845", r"^tests/unit/skills/", r"^intergrax/skills/")],
    },
    {
        "id": "DIST-SCALE-X",
        "records": [Q + "DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md"],
        "parts": [("DIST-SCALE-X", "df485a9626", r"^tests/qualification/dist_scale_x/", None)],
    },
    {
        "id": "TENANT-X",
        "records": [
            Q + "TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md",
            "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
        ],
        "parts": [("TENANT-X", "5ccb72fccd", r"^tests/qualification/tenant_x/", None)],
    },
    {
        "id": "CONFIG-X",
        "records": [Q + "CONFIG_X_CONFIGURATION_PROVIDER_VENDOR_ACTIVATION_CERTIFICATION.md"],
        "parts": [("CONFIG-X", "fac9a43f3b", r"^tests/qualification/config_x/", None)],
    },
    {
        "id": "GOV-X",
        "records": [Q + "GOV_X2_GOVERNANCE_EXECUTION_E2E_CERTIFICATION.md"],
        "parts": [
            (
                "GOV-X",
                "b233c61b12",
                r"^tests/qualification/governance/(gov_x2/|test_governance_e2e_|test_gov_final_4)",
                None,
            )
        ],
    },
    {
        "id": "CTRL-X",
        "records": [Q + "CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md"],
        "parts": [("CTRL-X", "318a4d8355", r"^tests/qualification/control_planes/ctrl_x/", None)],
    },
    {
        "id": "TRACE-X",
        "records": [
            Q + "ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md",
            "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md",
        ],
        "parts": [("TRACE-X", "69d8b111e8", r"^tests/qualification/trace_x/", None)],
    },
    {
        "id": "STATE-X",
        "records": [Q + "STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md"],
        "parts": [("STATE-X", "bd54941d93", r"^tests/qualification/state_x/", None)],
    },
    {
        "id": "DUP-X",
        "records": [Q + "DUP_X_CLOSURE_MATRIX.md", Q + "DUP_X_C0_BASELINE_AUDIT_RECORD.md"],
        "parts": [
            (
                "DUP-X",
                "a7d83925b3",
                r"^tests/(qualification/dup_x/|.*test_rw_own05_duplicate_mechanisms)",
                r"^scripts/.*check_dependency_ownership",
            )
        ],
    },
    {
        "id": "COMPAT-X",
        "records": [Q + "COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md"],
        "parts": [
            ("COMPAT-X", "84b8739b8b", r"^tests/(qualification|fixtures)/compat_x/", r"^intergrax/compat/"),
            (
                "COMPAT-X re-pin (ECS-S2-01)",
                "1de775f89",
                r"^tests/(qualification|fixtures)/compat_x/",
                r"^intergrax/compat/",
            ),
        ],
    },
    {
        "id": "EBH-5/6/7",
        "records": [
            Q + "EBH_7_ECAP_CURRENT_HEAD_AUDIT_REPORT.md",
            Q + "EBH_5_PARENT_FORMAL_CLOSURE_RECONCILIATION.md",
            Q + "EBH_6_EVIDENCE_FRESHNESS_LEDGER.md",
        ],
        "parts": [
            ("EBH-5", "33ecf19cc0", r"^tests/qualification/ebh_5/", None),
            ("EBH-6", "3c8e6122d4", r"^tests/qualification/ebh_6/", None),
            ("EBH-7", "dc18e36d97", r"^tests/qualification/ebh_7/", None),
        ],
    },
    {
        "id": "ROADMAP-REPLAY-X",
        "records": [
            Q + "enterprise_campaign/ECS-S5-36/A5_007_DISPOSITION_RECORD.md",
            Q + "ARCH_FREEZE_PRE_ADMISSION_READINESS_REPORT.md",
        ],
        "parts": [
            ("ROADMAP-REPLAY-X counters (ECS-S5-36)", "7b85af7ae", r"^tests/qualification/roadmap_replay_x/", None),
            ("ROADMAP-REPLAY-X acceptance", "5a3a05347a", r"^tests/qualification/roadmap_replay_x/", None),
        ],
    },
    {
        "id": "ENT-AUDIT-X",
        "records": [Q + "ent_audit_x/ENT_AUDIT_X_ARCH_FREEZE_HANDOFF.md"],
        "parts": [
            (
                "ENT-AUDIT-X",
                "32a9633440",
                r"^tests/qualification/ent_audit_x/",
                r"^(intergrax/platform/enterprise_audit/|scripts/enterprise_audit/)",
            )
        ],
    },
    {
        "id": "IIAC",
        "records": [Q + "IIAC_POLICY_ACTIVATION_RECORD.json", Q + "IIAC_GOVERNANCE_OD01_ACTIVATION_TERMINAL_REPORT.md"],
        "parts": [("IIAC", "f8c29fb8df", r"^tests/(.*iiac|fixtures/iiac)", r"^scripts/.*iiac")],
    },
    {
        "id": "MCP-SERVER-X",
        "records": [Q + "mcp_server_x/MCP_SERVER_X_FINAL_CLOSURE_REPORT.md"],
        "parts": [
            (
                "MCP-SERVER-X",
                "eadb1c2116",
                r"^tests/qualification/mcp_server_x/",
                r"^(intergrax|applications)/.*mcp_(application_server|server_engine|harness_principal|catalog_tools|server_definition)",
            )
        ],
    },
    {
        "id": "PDC-X",
        "records": [
            "docs/project/maintainers/qualification/arch_freeze_program/continuation/SCOPE_PREDECESSOR_INDEX.md"
        ],
        "parts": [
            (
                "PDC-X",
                "feaa2a87d4",
                r"^tests/(qualification/pdc_x/|unit/governance/test_pdc_x_)",
                r"^scripts/qualification/pdc_x_",
            )
        ],
    },
    {
        "id": "CODEOWNERS_DELTA",
        "records": [Q + "enterprise_quality_oversight/eqo_closure/EQO_C_DRIFT.jsonl"],
        "parts": [("CODEOWNERS_DELTA", "258bbf6abb", None, r"(^|/)CODEOWNERS$")],
    },
]


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return done.stdout


def git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], capture_output=True, cwd=ROOT).returncode == 0


class Blobs:
    """One `git cat-file --batch` process for all blob reads."""

    def __init__(self) -> None:
        self.p = subprocess.Popen(
            ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT
        )

    def get(self, rev: str, path: str) -> bytes | None:
        self.p.stdin.write(f"{rev}:{path}\n".encode())
        self.p.stdin.flush()
        head = self.p.stdout.readline().split()
        if len(head) < 3:
            return None
        data = self.p.stdout.read(int(head[2]))
        self.p.stdout.read(1)
        return data


def _norm(src: bytes) -> str | None:
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def change_kind(blobs: Blobs, qrev: str, status: str, old: str, new: str) -> str:
    if status == "A":
        return "added"
    if status == "D":
        return "deleted"
    a, b = blobs.get(qrev, old), blobs.get(BASE, new)
    if a is None or b is None:
        return "behaviour"
    if a == b:
        return "moved" if old != new else "unchanged"
    if new.endswith((".md", ".txt", ".rst")):
        return "record_text"
    if new.endswith(".py"):
        na, nb = _norm(a), _norm(b)
        return "textual" if na is not None and na == nb else "behaviour"
    return "data"


def resolve_refs(text: str, files: set[str], dirs: set[str]) -> tuple[set[str], set[str]]:
    out_f, out_d = set(), set()
    for m in re.finditer(r"\b(?:from|import)\s+((?:intergrax|agents|applications)(?:\.\w+)*)", text):
        parts = m.group(1).split(".")
        while parts:
            base = "/".join(parts)
            if base + ".py" in files:
                out_f.add(base + ".py")
                break
            if base + "/__init__.py" in files:
                out_f.add(base + "/__init__.py")
                break
            parts.pop()
    for m in re.finditer(r"[\"'/ ]((?:intergrax|agents|applications)/[A-Za-z0-9_/.\-]+)", text):
        tok = m.group(1).rstrip("/.")
        if tok in files:
            out_f.add(tok)
        elif tok + ".py" in files:
            out_f.add(tok + ".py")
        elif tok in dirs:
            out_d.add(tok + "/")
    return out_f, out_d


def build(only: list[str] | None = None) -> dict:
    files = set(git("ls-tree", "-r", "--name-only", BASE).splitlines())
    dirs = {"/".join(f.split("/")[:i]) for f in files for i in range(1, len(f.split("/")))}
    blobs = Blobs()
    qcache: dict[str, tuple[list, dict]] = {}
    judge = json.loads(JUDGE.read_text(encoding="utf-8"))["surfaces"]
    rows = []
    for spec in SURFACES:
        if only and spec["id"] not in only:
            continue
        parts_out, merged = [], {}
        for name, qprefix, gate_re, anchor_re in spec["parts"]:
            qrev = git("rev-parse", "--verify", qprefix + "^{commit}").strip()
            if qrev not in qcache:
                diff = []
                for line in git("diff", "--name-status", "-M", qrev, BASE, "--", *DIFF_ROOTS).splitlines():
                    f = line.split("\t")
                    diff.append((f[0][0], f[1], f[-1]))
                log, cur = {}, None
                for line in git(
                    "log", "--format=@%h\t%s", "--name-only", f"{qrev}..{BASE}", "--", *DIFF_ROOTS
                ).splitlines():
                    if line.startswith("@"):
                        cur = line[1:].split("\t", 1)
                        log[cur[0]] = {"subject": cur[1], "paths": set()}
                    elif line and cur:
                        log[cur[0]]["paths"].add(line)
                qcache[qrev] = (diff, log)
            diff, log = qcache[qrev]
            gates = sorted(f for f in files if gate_re and re.search(gate_re, f))
            pf, pd = set(), set()
            for g in gates:
                if g.endswith(".py"):
                    rf, rd = resolve_refs(blobs.get(BASE, g).decode("utf-8", "replace"), files, dirs)
                    pf |= rf
                    pd |= rd
            if anchor_re:
                pf |= {f for f in files if re.search(anchor_re, f)}
            pf = {f for f in pf if not any(f.startswith(d) for d in pd)}

            def in_set(p: str) -> bool:
                return p in pf or any(p.startswith(d) for d in pd) or bool(anchor_re and re.search(anchor_re, p))

            def is_gate(p: str) -> bool:
                return bool(gate_re and re.search(gate_re, p))

            changed, gate_changed = [], []
            for st, old, new in diff:
                if in_set(new) or in_set(old):
                    kind = change_kind(blobs, qrev, st, old, new)
                    if kind != "unchanged":
                        changed.append((new, st, kind, old if old != new else ""))
                elif is_gate(new) or is_gate(old):
                    gate_changed.append((new, st))
            names = {c[0] for c in changed} | {c[3] for c in changed if c[3]}
            commits = [(h, c["subject"]) for h, c in log.items() if any(in_set(p) and p in names for p in c["paths"])]
            kinds = Counter(c[2] for c in changed)
            parts_out.append(
                {
                    "part": name,
                    "qualified_revision": qrev,
                    "qualified_revision_type": git("cat-file", "-t", qrev).strip(),
                    "ancestor_of_base": git_ok("merge-base", "--is-ancestor", qrev, BASE),
                    "gate_files": len(gates),
                    "path_set_files": len(pf),
                    "path_set_dirs": sorted(pd),
                    "changed_by_kind": dict(sorted(kinds.items())),
                    "commit_count": len(commits),
                    "gate_files_changed": len(gate_changed),
                }
            )
            for c in changed:
                merged.setdefault(c[0], c)
            spec.setdefault("_sets", []).append((sorted(pf), sorted(pd)))
            spec.setdefault("_commits", {}).update(dict(commits))
            spec.setdefault("_gate", set()).update(gate_changed)
        recs = []
        for r in spec["records"]:
            txt = git("show", f"{BASE}:{r}")
            recs.append({"path": r, "exists": bool(txt), "names_revision": any(p[1][:9] in txt for p in spec["parts"])})
        chosen = next((r for r in recs if r["names_revision"]), None)
        pf_all = sorted({f for s in spec["_sets"] for f in s[0]})
        pd_all = sorted({d for s in spec["_sets"] for d in s[1]})
        ch = sorted(merged.values())
        groups: dict[str, Counter] = {}
        for new, st, kind, old in ch:
            groups.setdefault(
                "/".join(new.split("/")[:4]) if new.count("/") > 3 else new.rsplit("/", 1)[0] or new, Counter()
            )[kind] += 1
        rows.append(
            {
                "surface": spec["id"],
                "qualified_revision": parts_out[0]["qualified_revision"],
                "qualification_record": chosen["path"] if chosen else None,
                "record_candidates": recs,
                "parts": parts_out,
                "path_set": {"files": pf_all, "dirs": pd_all, "count_files": len(pf_all)},
                "delta": {
                    "base": BASE,
                    "changed_by_kind": dict(sorted(Counter(c[2] for c in ch).items())),
                    "changed_paths": [f"{c[1]} {c[2]} {c[3] + ' -> ' if c[3] else ''}{c[0]}" for c in ch],
                    "groups": {k: dict(sorted(v.items())) for k, v in sorted(groups.items())},
                    "commit_count": len(spec["_commits"]),
                    "commits": [f"{h} {s}" for h, s in list(spec["_commits"].items())[:200]],
                    "gate_files_changed": sorted(f"{s} {p}" for p, s in spec["_gate"]),
                },
                **{k: v for k, v in judge.get(spec["id"], {}).items()},
            }
        )
        for k in ("_sets", "_commits", "_gate"):
            spec.pop(k, None)
    return {
        "item": "ECS-S5-30",
        "base": BASE,
        "surface_count": len(rows),
        "ebh_counting": "EBH-5/6/7 is one surface (one CAMPAIGN_C_LAYER_IDS entry, one row) with three parts.",
        "rows": rows,
    }


def problems(doc: dict) -> list[str]:
    errs = []
    names = [r.get("surface") for r in doc.get("rows", [])]
    want = [s["id"] for s in SURFACES]
    if sorted(names) != sorted(want):
        errs.append(f"surfaces differ: missing={sorted(set(want) - set(names))} extra={sorted(set(names) - set(want))}")
    for r in doc.get("rows", []):
        sid = r.get("surface")
        for k in REQUIRED:
            if r.get(k) in (None, "", [], {}):
                errs.append(f"{sid}: field {k} missing or empty")
        if r.get("class") not in CLASSES:
            errs.append(f"{sid}: class {r.get('class')!r} is not one of {CLASSES}")
        kinds = r.get("delta", {}).get("changed_by_kind", {})
        if r.get("class") == "NO_PRODUCT_DELTA" and set(kinds) - {"textual", "record_text"}:
            errs.append(f"{sid}: NO_PRODUCT_DELTA with behaviour-bearing delta {kinds}")
        if r.get("class") == "TARGETED_REPLAY" and not r.get("replay_or_owner", {}).get("files"):
            errs.append(f"{sid}: TARGETED_REPLAY names no test files")
        if r.get("class") == "FULL_REQUAL_REQUIRED" and not (
            r.get("replay_or_owner", {}).get("owner") or r.get("replay_or_owner", {}).get("missing_input")
        ):
            errs.append(f"{sid}: FULL_REQUAL_REQUIRED names no owner or missing input")
        for p in r.get("parts", []):
            if p.get("qualified_revision_type") != "commit" or not p.get("ancestor_of_base"):
                errs.append(f"{sid}: part {p.get('part')} revision is not a commit ancestor of the base")
    return errs


def main(argv: list[str]) -> int:
    doc = build()
    if "--write" in argv:
        OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {OUT.name}: {doc['surface_count']} rows")
    elif "--check" in argv:
        on_disk = json.loads(OUT.read_text(encoding="utf-8"))
        if on_disk != doc:
            bad = [r["surface"] for r, d in zip(doc["rows"], on_disk.get("rows", [])) if r != d] or ["structure"]
            print("CHECK FAILED: committed file differs from recomputation:", ", ".join(bad), file=sys.stderr)
            return 1
    else:
        print(__doc__)
        return 2
    errs = problems(doc)
    for e in errs:
        print("PROBLEM:", e, file=sys.stderr)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
