# ruff: noqa: E501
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
    "binding",
    "second_level_check",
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
                # F4: governance, policy and continuation modules the gates reach only by behaviour (no import of
                # their path), and (F9) the CI workflow that runs the governance suites.
                # V2-3: the whole governance and policy trees (every module, not a named subset) and the contract tree
                # for governance.
                r"^intergrax/(runtime/(governance|policy)/|contracts/governance/)"
                r"|^intergrax/contracts/execution_continuation\.py$|^\.github/workflows/unit-tests\.yml$",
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
                # F2: the 7 dup_x gates, the rw_own05 resolver guard and the two census helpers that the dup_x gates
                # import from other qualification directories.
                r"^tests/(qualification/dup_x/|.*test_rw_own05_duplicate_mechanisms"
                r"|qualification/ebh_6/_closed_world_discovery"
                r"|qualification/trace_x/_trace_x_p4_production_composition_registry)",
                # F4: the check script, the deleted Tier-2 search resolver, the Tier-3 host factories, the shared
                # wiring modules and the two LLM resolvers (canonical and facade) that the duplicate census counts.
                r"^scripts/.*check_dependency_ownership|^agents/[^/]+/search_provider_resolver\.py$"
                r"|^applications/[^/]+/host/factory\.py$|^intergrax/applications/_shared/[^/]*_wiring\.py$"
                r"|^intergrax/(runtime/wiring|applications/_shared)/llm_resolver\.py$"
                # V2-3: every wiring, composition and registry module of the product roots (the duplicate census counts
                # these composition and registry mechanisms); test directories inside the roots are not product code.
                r"|^(intergrax|agents|applications)/(?!.*/tests/)[^\n]*(wiring|composition|registry)[^/]*\.py$",
            )
        ],
    },
    {
        "id": "COMPAT-X",
        "records": [
            Q + "COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md",
            Q + "enterprise_campaign/ECS-S2-01/REPIN_2.md",
        ],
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
                # F9: the workflows that run the ent_audit_x gates and the debt register are part of the surface.
                r"^(intergrax/platform/enterprise_audit/|scripts/enterprise_audit/|\.github/workflows/enterprise-)",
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
                r"^(intergrax|applications)/.*mcp_(application_server|server_engine|harness_principal|catalog_tools|server_definition)"
                # F4: modules the gates reach by behaviour: shared mcp_* and fastapi_mcp, the definition contract,
                # the exporter, the result bounds and the eight application servers.
                r"|^intergrax/(applications/_shared/(mcp_[^/]*|fastapi_mcp)|contracts/mcp_server_definition"
                r"|tools/(exporters/mcp|mcp_result_bounds))\.py$|^applications/[^/]+/mcp/(server|__init__)\.py$",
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


DOC_EXT = (".md", ".txt", ".rst")
READ_ROOTS = ("intergrax", "agents", "applications", "scripts", "tests", ".github", "pyproject.toml")
_READERS: dict[str, list[str]] = {}


def doc_readers(path: str) -> list[str]:
    """V2-2: the role of a document. A non-empty result means the document is shipped, copied or read by code or a gate
    (so it is product content); an empty result means that no tracked code or gate names it (record text).

    Shipped: every document under `intergrax/` (the package tree: templates and packaged text). Read: the file stem is
    named by a tracked code or configuration file (not a document) of the roots at the pinned base. A stem match is
    deliberately broad (a generic name such as README is matched by every reader of README): when the role cannot be
    separated from a reader, the document is not record text.
    """
    if path.startswith("intergrax/"):
        return ["shipped: document inside the intergrax package tree (template or packaged text)"]
    stem = Path(path).stem
    if stem not in _READERS:
        out = git("grep", "-F", "-l", "-e", stem, BASE, "--", *READ_ROOTS, ":!*.md", ":!*.txt", ":!*.rst")
        _READERS[stem] = sorted(ln.split(":", 1)[1] for ln in out.splitlines() if ":" in ln)
    return [f"read: stem {stem!r} is named by {p}" for p in _READERS[stem][:3]]


def change_kind(blobs: Blobs, qrev: str, status: str, old: str, new: str, new_rev: str = BASE) -> str:
    if status == "A":
        return "added"
    if status == "D":
        return "deleted"
    a, b = blobs.get(qrev, old), blobs.get(new_rev, new)
    if a is None or b is None:
        return "behaviour"
    if a == b and old == new:
        return "unchanged"
    if new.endswith(DOC_EXT):
        # V2-2: by role, not by extension.
        kind = "document_read" if doc_readers(new) else "record_text"
    elif new.endswith(".py"):
        na, nb = _norm(a), _norm(b)
        kind = "unchanged" if a == b else "textual" if na is not None and na == nb else "behaviour"
    else:
        kind = "unchanged" if a == b else "data"
    if old != new and kind in ("unchanged", "textual", "record_text", "document_read"):
        # V2-1: any rename (byte-equal or reformatted, text or document) changes the import or load path: it is `moved`,
        # never below a byte-equal move. A rename with a behaviour or data change keeps that stronger kind.
        return "moved"
    return kind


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


BEHAVIOUR_BEARING = ("added", "behaviour", "data", "deleted", "document_read", "moved")
WINDOW_OLD, WINDOW_NEW = "4dc76c0ea", "4cc2afcb9"  # the 962-path replay window of B2 (ECS-S2-03 REPLAY_REPIN_WINDOW)
PATH_REQ = Q + "enterprise_campaign/ECS-S5-36/PATH_REQUALIFICATION.json"
B2_OUT = HERE / "B2_PATH_CLASSIFICATION.json"
_TEST_FROM = re.compile(r"^[ \t]*from[ \t]+(tests(?:\.\w+)*)[ \t]+import[ \t]+(\([^)]*\)|[^\n]*)", re.M)
_TEST_IMPORT = re.compile(r"^[ \t]*import[ \t]+(tests(?:\.\w+)+)", re.M)
_REL_FROM = re.compile(r"^[ \t]*from[ \t]+(\.+)(\w+(?:\.\w+)*)?[ \t]+import[ \t]+(\([^)]*\)|[^\n]*)", re.M)


def _module_files(parts: list[str], names: list[str], files: set[str]) -> set[str]:
    base = "/".join(parts)
    found = {c for c in (base + ".py", base + "/__init__.py") if c in files}
    for n in names:
        found |= {c for c in (f"{base}/{n}.py", f"{base}/{n}/__init__.py") if c in files}
    return found


def test_imports(text: str, here: str, files: set[str]) -> set[str]:
    """Absolute `tests.` imports and relative imports of one file, resolved to tracked files."""
    out: set[str] = set()
    for m in _TEST_FROM.finditer(text):
        out |= _module_files(m.group(1).split("."), re.findall(r"\w+", m.group(2)), files)
    for m in _TEST_IMPORT.finditer(text):
        out |= _module_files(m.group(1).split("."), [], files)
    pkg = here.split("/")[:-1]
    for m in _REL_FROM.finditer(text):
        up = len(m.group(1)) - 1
        base = pkg[: len(pkg) - up] if up else pkg
        mod = m.group(2).split(".") if m.group(2) else []
        out |= _module_files(base + mod, re.findall(r"\w+", m.group(3)), files)
    return out


def reach(blobs: Blobs, files: set[str], dirs: set[str], starts: list[str]) -> tuple[set[str], set[str]]:
    """Static import closure (test imports, conftest/__init__ chain, product imports and path literals)."""
    stack: list[str] = []
    for s in starts:
        if s in files:
            stack.append(s)
        elif s.rstrip("/") in dirs:
            stack += [f for f in files if f.startswith(s.rstrip("/") + "/")]
    seen: set[str] = set()
    rdirs: set[str] = set()
    while stack and len(seen) < 30000:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        # conftest and package __init__ files are not followed: every test would then reach what the shared
        # conftest imports, and any witness, however irrelevant, would cover it.
        if not f.endswith(".py"):
            continue
        data = blobs.get(BASE, f)
        if data is None:
            continue
        text = data.decode("utf-8", "replace")
        rf, rd = resolve_refs(text, files, dirs)
        stack += [x for x in rf if x not in seen]
        rdirs |= rd
        stack += [x for x in test_imports(text, f, files) if x not in seen]
    return seen, rdirs


def witness_check(
    blobs: Blobs, files: set[str], dirs: set[str], witness: list[str], changed: list[tuple], gate_changed: set
) -> dict:
    """Does the static closure of the witness files contain every behaviour-bearing changed path of the surface?"""
    present = [w for w in witness if w in files or w.rstrip("/") in dirs]
    seen, rdirs = reach(blobs, files, dirs, present)
    bearing = [c for c in changed if c[2] in BEHAVIOUR_BEARING]
    uncovered = sorted(
        c[0] for c in bearing if not (c[0] in seen and c[2] != "deleted") and not any(c[0].startswith(d) for d in rdirs)
    )
    return {
        "method": "static import closure of the witness files (absolute and relative test imports, conftest and "
        "__init__ chain, product imports, product path literals); a directory reference covers the directory",
        "witness_files": list(witness),
        "missing_files": sorted(set(witness) - set(present)),
        "closure_files": len(seen),
        "closure_dirs": sorted(rdirs),
        "behaviour_bearing_changed": len(bearing),
        "uncovered_count": len(uncovered),
        "uncovered_examples": uncovered[:15],
        "covers_every_behaviour_delta": bool(present) and not uncovered,
        "changed_gate_files_in_closure": sorted(p for p, _ in gate_changed if p in seen),
    }


def second_level(
    blobs: Blobs, files: set[str], dirs: set[str], pf: set[str], pd: set[str], anchors: list, diff: list, qrev: str
) -> dict:
    """F4: one more import level from the path-set files; report modules reached that the set does not contain."""
    reached: set[str] = set()
    for f in sorted(pf):
        if f.endswith(".py"):
            data = blobs.get(BASE, f)
            if data is not None:
                reached |= resolve_refs(data.decode("utf-8", "replace"), files, dirs)[0]
    extra = {
        r
        for r in reached
        if r not in pf and not any(r.startswith(d) for d in pd) and not any(a and re.search(a, r) for a in anchors)
    }
    by_new = {new: (st, old) for st, old, new in diff}
    kinds: Counter = Counter()
    examples, beyond = [], []
    for r in sorted(extra):
        if r in by_new:
            st, old = by_new[r]
            k = change_kind(blobs, qrev, st, old, r)
            if k != "unchanged":
                kinds[k] += 1
                beyond.append(f"{st} {k} {r}")
                if k in BEHAVIOUR_BEARING and len(examples) < 15:
                    examples.append(f"{st} {k} {r}")
    return {
        "method": "import-only resolution (from/import of intergrax, agents, applications and path literals) one level "
        "beyond the path-set files, at the pinned base, against the diff of the first part's revision",
        "path_set_files_examined": sum(1 for f in pf if f.endswith(".py")),
        "modules_reached_beyond_set": len(extra),
        "changed_by_kind": dict(sorted(kinds.items())),
        "behaviour_bearing_changed": sum(v for k, v in kinds.items() if k in BEHAVIOUR_BEARING),
        "examples": examples,
        "changed_beyond_set": beyond,
        "not_proven": "dynamic imports, string-registered modules, entry-point or plugin discovery, files read by "
        "path from data, and imports deeper than one level are not resolved",
    }


def b1_unscoped(blobs: Blobs, files: set[str]) -> dict:
    """B1: product paths changed after the window end (4cc2afcb9) that no replay-window ledger names (static)."""
    ledger = sorted(
        f
        for f in files
        if f.startswith("tests/qualification/roadmap_replay_x/")
        and f.endswith(".py")
        and re.search(r"prod_delta|scoped_regression|ec03", f)
    )
    named: set[str] = set()
    for f in ledger:
        named |= set(
            re.findall(
                r"[\"']((?:intergrax|agents|applications)/[A-Za-z0-9_/.\-]+)[\"']",
                blobs.get(BASE, f).decode("utf-8", "replace"),
            )
        )
    after = [
        ln.split("\t")[-1]
        for ln in git(
            "diff", "--name-status", "-M", f"{WINDOW_NEW}..{BASE}", "--", "intergrax", "agents", "applications"
        ).splitlines()
    ]
    unscoped = sorted(p for p in after if p not in named)
    return {
        "method": "path strings in the ledger files vs `git diff --name-status -M 4cc2afcb9..BASE`; a static string match, "
        "not the gate: the gate itself was not run",
        "ledger_files": ledger,
        "paths_after_window_end": len(after),
        "named_in_ledgers": len(named),
        "unscoped_paths": unscoped,
        "sqlite_provider_invocation_store_named": "intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py"
        in named,
        "e62ffb538_is_ancestor_of_base": git_ok("merge-base", "--is-ancestor", "e62ffb538", BASE),
    }


def b2_classify(blobs: Blobs, files: set[str], closures: dict[str, list]) -> dict:
    """B2: classify every path of the 962-path window by surface and change kind (machine-readable, no UNKNOWN)."""
    old_rev = git("rev-parse", "--verify", WINDOW_OLD + "^{commit}").strip()
    new_rev = git("rev-parse", "--verify", WINDOW_NEW + "^{commit}").strip()
    req = json.loads(git("show", f"{BASE}:{PATH_REQ}"))
    state = {r["path"]: r for r in req["rows"]}
    rows = []
    for line in git(
        "diff", "--name-status", "-M", old_rev, new_rev, "--", "intergrax", "agents", "applications"
    ).splitlines():
        f = line.split("\t")
        st, old, new = f[0][0], f[1], f[-1]
        kind = change_kind(blobs, old_rev, st, old, new, new_rev)
        surf = sorted(
            sid
            for sid, cl in closures.items()
            if any(
                p in pf or any(p.startswith(d) for d in pd) or bool(a and re.search(a, p))
                for pf, pd, a in cl
                for p in (new, old)
            )
        )
        if kind in ("textual", "record_text", "unchanged"):
            cls, basis = "NO_PRODUCT_DELTA", f"change kind {kind}: AST equal after docstring removal, or text only"
        else:
            cls = "FULL_REQUAL_REQUIRED"
            basis = (
                f"change kind {kind} inside the path set of {', '.join(surf)}"
                if surf
                else f"change kind {kind}; no surface path set contains it, and the path sets under-approximate (F4), so no exclusion is proven"
            )
        r = state.get(new, {})
        extra = {"document_readers": doc_readers(new)} if new.endswith(DOC_EXT) and st not in ("A", "D") else {}
        rows.append(
            {
                "path": new,
                "old_path": old if old != new else "",
                "window_status": st,
                "change_kind": kind,
                "surfaces": surf,
                "class": cls,
                "basis": basis,
                "evidence_state": r.get("state", "NOT_IN_PATH_REQUALIFICATION"),
                **extra,
            }
        )
    rows.sort(key=lambda r: r["path"])
    cc = Counter(r["class"] for r in rows)
    return {
        "item": "ECS-S5-30",
        "blocker": "B2",
        "base": BASE,
        "window": {
            "old": old_rev,
            "new": new_rev,
            "source": PATH_REQ.split("/")[-2]
            + "/PATH_REQUALIFICATION.json (rows) and ECS-S2-03/REPLAY_REPIN_WINDOW.json",
        },
        "rule": "textual change (AST equal after docstring removal, no rename) or record_text change (a document that no shipped, copied "
        "or read role covers, see document_readers): NO_PRODUCT_DELTA; added, deleted, moved (any rename, byte-equal or reformatted), "
        "behaviour, data or document_read (a document under intergrax/ or named by tracked code or a gate) change: FULL_REQUAL_REQUIRED. "
        "No row is TARGETED_REPLAY: no surface has a TARGETED_REPLAY class at this base, and a path is not lowered for cost. "
        "evidence_state is carried from ECS-S5-36 PATH_REQUALIFICATION.json and does not change the class.",
        "state": "CLASSIFIED; replay and evidence still OPEN (this file does not close B2)",
        "path_count": len(rows),
        "matches_path_requalification_paths": sorted(state) == sorted(r["path"] for r in rows),
        "totals_by_class": dict(sorted(cc.items())),
        "totals_by_change_kind": dict(sorted(Counter(r["change_kind"] for r in rows).items())),
        "totals_by_evidence_state": dict(sorted(Counter(r["evidence_state"] for r in rows).items())),
        "totals_by_class_and_state": dict(sorted(Counter(f"{r['class']}|{r['evidence_state']}" for r in rows).items())),
        "without_surface": sum(1 for r in rows if not r["surfaces"]),
        "rows": rows,
    }


def build(only: list[str] | None = None, judge_override: dict | None = None, b2_out: dict | None = None) -> dict:
    files = set(git("ls-tree", "-r", "--name-only", BASE).splitlines())
    dirs = {"/".join(f.split("/")[:i]) for f in files for i in range(1, len(f.split("/")))}
    blobs = Blobs()
    qcache: dict[str, tuple[list, dict]] = {}
    jdoc = json.loads(JUDGE.read_text(encoding="utf-8"))
    judge = jdoc["surfaces"]
    for sid, over in (judge_override or {}).items():
        judge[sid] = {**judge.get(sid, {}), **over}
    closures: dict[str, list] = {}
    rows = []
    bound_paths: set[str] = set()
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
                bound_paths |= {c[0], c[3]}
            spec.setdefault("_sets", []).append((sorted(pf), sorted(pd)))
            spec.setdefault("_anchors", []).append(anchor_re)
            spec.setdefault("_diff0", diff if "_diff0" not in spec else spec["_diff0"])
            spec.setdefault("_qrev0", qrev)
            closures.setdefault(spec["id"], []).append((frozenset(pf), tuple(pd), anchor_re))
            spec.setdefault("_commits", {}).update(dict(commits))
            spec.setdefault("_gate", set()).update(gate_changed)
        recs, texts = [], {}
        for r in spec["records"]:
            texts[r] = git("show", f"{BASE}:{r}")
            recs.append(
                {
                    "path": r,
                    "exists": bool(texts[r]),
                    "names_revision": any(p[1][:9] in texts[r] for p in spec["parts"]),
                }
            )
        chosen = next((r for r in recs if r["names_revision"]), None)
        for po in parts_out:
            po["record_naming_revision"] = next(
                (r for r, t in texts.items() if po["qualified_revision"][:9] in t), None
            )
        pf_all = sorted({f for s in spec["_sets"] for f in s[0]})
        pd_all = sorted({d for s in spec["_sets"] for d in s[1]})
        ch = sorted(merged.values())
        sl = second_level(
            blobs, files, dirs, set(pf_all), set(pd_all), spec["_anchors"], spec["_diff0"], spec["_qrev0"]
        )
        jrow = judge.get(spec["id"], {})
        roa = jrow.get("replay_or_owner", {})
        wit = roa.get("files") if jrow.get("class") == "TARGETED_REPLAY" else roa.get("first_step_files")
        wcheck = witness_check(blobs, files, dirs, wit, ch, spec["_gate"]) if wit else None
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
                "second_level_check": sl,
                "witness_check": wcheck,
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
        for k in ("_sets", "_commits", "_gate", "_anchors", "_diff0", "_qrev0"):
            spec.pop(k, None)
    blockers = {k: dict(v) for k, v in jdoc.get("blockers", {}).items()}
    unbound: list[dict] = []
    if only is None:
        # V2-6: every changed workflow or repository-management file of any part's diff that no surface binds is listed with a reason.
        why = jdoc.get("unbound_changes", {})
        names = {
            new
            for diff, _log in qcache.values()
            for _st, old, new in diff
            if (new.startswith(".github/") or new.endswith("CODEOWNERS"))
            and new not in bound_paths
            and old not in bound_paths
        }
        unbound = [{"path": n, "reason": why.get(n)} for n in sorted(names)]
    if only is None:
        b2 = b2_classify(blobs, files, closures)
        if b2_out is not None:
            b2_out.update(b2)
        if "B2" in blockers:
            blockers["B2"]["computed"] = {k: b2[k] for k in b2 if k not in ("rows", "item", "base")}
        if "B1" in blockers:
            blockers["B1"]["computed"] = b1_unscoped(blobs, files)
    return {
        "item": "ECS-S5-30",
        "base": BASE,
        "surface_count": len(rows),
        "ebh_counting": "EBH-5/6/7 is one surface (one CAMPAIGN_C_LAYER_IDS entry, one row) with three parts.",
        "class_counts": dict(sorted(Counter(r.get("class", "UNKNOWN") for r in rows).items())),
        "blockers": blockers if only is None else {},
        "unbound_changes": unbound,
        "rows": rows,
    }


def problems(doc: dict, partial: bool = False) -> list[str]:
    """Class rules. partial=True checks rows of a single-surface build (no 18-surface and blocker checks)."""
    errs = []
    names = [r.get("surface") for r in doc.get("rows", [])]
    want = [s["id"] for s in SURFACES]
    if not partial and sorted(names) != sorted(want):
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
        if r.get("class") == "TARGETED_REPLAY":
            wc = r.get("witness_check") or {}
            if not r.get("replay_or_owner", {}).get("files"):
                errs.append(f"{sid}: TARGETED_REPLAY names no test files")
            if not r.get("replay_or_owner", {}).get("mechanical_claim"):
                errs.append(f"{sid}: TARGETED_REPLAY states no mechanical claim")
            if wc.get("missing_files"):
                errs.append(f"{sid}: TARGETED_REPLAY witness files missing at the base: {wc['missing_files']}")
            if not wc.get("covers_every_behaviour_delta"):
                errs.append(
                    f"{sid}: TARGETED_REPLAY witness does not reach {wc.get('uncovered_count')} behaviour-bearing "
                    f"changed paths (for example {wc.get('uncovered_examples', [])[:3]})"
                )
            if r.get("replay_or_owner", {}).get("open_preconditions"):
                errs.append(
                    f"{sid}: TARGETED_REPLAY while preconditions are open: {r['replay_or_owner']['open_preconditions'][:2]}"
                )
            if wc.get("changed_gate_files_in_closure") and not r.get("replay_or_owner", {}).get("gate_change_review"):
                errs.append(
                    f"{sid}: TARGETED_REPLAY witness closure contains changed gate files and no gate_change_review"
                )
        if r.get("class") != "FULL_REQUAL_REQUIRED" and r.get("second_level_check", {}).get(
            "behaviour_bearing_changed"
        ):
            errs.append(
                f"{sid}: {r['class']} while {r['second_level_check']['behaviour_bearing_changed']} behaviour-bearing changed "
                "modules are reached beyond the path set (the set under-approximates)"
            )
        binding = r.get("binding") or {}
        if binding.get("strength") not in ("STRONG", "WEAK") or not binding.get("why"):
            errs.append(f"{sid}: binding strength (STRONG or WEAK) and why are required")
        if r.get("class") == "NO_PRODUCT_DELTA" and binding.get("strength") != "STRONG":
            errs.append(f"{sid}: NO_PRODUCT_DELTA over a WEAK qualified-revision binding")
        for p in r.get("parts", []):
            if not p.get("record_naming_revision") and p.get("part") not in r.get("unbound_parts", []):
                errs.append(
                    f"{sid}: part {p.get('part')} has no record that names its revision and is not disclosed in unbound_parts"
                )
        if r.get("class") == "FULL_REQUAL_REQUIRED" and not (
            r.get("replay_or_owner", {}).get("owner_task") or r.get("replay_or_owner", {}).get("owner_task_missing")
        ):
            errs.append(f"{sid}: FULL_REQUAL_REQUIRED names neither an owner task nor a stated missing task")
        if r.get("class") == "FULL_REQUAL_REQUIRED" and not (
            r.get("replay_or_owner", {}).get("owner") or r.get("replay_or_owner", {}).get("missing_input")
        ):
            errs.append(f"{sid}: FULL_REQUAL_REQUIRED names no owner or missing input")
        for p in r.get("parts", []):
            if p.get("qualified_revision_type") != "commit" or not p.get("ancestor_of_base"):
                errs.append(f"{sid}: part {p.get('part')} revision is not a commit ancestor of the base")
    if not partial:
        for u in doc.get("unbound_changes", []):
            if not u.get("reason"):
                errs.append(f"unbound change {u.get('path')} (no surface binds it) has no stated reason")
        bl = doc.get("blockers", {})
        for k in ("B1", "B2", "B6"):
            b = bl.get(k)
            if not b:
                errs.append(f"blocker {k} has no state record")
            elif b.get("state") not in BLOCKER_STATES or not b.get("owner") or not b.get("not_done"):
                errs.append(
                    f"blocker {k}: state must be one of {BLOCKER_STATES}, with an owner and a not_done statement"
                )
        c = bl.get("B2", {}).get("computed", {})
        if c and (
            c.get("path_count") != sum(c.get("totals_by_class", {}).values())
            or "UNKNOWN" in c.get("totals_by_class", {})
            or c.get("matches_path_requalification_paths") is not True
        ):
            errs.append(
                "B2 classification: path count, class totals or the path set of PATH_REQUALIFICATION.json differ"
            )
        if bl.get("B1", {}).get("computed", {}).get("unscoped_paths") or bl.get("B6", {}).get("state") != "CLOSED":
            for r in doc.get("rows", []):
                if r.get("surface") == "ROADMAP-REPLAY-X" and r.get("class") != "FULL_REQUAL_REQUIRED":
                    errs.append(
                        "ROADMAP-REPLAY-X below FULL_REQUAL_REQUIRED while B1 has unscoped paths or B6 is not closed"
                    )
        counts = Counter(r.get("class") for r in doc.get("rows", []))
        if doc.get("class_counts") and doc["class_counts"] != dict(sorted(counts.items())):
            errs.append("class_counts differ from the rows")
    return errs


BLOCKER_STATES = ("OPEN", "CLASSIFIED_REPLAY_OPEN", "NOT_REPAIRABLE_IN_THIS_SCOPE")


def diff_keys(fresh: object, disk: object, prefix: str = "", limit: int = 30) -> list[str]:
    """V2-7: dotted paths of the differing values (rows are keyed by surface, B2 rows by path)."""
    out: list[str] = []

    def walk(a: object, b: object, at: str) -> None:
        if len(out) >= limit or a == b:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    out.append(f"{at}{k} ({'missing on disk' if k not in b else 'missing in recomputation'})")
                else:
                    walk(a[k], b[k], f"{at}{k}.")
        elif isinstance(a, list) and isinstance(b, list):
            key = (
                "surface"
                if a and isinstance(a[0], dict) and "surface" in a[0]
                else "path"
                if a and isinstance(a[0], dict) and "path" in a[0]
                else None
            )
            if key and all(isinstance(x, dict) and key in x for x in a + b):
                ma, mb = {x[key]: x for x in a}, {x[key]: x for x in b}
                for k in sorted(set(ma) | set(mb)):
                    if k not in ma or k not in mb:
                        out.append(f"{at}[{k}] ({'missing on disk' if k not in mb else 'missing in recomputation'})")
                    else:
                        walk(ma[k], mb[k], f"{at}[{k}].")
            else:
                sym = sorted({str(x)[:70] for x in a} ^ {str(x)[:70] for x in b})[:3]
                out.append(f"{at.rstrip('.')} (list differs: {len(a)} recomputed, {len(b)} on disk; for example {sym})")
        else:
            out.append(f"{at.rstrip('.')} (recomputed {str(a)[:60]!r}, on disk {str(b)[:60]!r})")

    walk(fresh, disk, prefix)
    return out


def check_message(doc: dict, on_disk: dict, b2: dict, b2_disk: dict) -> str:
    lines = ["CHECK FAILED: committed file differs from recomputation. Differing values:"]
    lines += [f"  {OUT.name}: {k}" for k in diff_keys(doc, on_disk)]
    lines += [f"  {B2_OUT.name}: {k}" for k in diff_keys(b2, b2_disk)]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    b2: dict = {}
    doc = build(b2_out=b2)
    if "--write" in argv:
        OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        B2_OUT.write_text(json.dumps(b2, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {OUT.name}: {doc['surface_count']} rows; {B2_OUT.name}: {b2['path_count']} paths")
    elif "--check" in argv:
        on_disk = json.loads(OUT.read_text(encoding="utf-8"))
        b2_disk = json.loads(B2_OUT.read_text(encoding="utf-8"))
        if on_disk != doc or b2_disk != b2:
            print(check_message(doc, on_disk, b2, b2_disk), file=sys.stderr)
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
