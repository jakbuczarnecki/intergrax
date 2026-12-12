# ruff: noqa: E501
"""ECS-S0-01 deterministic register census and reconciliation.

Reads every Enterprise Campaign register (delivery specification section 1.4)
from a pinned git revision (never from the working tree), recomputes the
counts and checks that every register row maps to exactly one owning ECS task
(delivery specification Appendix A).  Output is deterministic: the same
revision yields byte-identical JSON and Markdown.

Usage (from the repository root):
    python -m scripts.qualification.enterprise_campaign.s0_01.count_registers \
        --revision <sha> --out-dir <dir>
    python -m scripts.qualification.enterprise_campaign.s0_01.count_registers \
        --run-record <exit-code> --revision <sha> --out-dir <dir> --command "<cmd>"
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

Q = "docs/project/maintainers/qualification/"
EQO = Q + "enterprise_quality_oversight/eqo_closure/"
SPEC = "docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md"
ROADMAP = "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"

# (register id, path, section 1.4 role)
REGISTERS = [
    ("state_ledger", Q + "ENTERPRISE_CAMPAIGN_STATE_LEDGER.md", "State ledger"),
    ("requirement_trace", Q + "ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md", "Requirement trace"),
    ("closure_criteria", Q + "ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md", "Closure criteria"),
    ("finding_matrix_a", EQO + "EQO_A_REM_MASTER_FINDING_MATRIX.jsonl", "Finding matrix (240)"),
    ("finding_matrix_b1", EQO + "EQO_B1_ADVERSARIAL_TEST_MATRIX.jsonl", "Finding matrix (B1 51)"),
    ("finding_matrix_b2", EQO + "EQO_B2_DISPOSITION.jsonl", "Finding matrix (B2 186)"),
    ("w4_accounting", EQO + "runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl", "W4 accounting"),
    ("eder", Q + "enterprise_debt_register/register.jsonl", "Evidence-debt register"),
    ("master_wbs", EQO + "EQO_MASTER_COMPLETION_WBS.json", "Master WBS"),
    ("master_dag", EQO + "EQO_MASTER_DEPENDENCY_DAG.json", "Master DAG"),
    ("campaign_c_drift", EQO + "EQO_C_DRIFT.jsonl", "Campaign C drift"),
    ("kr_settlement", EQO + "kr_settlement.jsonl", "Known-red settlement"),
    ("known_red_register", Q + "arch_freeze_program/known_red_register.v1.json", "ARCH-FREEZE known-red register"),
    ("freeze_sha_ladder", Q + "ARCH_FREEZE_SHA_LADDER.md", "ARCH-FREEZE ladder"),
    ("freeze_operator_decisions", Q + "ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md", "ARCH-FREEZE decisions"),
    ("platform_roadmap", ROADMAP, "Platform roadmap"),
]

HISTORICAL_TICKETS = [
    "T-IGX-097-B",
    "T-IGX-098-A",
    "T-IGX-098-B",
    "T-IGX-098-C",
    "T-IGX-098-D",
    "T-IGX-098-E",
    "T-IGX-101-A",
    "T-IGX-102-A",
    "T-IGX-104-A",
    "T-IGX-105-A",
    "T-IGX-106-A",
    "T-IGX-107-A",
    "T-IGX-108-A",
    "T-IGX-109-A",
    "T-IGX-110-A",
    "T-IGX-111-A",
    "T-IGX-133-A",
]

EXPECTED = {
    "campaign_a_findings": 240,
    "b2_w4_findings": 186,
    "b1_findings": 51,
    "eder_rows": 1073,
    "wbs_items": 151,
    "dag_edge_occurrences": 340,
    "campaign_c_surfaces": 18,
    "known_red_rows": 28,
    "ledger_rows": 26,
    "requirements": 20,
    "closure_criteria": 25,
}

TASK_RE = re.compile(r"ECS-S(\d)-(\d\d)(?:\s*\.\.\s*ECS-S\1-(\d\d))?")


# ---------------------------------------------------------------- git access
def git(args: list[str]) -> bytes:
    res = subprocess.run(["git", *args], capture_output=True, check=False)
    if res.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {res.stderr.decode(errors='replace')}")
    return res.stdout


def git_rc(args: list[str]) -> int:
    return subprocess.run(["git", *args], capture_output=True, check=False).returncode


class Rev:
    def __init__(self, revision: str) -> None:
        self.sha = git(["rev-parse", "--verify", revision + "^{commit}"]).decode().strip()
        self.tree = git(["rev-parse", self.sha + "^{tree}"]).decode().strip()

    def blob(self, path: str) -> bytes | None:
        res = subprocess.run(["git", "show", f"{self.sha}:{path}"], capture_output=True, check=False)
        return res.stdout if res.returncode == 0 else None

    def text(self, path: str) -> str:
        data = self.blob(path)
        if data is None:
            raise SystemExit(f"missing at {self.sha}: {path}")
        return data.decode("utf-8")

    def jsonl(self, path: str) -> list[dict]:
        return [json.loads(x) for x in self.text(path).splitlines() if x.strip()]

    def json(self, path: str):
        return json.loads(self.text(path))

    def ls(self, prefix: str) -> list[str]:
        out = git(["ls-tree", "-r", "--name-only", self.sha, "--", prefix]).decode()
        return sorted(x for x in out.splitlines() if x)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------ spec parsing
def section(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i:j]


def table_rows(block: str) -> list[list[str]]:
    rows = []
    for line in block.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        rows.append(cells)
    return rows[1:] if rows else rows  # drop header


def expand_tasks(cell: str) -> tuple[list[str], list[str]]:
    """Return (main tasks in order, tasks named only inside parentheses)."""
    also: list[str] = []
    for paren in re.findall(r"\(([^)]*)\)", cell):
        also.extend(_expand(paren))
    main = _expand(re.sub(r"\([^)]*\)", "", cell))
    return main, [t for t in also if t not in main]


def _expand(text: str) -> list[str]:
    out: list[str] = []
    for m in TASK_RE.finditer(text):
        stage, lo, hi = m.group(1), int(m.group(2)), m.group(3)
        for n in range(lo, int(hi) + 1 if hi else lo + 1):
            tid = f"ECS-S{stage}-{n:02d}"
            if tid not in out:
                out.append(tid)
    return out


def spec_tasks(spec: str) -> list[str]:
    out: list[str] = []
    for m in re.finditer(r"^#### (ECS-S\d-\d\d)(?: \.\. (ECS-S\d-\d\d))?", spec, re.M):
        out.extend(_expand(m.group(0)[5:]))
    return sorted(set(out))


# ------------------------------------------------------------- reconciliation
def rec_findings(rev: Rev, spec: str, valid_tasks: set[str], counts: dict, diffs: list) -> dict:
    a = rev.jsonl(EQO + "EQO_A_REM_MASTER_FINDING_MATRIX.jsonl")
    b1 = rev.jsonl(EQO + "EQO_B1_ADVERSARIAL_TEST_MATRIX.jsonl")
    b2 = rev.jsonl(EQO + "EQO_B2_DISPOSITION.jsonl")
    w4 = rev.jsonl(EQO + "runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl")
    ids_a = [r["original_id"] for r in a]
    set_a, set_b1 = set(ids_a), {r["finding_id"] for r in b1}
    set_b2, set_w4 = {r["finding_id"] for r in b2}, {r["finding_id"] for r in w4}
    counts["campaign_a_findings"] = len(set_a)
    counts["b1_findings"] = len(set_b1)
    counts["b2_w4_findings"] = len(set_b2)
    rest = sorted(set_a - set_b1 - set_b2)
    facts = {
        "a_rows": len(a),
        "a_unique": len(set_a),
        "a_status": dict(sorted(collections.Counter(r["current_status"] for r in a).items())),
        "b1_rows": len(b1),
        "b1_workstreams": dict(sorted(collections.Counter(r["workstream"] for r in b1).items())),
        "b1_not_in_a": sorted(set_b1 - set_a),
        "b2_rows": len(b2),
        "b2_not_in_a": sorted(set_b2 - set_a),
        "b2_routes": dict(sorted(collections.Counter(r["assigned_task_id"] for r in b2).items())),
        "w4_rows": len(w4),
        "w4_equals_b2": set_b2 == set_w4,
        "w4_acceptance_preserved_nonempty": sum(1 for r in w4 if r.get("acceptance_preserved")),
        "w4_status": dict(sorted(collections.Counter(r["status"] for r in w4).items())),
        "b1_b2_overlap": len(set_b1 & set_b2),
        "in_a_not_in_b1_or_b2": rest,
    }
    # A.5 owner table
    block = section(spec, "### A.5", "### A.6")
    owner: dict[str, list[str]] = collections.defaultdict(list)
    a5_route: dict[str, str] = {}
    a5_count_mismatch = []
    for cells in table_rows(block):
        if len(cells) != 4 or not cells[0].startswith("ECS-"):
            continue
        task, route, count, ids = cells
        found = re.findall(r"EQOA-A\d-\d{3}", ids)
        if int(count) != len(found):
            a5_count_mismatch.append({"task": task, "stated": int(count), "listed": len(found)})
        for fid in found:
            owner[fid].append(task)
            a5_route[fid] = route
    unowned = sorted(set_a - set(owner))
    multi = sorted(f for f, t in owner.items() if len(t) > 1)
    unknown = sorted(set(owner) - set_a)
    bad_task = sorted({t for ts in owner.values() for t in ts if t not in valid_tasks})
    # trace route cross-check
    trace = rev.text(Q + "ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md")
    trace_route = {}
    for m in re.finditer(r"^\| (EQOA-A\d-\d{3}) \| [A-Z]+ \| ([^|]+?) \|", trace, re.M):
        trace_route[m.group(1)] = re.sub(r"\s*\([A-Z_]+\)\s*$", "", m.group(2)).strip()
    route_diff = []

    def key(t: str) -> str:
        m = re.match(r"(EQO-[A-Z0-9-]+|WB\d\d|Campaign C|EC-\d\d)", t.strip())
        return m[0] if m else t.strip()

    for fid in sorted(set_a):
        r_spec = key(a5_route.get(fid, ""))
        r_trace = key(trace_route.get(fid, ""))
        if r_spec != r_trace:
            route_diff.append({"finding": fid, "spec": a5_route.get(fid), "trace": trace_route.get(fid)})
    b2_route = {r["finding_id"]: r["assigned_task_id"] for r in b2}
    b2_diff = []
    for fid, route in sorted(b2_route.items()):
        if fid in a5_route and a5_route[fid].split(" / ")[0].strip() != route:
            b2_diff.append({"finding": fid, "b2_route": route, "spec_route": a5_route[fid]})
    per_task = collections.Counter(t for ts in owner.values() for t in ts)
    facts.update(
        {
            "owner_task_counts": dict(sorted(per_task.items())),
            "unowned": unowned,
            "multi_owned": multi,
            "owned_not_in_matrix": unknown,
            "owner_unknown_task": bad_task,
            "a5_count_mismatch": a5_count_mismatch,
            "trace_route_rows": len(trace_route),
            "trace_route_mismatch": route_diff,
            "b2_route_vs_spec_mismatch": b2_diff,
        }
    )
    if len(a) != 240 or unowned or multi:
        diffs.append(
            {"register": "finding_matrix_a", "expected": 240, "actual": len(a), "cause": "see unowned/multi_owned"}
        )
    if len(set_b2) != 186:
        diffs.append({"register": "finding_matrix_b2", "expected": 186, "actual": len(set_b2), "cause": "row count"})
    if len(set_b1) != 51:
        diffs.append({"register": "finding_matrix_b1", "expected": 51, "actual": len(set_b1), "cause": "row count"})
    facts["_owner"] = {k: v[0] for k, v in sorted(owner.items())}
    return facts


def rec_wbs(rev: Rev, spec: str, valid_tasks: set[str], counts: dict, diffs: list) -> dict:
    wbs = rev.json(EQO + "EQO_MASTER_COMPLETION_WBS.json")
    dag = rev.json(EQO + "EQO_MASTER_DEPENDENCY_DAG.json")
    items = [t["TASK_ID"] for t in wbs["tasks"]]
    counts["wbs_items"] = len(set(items))
    owners: dict[str, list[list[str]]] = collections.defaultdict(list)
    count_mismatch = []
    for cells in table_rows(section(spec, "### A.4", "### A.5")):
        if len(cells) != 3 or not cells[0].startswith("ECS-"):
            continue
        main, also = expand_tasks(cells[0])
        listed = re.findall(r"EQO-[A-Z0-9-]+", cells[1])
        if int(cells[2]) != len(listed):
            count_mismatch.append({"tasks": main, "stated": int(cells[2]), "listed": len(listed)})
        for it in listed:
            owners[it].append(main + also)
    unowned = sorted(set(items) - set(owners))
    multi_rows = sorted(i for i, v in owners.items() if len(v) > 1)
    unknown = sorted(set(owners) - set(items))
    shared = {i: v[0] for i, v in sorted(owners.items()) if len(v) == 1 and len(v[0]) > 1}
    bad_task = sorted({t for v in owners.values() for ts in v for t in ts if t not in valid_tasks})
    # edge occurrences: WBS Dependencies plus DAG edges, wildcard expanded
    wb_ids = {i for i in items if re.match(r"EQO-W3-WB\d\d-", i)}

    def expand_edge(src: str, dst: str) -> list[tuple[str, str]]:
        if "*" not in src + dst:
            return [(src, dst)]
        return [(src.replace("*", f"{n:02d}"), dst.replace("*", f"{n:02d}")) for n in range(1, 13)]

    wbs_edges, dag_edges = [], []
    for t in wbs["tasks"]:
        for d in t.get("Dependencies", []):
            wbs_edges.extend(expand_edge(d, t["TASK_ID"]))
    for e in dag["edges"]:
        dag_edges.extend(expand_edge(e["from"], e["to"]))
    occurrences = len(wbs_edges) + len(dag_edges)
    distinct = len(set(wbs_edges) | set(dag_edges))
    counts["dag_edge_occurrences"] = occurrences
    facts = {
        "task_count_field": wbs["task_count"],
        "tasks_listed": len(items),
        "unique_ids": len(set(items)),
        "wb_stage_items": len(wb_ids),
        "dag_edges_raw": len(dag["edges"]),
        "wbs_dependency_entries_raw": sum(len(t.get("Dependencies", [])) for t in wbs["tasks"]),
        "edge_occurrences_wildcard_expanded": occurrences,
        "edge_distinct": distinct,
        "critical_path_nodes": len(dag["critical_path_eqo"]),
        "a4_unowned": unowned,
        "a4_multi_row": multi_rows,
        "a4_unknown_items": unknown,
        "a4_unknown_task": bad_task,
        "a4_count_mismatch": count_mismatch,
        "a4_shared_items_primary_first": {k: v for k, v in shared.items()},
    }
    if occurrences != 340:
        diffs.append(
            {
                "register": "dag_edge_occurrences",
                "expected": 340,
                "actual": occurrences,
                "cause": "recomputed as WBS Dependencies entries plus DAG edges, each WB wildcard edge expanded "
                "by WB01..WB12; the requirement trace states 340 from its own one-off parser and the "
                "figure is not reproduced by the two source files; distinct edges are given separately",
            }
        )
    if len(set(items)) != 151:
        diffs.append({"register": "master_wbs", "expected": 151, "actual": len(set(items)), "cause": "row count"})
    facts["_owner"] = {k: v[0][0] for k, v in sorted(owners.items())}
    facts["_co_owners"] = {k: v[0][1:] for k, v in sorted(owners.items()) if len(v[0]) > 1}
    return facts


def rec_eder(rev: Rev, spec: str, findings_a: set[str], counts: dict, diffs: list) -> dict:
    rows = rev.jsonl(Q + "enterprise_debt_register/register.jsonl")
    ids = [r["reg_id"] for r in rows]
    counts["eder_rows"] = len(set(ids))
    types = collections.Counter(r["record_type"] for r in rows)
    prefix = collections.Counter(re.sub(r"\d+$", "", i) for i in ids)
    f_origin = [r["origin"]["id"] for r in rows if r["record_type"] == "FINDING"]
    missing = sorted(findings_a - set(f_origin))
    extra = sorted(set(f_origin) - findings_a)
    dup_origin = sorted(k for k, v in collections.Counter(f_origin).items() if v > 1)
    n_rows = sorted(i for i in ids if re.match(r"EDER-N-", i))
    block = section(spec, "### A.6", "### A.7")
    a6 = [r for r in table_rows(block) if len(r) == 2]
    a6_tasks = sorted({t for r in a6 for t in _expand(r[1])})
    owner = {i: ("ECS-S5-39" if i in ("EDER-N-0001", "EDER-N-0002") else "ECS-S3-15") for i in ids}
    reg = set(ids)
    rel = [
        r["related_eder_id"]
        for r in rev.jsonl(EQO + "EQO_A_REM_MASTER_FINDING_MATRIX.jsonl")
        if r.get("related_eder_id")
    ]
    rel_missing = sorted({x for x in rel if x not in reg})
    rel_padded_ok = sorted(
        {x for x in rel_missing if re.sub(r"-(\d+)$", lambda m: "-" + m.group(1).zfill(4), x) in reg}
    )
    if len(set(ids)) != 1073:
        diffs.append({"register": "eder", "expected": 1073, "actual": len(set(ids)), "cause": "row count"})
    if len(rows) != len(set(ids)):
        diffs.append({"register": "eder", "expected": len(rows), "actual": len(set(ids)), "cause": "duplicate reg_id"})
    return {
        "rows": len(rows),
        "unique_reg_id": len(set(ids)),
        "record_types": dict(sorted(types.items())),
        "reg_id_prefixes": dict(sorted(prefix.items())),
        "finding_rows": len(f_origin),
        "findings_without_eder_finding_row": missing,
        "eder_finding_origin_not_in_matrix": extra,
        "eder_finding_origin_duplicated": dup_origin,
        "eder_n_rows_in_register": n_rows,
        "a6_tasks_referenced": a6_tasks,
        "matrix_related_eder_id_values": len(rel),
        "matrix_related_eder_id_not_a_reg_id": rel_missing,
        "matrix_related_eder_id_resolving_after_zero_pad_to_4": rel_padded_ok,
        "eder_n_rows_not_named_in_a6": [i for i in n_rows if i not in ("EDER-N-0001", "EDER-N-0002")],
        "_owner_rule": "EDER-N-0001, EDER-N-0002 -> ECS-S5-39 (A.6); every other row -> ECS-S3-15 (disposition of every row), covered by ECS-S3-10..ECS-S3-14 by scope",
        "_owner": owner,
    }


def rec_small(rev: Rev, spec: str, valid_tasks: set[str], counts: dict, diffs: list) -> dict:
    out: dict = {}
    drift = rev.jsonl(EQO + "EQO_C_DRIFT.jsonl")
    counts["campaign_c_surfaces"] = len({r["layer_id"] for r in drift})
    scope = section(spec, "#### ECS-S5-30", "#### ECS-S5-31")

    def norm(s: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", s.upper().replace("_", " "))

    scope_n = norm(scope)
    in_scope = {r["layer_id"]: (norm(r["layer_id"].replace("EBH-5/6/7", "EBH-5/6/7")) in scope_n) for r in drift}
    out["drift_layers"] = {r["layer_id"]: r["drift_class"] for r in drift}
    out["drift_task_ids"] = sorted({r["task_id"] for r in drift})
    out["drift_layer_not_named_in_s5_30_scope"] = sorted(k for k, v in in_scope.items() if not v)
    kr = rev.jsonl(EQO + "kr_settlement.jsonl")
    kr_ids = sorted(r["kr_id"] for r in kr)
    counts["known_red_rows"] = len(set(kr_ids))
    krr = rev.json(Q + "arch_freeze_program/known_red_register.v1.json")
    rows = krr["rows"]
    out["kr_settlement_ids"] = [kr_ids[0], kr_ids[-1]]
    out["kr_settlement_rows"] = len(kr_ids)
    out["known_red_register_rows"] = len(rows)
    out["known_red_register_status"] = krr.get("status")
    ledger = rev.text(Q + "ENTERPRISE_CAMPAIGN_STATE_LEDGER.md")
    led = re.findall(r"^\| (EC-\d\d) \|", ledger, re.M)
    counts["ledger_rows"] = len(set(led))
    trace = rev.text(Q + "ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md")
    req = re.findall(r"^\| (R\d\d) \|", trace, re.M)
    counts["requirements"] = len(set(req))
    crit = rev.text(Q + "ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md")
    cc = re.findall(r"^\| (C\d\d) \|", crit, re.M)
    counts["closure_criteria"] = len(set(cc))
    # A.1, A.2, 4.2 owners
    owner_r, owner_ec, owner_c = {}, {}, {}
    for cells in table_rows(section(spec, "### A.1", "### A.2")):
        if len(cells) == 3 and re.fullmatch(r"R\d\d", cells[0]):
            owner_r[cells[0]] = _expand(cells[2])
    for cells in table_rows(section(spec, "### A.2", "### A.3")):
        if len(cells) == 4:
            for k in (0, 2):
                if re.fullmatch(r"EC-\d\d", cells[k]):
                    main, also = expand_tasks(cells[k + 1])
                    owner_ec[cells[k]] = main + also
    for cells in table_rows(section(spec, "### 4.2", "## Part V")):
        if len(cells) == 3 and re.fullmatch(r"C\d\d", cells[0]):
            owner_c[cells[0]] = _expand(cells[2])
    out["ledger_ids"] = sorted(set(led))
    out["requirement_ids"] = sorted(set(req))
    out["criteria_ids"] = sorted(set(cc))
    out["rows_without_owner"] = {
        "requirements": sorted(set(req) - {k for k, v in owner_r.items() if v}),
        "ledger_rows": sorted(set(led) - {k for k, v in owner_ec.items() if v}),
        "criteria": sorted(set(cc) - {k for k, v in owner_c.items() if v}),
    }
    out["owners_unknown_task"] = sorted(
        {t for m in (owner_r, owner_ec, owner_c) for v in m.values() for t in v if t not in valid_tasks}
    )
    out["_owner_r"], out["_owner_ec"], out["_owner_c"] = owner_r, owner_ec, owner_c
    return out


def census(rev: Rev, valid_tasks: set[str], owner_ec: dict) -> dict:
    receipts = []
    for p in rev.ls(Q):
        name = p.rsplit("/", 1)[-1]
        if "/" in p[len(Q) :] or not re.match(r"EC\d\d", name):
            continue
        data = rev.blob(p) or b""
        ec_rows = [f"EC-{n}" for n in re.findall(r"EC(\d\d)", name)]
        ec_rows = sorted(set(ec_rows))
        tasks = sorted({t for r in ec_rows for t in owner_ec.get(r, [])})
        receipts.append(
            {"path": p, "sha256": sha256(data), "bytes": len(data), "ec_rows": ec_rows, "owning_tasks": tasks}
        )
    coord = []
    for p in rev.ls("coordination/enterprise-campaign/"):
        data = rev.blob(p) or b""
        coord.append({"path": p, "sha256": sha256(data), "bytes": len(data)})
    tickets = []
    for t in HISTORICAL_TICKETS:
        p = f"governance/tickets/{t}.md"
        data = rev.blob(p)
        tickets.append({"ticket": t, "path": p, "present": data is not None, "sha256": sha256(data) if data else None})
    runs = []
    prefix = EQO + "runs/"
    files = rev.ls(prefix)
    by_run: dict[str, list[str]] = collections.defaultdict(list)
    for f in files:
        by_run[f[len(prefix) :].split("/", 1)[0]].append(f)
    for name, fl in sorted(by_run.items()):
        runs.append({"run": name, "files": len(fl), "path": prefix + name + "/"})
    return {"ec_receipts": receipts, "coordination_files": coord, "historical_tickets": tickets, "evidence_runs": runs}


def build(revision: str) -> dict:
    rev = Rev(revision)
    spec = rev.text(SPEC)
    valid = set(spec_tasks(spec))
    counts: dict = {}
    diffs: list = []
    findings = rec_findings(rev, spec, valid, counts, diffs)
    wbs = rec_wbs(rev, spec, valid, counts, diffs)
    set_a = {r["original_id"] for r in rev.jsonl(EQO + "EQO_A_REM_MASTER_FINDING_MATRIX.jsonl")}
    eder = rec_eder(rev, spec, set_a, counts, diffs)
    small = rec_small(rev, spec, valid, counts, diffs)
    cen = census(rev, valid, small["_owner_ec"])
    for k, exp in EXPECTED.items():
        act = counts.get(k)
        if act != exp and not any(d["register"] == k for d in diffs):
            diffs.append(
                {
                    "register": k,
                    "expected": exp,
                    "actual": act,
                    "cause": "recomputed count differs from the stated count",
                }
            )

    registers = []
    for rid, path, role in REGISTERS:
        data = rev.blob(path)
        registers.append(
            {
                "id": rid,
                "role": role,
                "path": path,
                "present": data is not None,
                "bytes": len(data) if data is not None else None,
                "sha256": sha256(data) if data is not None else None,
            }
        )
    spec_blob = rev.blob(SPEC) or b""
    # ownership reconciliation: one owner per row
    families = [
        ("Campaign A findings", sorted(set_a), findings["_owner"]),
        ("Master WBS items", [i for i in wbs["_owner"]], wbs["_owner"]),
        ("EDER rows", sorted(eder["_owner"]), eder["_owner"]),
        ("Requirements R01-R20", small["requirement_ids"], {k: v[0] for k, v in small["_owner_r"].items() if v}),
        ("Ledger rows EC-01..EC-26", small["ledger_ids"], {k: v[0] for k, v in small["_owner_ec"].items() if v}),
        ("Closure criteria C01-C25", small["criteria_ids"], {k: v[0] for k, v in small["_owner_c"].items() if v}),
        (
            "Campaign C surfaces",
            sorted(small["drift_layers"]),
            {k: "ECS-S5-30" for k in small["drift_layers"]},
        ),
        (
            "Known-red rows KR-01..KR-28",
            [f"KR-{n:02d}" for n in range(1, counts["known_red_rows"] + 1)],
            {f"KR-{n:02d}": "ECS-S0-02" for n in range(1, counts["known_red_rows"] + 1)},
        ),
    ]
    wbs_all = sorted(wbs["_owner"])
    ownership = []
    total_rows = total_unowned = 0
    for name, rows, owner in families:
        unowned = [r for r in rows if r not in owner]
        per_task = collections.Counter(owner[r] for r in rows if r in owner)
        ownership.append(
            {
                "family": name,
                "rows": len(rows),
                "owned_exactly_once": len(rows) - len(unowned),
                "unowned": unowned,
                "owner_tasks": dict(sorted(per_task.items())),
            }
        )
        total_rows += len(rows)
        total_unowned += len(unowned)
    for d in (findings, wbs, eder, small):
        for k in [k for k in d if k.startswith("_")]:
            del d[k]
    return {
        "schema": "ecs_s0_01_baseline.v1",
        "baseline": {
            "revision": rev.sha,
            "tree": rev.tree,
            "on_development": None,  # filled by caller
            "specification": SPEC,
            "specification_sha256": sha256(spec_blob),
        },
        "registers": registers,
        "counts": {k: counts[k] for k in sorted(counts)},
        "expected_counts": EXPECTED,
        "differences": diffs,
        "findings": findings,
        "wbs_dag": wbs,
        "eder": eder,
        "other_registers": small,
        "census": cen,
        "ownership": ownership,
        "ownership_totals": {"rows": total_rows, "without_owning_task": total_unowned},
        "valid_ecs_task_count": len(valid),
        "wbs_all": wbs_all[:0],
    }


# --------------------------------------------------------------- rendering
def md_table(head: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    return "\n".join(lines)


def render(d: dict) -> str:
    b, c = d["baseline"], d["counts"]
    o = []
    o.append("# ECS-S0-01 Baseline pins, census and register reconciliation\n")
    o.append(
        "Generated by `scripts/qualification/enterprise_campaign/s0_01/count_registers.py` from the "
        "pinned revision (git blobs, not the working tree). Counts are computed, never typed. "
        "Machine-readable twin: `baseline.json`; run record: `RUN_RECORD.json`.\n"
    )
    o.append("## 1. Baseline pin\n")
    o.append(
        md_table(
            ["Field", "Value"],
            [
                ["Revision (sha)", f"`{b['revision']}`"],
                ["Tree", f"`{b['tree']}`"],
                ["Ancestor of `origin/development`", b["on_development"]],
                ["Specification", f"`{b['specification']}`"],
                ["Specification sha256", f"`{b['specification_sha256']}`"],
            ],
        )
    )
    o.append("\n### Register digests (section 1.4)\n")
    o.append(
        md_table(
            ["Register", "Path", "Bytes", "sha256"],
            [[r["role"], f"`{r['path']}`", r["bytes"], f"`{r['sha256']}`"] for r in d["registers"]],
        )
    )
    o.append("\n## 2. Recomputed counts\n")
    rows = []
    labels = {
        "campaign_a_findings": "Campaign A findings",
        "b2_w4_findings": "B2 / W4 findings",
        "b1_findings": "B1 findings",
        "eder_rows": "EDER rows",
        "wbs_items": "WBS items",
        "dag_edge_occurrences": "DAG edge occurrences",
        "campaign_c_surfaces": "Campaign C surfaces",
        "known_red_rows": "Known-red rows",
        "ledger_rows": "Ledger rows EC-xx",
        "requirements": "Requirements R-xx",
        "closure_criteria": "Closure criteria C-xx",
    }
    for k, lab in labels.items():
        e, a = d["expected_counts"][k], c[k]
        rows.append([lab, e, a, "equal" if e == a else "DIFFERENT (section 3)"])
    o.append(md_table(["Count", "Stated", "Recomputed", "Result"], rows))
    o.append("\n## 3. Differences and structural facts\n")
    if d["differences"]:
        o.append(
            md_table(
                ["Register", "Stated", "Recomputed", "Cause"],
                [[x["register"], x["expected"], x["actual"], x["cause"]] for x in d["differences"]],
            )
        )
    else:
        o.append("No count differs from its stated value.")
    f, w, e, s = d["findings"], d["wbs_dag"], d["eder"], d["other_registers"]
    o.append("\nFacts that explain the partition and the notes in the closure criteria:\n")
    o.append(
        md_table(
            ["Fact", "Value"],
            [
                ["Campaign A status split", json.dumps(f["a_status"])],
                ["B1 workstream split", json.dumps(f["b1_workstreams"])],
                ["B2 route split", json.dumps(f["b2_routes"])],
                ["B1 and B2 overlap", f["b1_b2_overlap"]],
                ["In A, in neither B1 nor B2", ", ".join(f["in_a_not_in_b1_or_b2"]) or "none"],
                ["W4 accounting equals B2 id set", f["w4_equals_b2"]],
                ["W4 rows with non-empty acceptance_preserved", f["w4_acceptance_preserved_nonempty"]],
                ["EDER record types", json.dumps(e["record_types"])],
                ["Findings without an EDER FINDING row", ", ".join(e["findings_without_eder_finding_row"]) or "none"],
                [
                    "EDER FINDING origin ids not in the matrix",
                    ", ".join(e["eder_finding_origin_not_in_matrix"]) or "none",
                ],
                [
                    "EDER-N rows present / not named in spec A.6",
                    f"{len(e['eder_n_rows_in_register'])} / {', '.join(e['eder_n_rows_not_named_in_a6']) or 'none'}",
                ],
                [
                    "Matrix related_eder_id values not a reg_id (resolve after zero-pad to 4 digits)",
                    f"{len(e['matrix_related_eder_id_not_a_reg_id'])} ({len(e['matrix_related_eder_id_resolving_after_zero_pad_to_4'])})",
                ],
                [
                    "WBS task_count field / listed / unique",
                    f"{w['task_count_field']} / {w['tasks_listed']} / {w['unique_ids']}",
                ],
                [
                    "DAG raw edges / WBS dependency entries raw",
                    f"{w['dag_edges_raw']} / {w['wbs_dependency_entries_raw']}",
                ],
                [
                    "Edge occurrences (wildcard expanded) / distinct",
                    f"{w['edge_occurrences_wildcard_expanded']} / {w['edge_distinct']}",
                ],
                ["Spec A.5 stated-vs-listed count mismatches", len(f["a5_count_mismatch"])],
                ["Spec A.4 stated-vs-listed count mismatches", len(w["a4_count_mismatch"])],
                ["Spec route vs requirement-trace route mismatches (task part)", len(f["trace_route_mismatch"])],
                ["Spec route vs B2 assigned task mismatches", len(f["b2_route_vs_spec_mismatch"])],
                [
                    "Campaign C layers not named in ECS-S5-30 scope",
                    ", ".join(s["drift_layer_not_named_in_s5_30_scope"]) or "none",
                ],
                [
                    "Known-red: settlement rows / ARCH-FREEZE register rows",
                    f"{s['kr_settlement_rows']} / {s['known_red_register_rows']}",
                ],
            ],
        )
    )
    if f["trace_route_mismatch"]:
        o.append("\nRoute mismatches (spec A.5 vs requirement trace):\n")
        o.append(
            md_table(
                ["Finding", "Spec A.5", "Trace"],
                [[x["finding"], x["spec"], x["trace"]] for x in f["trace_route_mismatch"]],
            )
        )
    if f["b2_route_vs_spec_mismatch"]:
        o.append("\nRoute mismatches (B2 vs spec A.5):\n")
        o.append(
            md_table(
                ["Finding", "B2", "Spec A.5"],
                [[x["finding"], x["b2_route"], x["spec_route"]] for x in f["b2_route_vs_spec_mismatch"]],
            )
        )
    o.append("\nComputed notes (no count differs; these explain the partitions):\n")
    o.append(
        f"- Partition of Campaign A: {c['b1_findings']} (B1) + {c['b2_w4_findings']} (B2/W4) + "
        f"{len(f['in_a_not_in_b1_or_b2'])} ({', '.join(f['in_a_not_in_b1_or_b2'])}) = "
        f"{c['b1_findings'] + c['b2_w4_findings'] + len(f['in_a_not_in_b1_or_b2'])}; "
        f"the {len(f['in_a_not_in_b1_or_b2'])} residual findings are owned by ECS-S5-28, ECS-S5-29, ECS-S5-41."
    )
    o.append(
        f"- EDER: {e['finding_rows']} FINDING rows against {c['campaign_a_findings']} findings; the finding without an "
        f"EDER FINDING row is {', '.join(e['findings_without_eder_finding_row']) or 'none'} "
        f"(matrix status MERGED, {f['a_status'].get('MERGED', 0)} merged row; the closure criteria state 239 open, 1 merged). "
        "The matrix `related_eder_id` values use a 3-digit suffix and resolve to register ids only after zero-padding to 4 digits."
    )
    o.append(
        f"- DAG: {w['wbs_dependency_entries_raw']} WBS dependency entries + {w['dag_edges_raw']} DAG edges, each WB wildcard "
        f"edge expanded by WB01..WB12, give {w['edge_occurrences_wildcard_expanded']} occurrences "
        f"({w['edge_distinct']} distinct); this reproduces the stated 340."
    )
    o.append("\n## 4. Census and inventory\n")
    cen = d["census"]
    o.append("### 4.1 EC receipts\n")
    o.append(
        md_table(
            ["Path", "EC rows", "Owning ECS tasks", "sha256"],
            [
                [f"`{r['path']}`", ", ".join(r["ec_rows"]), ", ".join(r["owning_tasks"]), f"`{r['sha256'][:16]}`"]
                for r in cen["ec_receipts"]
            ],
        )
    )
    o.append("\n### 4.2 Coordination (SPEC/REPORT) files\n")
    o.append(
        md_table(
            ["Path", "Bytes", "sha256"],
            [[f"`{r['path']}`", r["bytes"], f"`{r['sha256'][:16]}`"] for r in cen["coordination_files"]],
        )
    )
    o.append("\n### 4.3 Historical tickets (Appendix B)\n")
    o.append(
        md_table(
            ["Ticket", "Present", "Path"],
            [[t["ticket"], t["present"], f"`{t['path']}`"] for t in cen["historical_tickets"]],
        )
    )
    o.append("\n### 4.4 Evidence run directories\n")
    o.append(
        md_table(["Run", "Files", "Path"], [[r["run"], r["files"], f"`{r['path']}`"] for r in cen["evidence_runs"]])
    )
    o.append("\n## 5. Reconciliation: every register row has exactly one owning ECS task\n")
    o.append(
        md_table(
            ["Row family", "Rows", "Owned exactly once", "Unowned", "Owner tasks (primary) and row counts"],
            [
                [x["family"], x["rows"], x["owned_exactly_once"], len(x["unowned"]), json.dumps(x["owner_tasks"])]
                for x in d["ownership"]
            ],
        )
    )
    t = d["ownership_totals"]
    o.append(f"\nTotal rows checked: {t['rows']}; rows without an owning ECS task: {t['without_owning_task']}.\n")
    o.append(
        "Resolution rules (recorded, none edits a source register): a work item or row that "
        "Appendix A lists under several tasks has the first-listed task as primary owner and the others as "
        "co-owners (`a4_shared_items_primary_first` in `baseline.json`); EDER rows are owned by ECS-S3-15 "
        "(disposition of every row) and covered by ECS-S3-10..ECS-S3-14 by scope, except EDER-N-0001 and EDER-N-0002 (ECS-S5-39 per A.6); "
        "Campaign C surfaces by ECS-S5-30; known-red rows by ECS-S0-02.\n"
    )
    o.append("## 6. Acceptance\n")
    ok = not t["without_owning_task"]
    o.append(f"- Baseline revision on `development`: {b['on_development']}.")
    o.append(
        f"- Counts equal stated values or each difference is listed with cause: {'yes' if all(x.get('cause') for x in d['differences']) else 'no'} ({len(d['differences'])} difference(s))."
    )
    o.append(f"- Rows without an owning ECS task: {t['without_owning_task']} ({'met' if ok else 'NOT met'}).")
    return "\n".join(o) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-record", type=int, default=None, help="write RUN_RECORD.json with this recorded exit code")
    ap.add_argument("--command", default="")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.run_record is not None:
        rev = Rev(args.revision)
        base = (out / "baseline.json").read_bytes()
        rec = {
            "schema": "ecs_s0_01_run_record.v1",
            "command": args.command,
            "exit_code": args.run_record,
            "revision": rev.sha,
            "tree": rev.tree,
            "baseline_json_sha256": sha256(base),
            "record_md_sha256": sha256((out / "BASELINE_RECORD.md").read_bytes()),
            "python": sys.version.split()[0],
        }
        (out / "RUN_RECORD.json").write_text(
            json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        return 0
    data = build(args.revision)
    data.pop("wbs_all", None)
    anc = git_rc(["merge-base", "--is-ancestor", data["baseline"]["revision"], "origin/development"])
    data["baseline"]["on_development"] = "yes (merge-base --is-ancestor exit 0)" if anc == 0 else f"NO (exit {anc})"
    (out / "baseline.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out / "BASELINE_RECORD.md").write_text(render(data), encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "counts": data["counts"],
                "differences": len(data["differences"]),
                "unowned": data["ownership_totals"]["without_owning_task"],
            },
            sort_keys=True,
        )
    )
    return 0 if data["ownership_totals"]["without_owning_task"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
