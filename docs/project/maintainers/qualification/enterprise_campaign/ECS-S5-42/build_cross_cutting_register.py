#!/usr/bin/env python3
# ruff: noqa: E501
"""ECS-S5-42-D: closed-world register of the cross-cutting findings (producer).

Inputs: CURATED_ROWS.json (hand-curated rows, each bound to a source line by a quote),
ECS-S5-27/CAMPAIGN_B_CLOSURE.jsonl (rows derived mechanically) and
ECS-S3-09/W4_ACCOUNTING.jsonl (severity as written, for rows that carry an EQOA id).

Outputs: CROSS_CUTTING_REGISTER.json and CROSS_CUTTING_REGISTER.md. The builder is the only
writer. `--check` rebuilds and compares, and also validates the committed JSON on its own
(status, fields, duplicate ids, quote still on its line). Reading and writing do not depend
on CRLF or LF. This is a producer record: it does not claim the acceptance criterion.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
EC = ROOT / "docs/project/maintainers/qualification/enterprise_campaign"
HERE = EC / "ECS-S5-42"
CURATED = HERE / "CURATED_ROWS.json"
OUT_JSON = HERE / "CROSS_CUTTING_REGISTER.json"
OUT_MD = HERE / "CROSS_CUTTING_REGISTER.md"
B_CLOSURE = "ECS-S5-27/CAMPAIGN_B_CLOSURE.jsonl"
W4_ACCOUNTING = "ECS-S3-09/W4_ACCOUNTING.jsonl"

INPUT_REVISION = "2a3876fc03685ae2da429fcc9aa019650d19474c"

STATUSES = ("FIXED", "DISPOSITIONED", "EXACT_BLOCKED", "OPEN_EC")
DECISIONS = ("D-1", "D-2", "D-3", "D-4", "D-5")
DISPOSITION_KINDS = ("delivered_fix", "requalification", "owner_decision", "no_action", "accepted_limitation")
WORK = ("now", "waits")
# Roadmap items that are accepted and done: no OPEN_EC row may wait on them. A mention in a settle text must read "<id> (done)".
DONE_ITEMS = ("ECS-S2-03", "ECS-S5-30", "ECS-S5-31")
_BARE_DONE_ITEM = re.compile("(" + "|".join(re.escape(i) for i in DONE_ITEMS) + r")(?! \(done\))")
SOURCE_DIRS = (
    "ECS-S5-27",
    "ECS-S5-32",
    "ECS-S5-33",
    "ECS-S5-34",
    "ECS-S5-35",
    "ECS-S5-36",
    "ECS-S5-37",
    "ECS-S5-38",
    "ECS-S5-39",
    "ECS-S5-40",
    "ECS-S5-41",
    "ECS-S2-01",
)
SOURCE_SUFFIXES = (".md", ".json", ".jsonl")
REQUIRED = {
    "FIXED": ("commit", "test"),
    "DISPOSITIONED": ("kind", "basis"),
    "EXACT_BLOCKED": ("missing", "owner", "revision", "unblock"),
    "OPEN_EC": ("settle", "work"),
}
ROW_FIELDS = ("id", "group", "source", "severity", "title", "status")
SEVERITY_ORDER = ("BLOCKER", "HIGH", "MEDIUM", "LOW", "INFO", "UNRATED")


class RegisterError(Exception):
    """A builder or register error."""


def norm(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read(path: Path) -> str:
    return norm(path.read_text(encoding="utf-8"))


def lines_of(rel: str, cache: dict[str, list[str]]) -> list[str]:
    if rel not in cache:
        path = EC / rel
        if not path.is_file():
            raise RegisterError(f"source file missing: {rel}")
        cache[rel] = read(path).split("\n")
    return cache[rel]


def find_line(rel: str, quote: str, cache: dict[str, list[str]], row_id: str) -> int:
    for number, line in enumerate(lines_of(rel, cache), start=1):
        if quote in line:
            return number
    raise RegisterError(f"{row_id}: no line of {rel} contains the quote {quote!r}")


def ref_of(rel: str, quote: str, cache: dict[str, list[str]], row_id: str) -> dict:
    return {"path": rel, "line": find_line(rel, quote, cache, row_id), "quote": quote}


def decisions_in(*texts: str) -> list[str]:
    found = set()
    for text in texts:
        found.update(re.findall(r"\bD-[1-5]\b", text or ""))
    return sorted(found)


def source_files() -> list[str]:
    """The enumeration rule: every .md/.json/.jsonl file directly in a source directory or one
    level below it, except directories whose name starts with 'evidence'."""
    found = []
    for directory in SOURCE_DIRS:
        base = EC / directory
        if not base.is_dir():
            raise RegisterError(f"source directory missing: {directory}")
        for path in sorted(base.iterdir()):
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                found.append(f"{directory}/{path.name}")
            elif path.is_dir() and not path.name.startswith("evidence"):
                for inner in sorted(path.iterdir()):
                    if inner.is_file() and inner.suffix in SOURCE_SUFFIXES:
                        found.append(f"{directory}/{path.name}/{inner.name}")
    return found


def load_curated() -> dict:
    data = json.loads(read(CURATED))
    if not isinstance(data.get("rows"), list) or not isinstance(data.get("not_read"), dict):
        raise RegisterError("CURATED_ROWS.json needs 'rows' (list) and 'not_read' (object)")
    return data


def w4_severities(cache: dict[str, list[str]]) -> dict[str, tuple[int, str]]:
    out: dict[str, tuple[int, str]] = {}
    for number, line in enumerate(lines_of(W4_ACCOUNTING, cache), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        out[row["finding_id"]] = (number, str(row["severity"]))
    return out


def severity_for(eqoa: str, w4: dict[str, tuple[int, str]], cache: dict[str, list[str]]):
    if eqoa not in w4:
        return "UNRATED", None
    number, severity = w4[eqoa]
    quote = f'"severity": "{severity}"'
    if quote not in lines_of(W4_ACCOUNTING, cache)[number - 1]:
        raise RegisterError(f"{eqoa}: severity quote not on W4 line {number}")
    return severity, {"path": W4_ACCOUNTING, "line": number, "quote": quote}


def derive_b_rows(cache: dict[str, list[str]], w4: dict[str, tuple[int, str]]) -> list[dict]:
    rows = []
    owners_of_rows = set()
    work_areas = []
    for number, line in enumerate(lines_of(B_CLOSURE, cache), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        kind = raw.get("kind")
        if kind == "work_area":
            work_areas.append((number, raw))
            continue
        if kind == "finding":
            key, row_id = raw["finding_id"], "B:" + raw["finding_id"]
        elif kind == "w2_item":
            key, row_id = raw["item"], "B:W2:" + raw["item"]
        elif kind == "carried_finding":
            key, row_id = raw["carried_id"], "B:" + raw["carried_id"]
        elif kind == "candidate_outside_51":
            key, row_id = raw["candidate_id"], "B:CAND:" + raw["candidate_id"]
        else:
            raise RegisterError(f"{B_CLOSURE}:{number}: unknown row kind {kind!r}")
        quote = f'"{key}"'
        if quote not in line:
            raise RegisterError(f"{row_id}: quote {quote} not on {B_CLOSURE}:{number}")
        severity, severity_source = ("UNRATED", None)
        if kind == "finding":
            severity, severity_source = severity_for(key, w4, cache)
        state = raw.get("state")
        blocker = raw.get("blocker") if isinstance(raw.get("blocker"), dict) else None
        title = raw.get("summary") or raw.get("evidence_summary") or raw.get("source_label") or key
        title = " ".join(str(title).split())[:200]
        row = {
            "id": row_id,
            "group": "campaign_b",
            "source": {"path": B_CLOSURE, "line": number, "quote": quote},
            "severity": severity,
            "title": title,
            "refs": [],
            "_item": raw.get("item"),
        }
        if severity_source:
            row["severity_source"] = severity_source
        decision = raw.get("settled_by_decision")
        if state == "CLOSED" and decision:
            row["status"] = "DISPOSITIONED"
            row["kind"] = "accepted_limitation" if raw.get("accepted_limitation_decision") else "delivered_fix"
            row["basis"] = (
                f"Closed in the Campaign B closure row by Operator decision {decision} (ECS-S5-27-R5). "
                "Independent verdict 5 judged the earlier row state, not this change."
            )
            opd = "OPERATOR_DECISIONS_2026-12-26.md"
            row["refs"] = [ref_of(opd, f"| {decision} |", cache, row_id)]
        elif state == "CLOSED":
            row["status"] = "DISPOSITIONED"
            row["kind"] = "owner_decision"
            row["basis"] = "Closed in the Campaign B closure row and accepted by independent verdict 5."
            v5 = "ECS-S5-27/INDEPENDENT_VERDICT_5.md"
            specific = f"| {key} | CLOSED"
            hit = any(specific in text for text in lines_of(v5, cache))
            row["refs"] = [ref_of(v5, specific if hit else "ACCEPTED", cache, row_id)]
        elif state in ("EXACT_BLOCKER", "CLOSED_WITH_RESIDUAL_BLOCKERS"):
            fields = {
                "missing": (blocker or {}).get("required_input"),
                "owner": (blocker or {}).get("owner"),
                "revision": (blocker or {}).get("revision"),
                "unblock": (blocker or {}).get("unblock_route"),
            }
            complete = all(isinstance(value, str) and value.strip() for value in fields.values())
            owner = fields["owner"] or ""
            external = complete and "ECS-S" not in owner
            if external:
                row["status"] = "EXACT_BLOCKED"
                row.update({k: " ".join(v.split()) for k, v in fields.items()})
                row["decision"] = decisions_in(fields["owner"], fields["missing"], fields["unblock"])
                owners_of_rows.add(owner)
            else:
                row["status"] = "OPEN_EC"
                row["work"] = "waits"
                if not complete:
                    row["settle"] = (
                        "The blocker record names no complete missing input, owner, revision and unblocking input; write it from the sources."
                    )
                else:
                    row["settle"] = (
                        "The blocker names an EC owner ("
                        + " ".join(owner.split())[:160]
                        + "); the EC item must deliver its input."
                    )
        else:
            raise RegisterError(f"{row_id}: unknown state {state!r}")
        rows.append(row)
    # a work_area row is a rollup: its finding_count must equal the finding rows of that item
    for number, raw in work_areas:
        counted = sum(1 for r in rows if r["id"].startswith("B:EQOA-") and r["_item"] == raw["item"])
        if counted != raw.get("finding_count"):
            raise RegisterError(
                f"{B_CLOSURE}:{number}: work_area {raw['item']} finding_count {raw.get('finding_count')} != {counted} finding rows"
            )
    for r in rows:
        r.pop("_item", None)
    return rows


B_EXACT_BLOCKED_FIELDS = ("missing", "owner", "unblock", "revision", "note")


def apply_b_overrides(overrides: dict, b_rows: list[dict], cache: dict[str, list[str]]) -> None:
    """Rewrite the text of derived Campaign B rows whose generated text is stale.

    An OPEN_EC row takes a new ``settle`` text (the text named a done item). An EXACT_BLOCKED row takes new
    ``missing``/``owner``/``unblock``/``revision`` text and an optional ``note`` (a later merge changed what is
    missing); its status changes only to OPEN_EC, with ``st`` and ``settle``, when an Operator answer
    removed the external blocker.
    """
    by_id = {row["id"]: row for row in b_rows}
    for row_id, override in overrides.items():
        row = by_id.get(row_id)
        if row is None or row["status"] not in ("OPEN_EC", "EXACT_BLOCKED"):
            raise RegisterError(f"b_overrides: {row_id} is not a derived OPEN_EC or EXACT_BLOCKED row")
        if row["status"] == "OPEN_EC":
            row["settle"] = override["settle"]
        elif override.get("st") == "OPEN_EC":
            # an Operator answer removed the external blocker; the remaining work is the campaign's
            row["status"] = "OPEN_EC"
            row["settle"] = override["settle"]
            row["work"] = "waits"
            for key in (*B_EXACT_BLOCKED_FIELDS, "decision"):
                row.pop(key, None)
        else:
            unknown = sorted(set(override) - set(B_EXACT_BLOCKED_FIELDS) - {"refs"})
            if unknown:
                raise RegisterError(f"b_overrides: {row_id} is EXACT_BLOCKED; unknown fields {unknown}")
            for key in B_EXACT_BLOCKED_FIELDS:
                if key in override:
                    row[key] = override[key]
        row["refs"] = list(row["refs"]) + [ref_of(r["src"], r["q"], cache, row_id) for r in override.get("refs", [])]


def curated_rows(data: dict, cache: dict[str, list[str]], w4: dict[str, tuple[int, str]]) -> list[dict]:
    rows = []
    errors = []
    for raw in data["rows"]:
        row_id = raw.get("id")
        if not row_id:
            raise RegisterError("a curated row has no id")
        try:
            source = ref_of(raw["src"], raw["q"], cache, row_id)
            refs = [ref_of(r["src"], r["q"], cache, row_id) for r in raw.get("refs", [])]
        except RegisterError as exc:
            errors.append(str(exc))
            continue
        row = {
            "id": row_id,
            "group": "curated",
            "source": source,
            "title": raw.get("title", ""),
            "status": raw.get("st", ""),
            "refs": refs,
        }
        if raw.get("eqoa"):
            row["eqoa"] = raw["eqoa"]
            row["severity"], severity_source = severity_for(raw["eqoa"], w4, cache)
            if severity_source:
                row["severity_source"] = severity_source
        else:
            row["severity"] = raw.get("sev", "")
        for key in (
            "kind",
            "basis",
            "commit",
            "test",
            "pr",
            "note",
            "missing",
            "owner",
            "revision",
            "unblock",
            "settle",
            "work",
            "files",
            "decision",
        ):
            if key in raw:
                row[key] = raw[key]
        rows.append(row)
    if errors:
        raise RegisterError("; ".join(errors))
    return rows


READ_NO_ROW_KINDS = ("no_finding", "covered_by_rows", "superseded", "closed_later")


def classify_sources(data: dict, rows: list[dict]) -> dict:
    cited = {row["source"]["path"] for row in rows}
    for row in rows:
        cited.update(ref["path"] for ref in row["refs"])
    row_ids = {row["id"] for row in rows}
    globbed = source_files()
    not_read = data["not_read"]
    read_no_row = data.get("read_no_row", {})
    problems = []
    for rel in globbed:
        homes = [
            name
            for name, hit in (
                ("cited", rel in cited),
                ("not_read", rel in not_read),
                ("read_no_row", rel in read_no_row),
            )
            if hit
        ]
        if not homes:
            problems.append(
                f"{rel}: matches the enumeration rule but is cited by no row and listed in neither read_no_row nor not_read"
            )
        elif len(homes) > 1:
            problems.append(f"{rel}: in more than one of cited, not_read, read_no_row ({', '.join(homes)})")
    for rel, reason in not_read.items():
        if rel not in globbed:
            problems.append(f"{rel}: listed in not_read but not matched by the enumeration rule")
        if not str(reason).strip():
            problems.append(f"{rel}: not_read without a reason")
    for rel, entry in read_no_row.items():
        if rel not in globbed:
            problems.append(f"{rel}: listed in read_no_row but not matched by the enumeration rule")
        if not isinstance(entry, dict) or not str(entry.get("statement", "")).strip():
            problems.append(f"{rel}: read_no_row without a statement")
            continue
        kind = entry.get("disposition")
        if kind not in READ_NO_ROW_KINDS:
            problems.append(f"{rel}: read_no_row disposition {kind!r} is not one of {READ_NO_ROW_KINDS}")
        linked = entry.get("rows") or []
        for rid in linked:
            if rid not in row_ids:
                problems.append(f"{rel}: read_no_row names the unknown row {rid}")
        if kind == "covered_by_rows" and not linked:
            problems.append(f"{rel}: covered_by_rows names no row")
        records = entry.get("record") or []
        if kind in ("superseded", "closed_later") and not records:
            problems.append(f"{rel}: {kind} names no record")
        for rec in records:
            if not (EC / rec).is_file():
                problems.append(f"{rel}: read_no_row record {rec} does not exist")
    if problems:
        raise RegisterError("enumeration rule: " + "; ".join(problems))
    return {
        "rule": "Every .md, .json and .jsonl file directly inside, or one directory level below, "
        + ", ".join(SOURCE_DIRS)
        + " under docs/project/maintainers/qualification/enterprise_campaign/, except directories whose name starts with 'evidence'. "
        "Each file is exactly one of: cited by a row (read, with a finding), listed in read_no_row (read, with a statement and a disposition) "
        "or listed in not_read (not read, with a reason).",
        "directories": list(SOURCE_DIRS),
        "matched": globbed,
        "read": sorted(rel for rel in globbed if rel in cited),
        "read_no_row": {rel: read_no_row[rel] for rel in sorted(read_no_row)},
        "not_read": {rel: not_read[rel] for rel in sorted(not_read)},
        "also_cited_outside_rule": sorted(rel for rel in cited if rel not in globbed),
    }


def validate_rows(rows: list[dict], cache: dict[str, list[str]], verify_git: bool) -> list[str]:
    problems = []
    seen = set()
    for row in rows:
        row_id = row.get("id", "<no id>")
        for key in ROW_FIELDS:
            if key not in row or row[key] in (None, ""):
                problems.append(f"{row_id}: missing field {key}")
        if row_id in seen:
            problems.append(f"{row_id}: duplicate id")
        seen.add(row_id)
        status = row.get("status")
        if status not in STATUSES:
            problems.append(f"{row_id}: unknown status {status!r}")
            continue
        for key in REQUIRED[status]:
            value = row.get(key)
            if value in (None, "") or (isinstance(value, str) and not value.strip()):
                problems.append(f"{row_id}: {status} row missing field {key}")
        if status == "DISPOSITIONED" and row.get("kind") not in DISPOSITION_KINDS:
            problems.append(f"{row_id}: unknown disposition kind {row.get('kind')!r}")
        if status == "OPEN_EC":
            waited = _BARE_DONE_ITEM.search(str(row.get("settle", "")))
            if waited:
                problems.append(
                    f"{row_id}: OPEN_EC waits on {waited.group(1)}, which is done; name a live target or write '{waited.group(1)} (done)'"
                )
            if row.get("work") not in WORK:
                problems.append(f"{row_id}: unknown work class {row.get('work')!r}")
            if row.get("work") == "now" and (not row.get("files") or not row.get("test")):
                problems.append(f"{row_id}: work 'now' needs files and a proposed test")
        if status == "EXACT_BLOCKED" and "decision" not in row:
            problems.append(f"{row_id}: EXACT_BLOCKED row missing field decision")
        for decision in row.get("decision", []):
            if decision not in DECISIONS:
                problems.append(f"{row_id}: unknown decision {decision!r}")
        if row.get("severity") not in SEVERITY_ORDER and row.get("severity") != "UNRATED":
            if not isinstance(row.get("severity"), str):
                problems.append(f"{row_id}: severity is not a string")
        for ref in (
            [row["source"]]
            + list(row.get("refs", []))
            + ([row["severity_source"]] if row.get("severity_source") else [])
        ):
            try:
                line = lines_of(ref["path"], cache)[ref["line"] - 1]
            except (RegisterError, IndexError):
                problems.append(f"{row_id}: {ref.get('path')}:{ref.get('line')} does not exist")
                continue
            if ref["quote"] not in line:
                problems.append(f"{row_id}: {ref['path']}:{ref['line']} no longer contains the quoted text")
        if row.get("group") == "curated" and not row.get("eqoa") and row.get("severity") != "UNRATED":
            if row["severity"].lower() not in lines_of(row["source"]["path"], cache)[row["source"]["line"] - 1].lower():
                problems.append(f"{row_id}: severity {row['severity']!r} is not written on the source line")
        for path in row.get("files", []):
            if not (ROOT / path).exists():
                problems.append(f"{row_id}: file {path} does not exist")
        if status == "FIXED":
            if not re.fullmatch(r"[0-9a-f]{40}", str(row.get("commit"))):
                problems.append(f"{row_id}: commit is not a full sha")
            elif verify_git:
                done = subprocess.run(
                    ["git", "merge-base", "--is-ancestor", row["commit"], INPUT_REVISION],
                    cwd=ROOT,
                    capture_output=True,
                )
                if done.returncode != 0:
                    problems.append(f"{row_id}: commit {row['commit']} is not an ancestor of the input revision")
            if not (ROOT / str(row.get("test", "")).split("::")[0]).is_file():
                problems.append(f"{row_id}: test file {row.get('test')} does not exist")
    return problems


def summarize(rows: list[dict]) -> dict:
    by_status = {status: 0 for status in STATUSES}
    by_severity = {severity: 0 for severity in SEVERITY_ORDER}
    matrix: dict[str, dict[str, int]] = {status: {} for status in STATUSES}
    for row in rows:
        by_status[row["status"]] += 1
        severity = row["severity"] if row["severity"] in SEVERITY_ORDER else str(row["severity"]).upper()
        by_severity[severity] = by_severity.get(severity, 0) + 1
        matrix[row["status"]][severity] = matrix[row["status"]].get(severity, 0) + 1
    open_ec = [row for row in rows if row["status"] == "OPEN_EC"]
    ec_blockers = sorted(row["id"] for row in open_ec if str(row["severity"]).upper() == "BLOCKER")
    unresolved = len(open_ec)
    return {
        "total": len(rows),
        "by_status": by_status,
        "by_severity": dict(sorted(by_severity.items())),
        "status_by_severity": {s: dict(sorted(v.items())) for s, v in matrix.items()},
        "open_ec_now": sorted(row["id"] for row in open_ec if row["work"] == "now"),
        "open_ec_waits": sorted(row["id"] for row in open_ec if row["work"] == "waits"),
        "ec_owned_unresolved_blocker": ec_blockers,
        "acceptance": {
            "clause_1_every_finding_dispositioned_or_exact_blocked": "MET" if unresolved == 0 else "NOT MET",
            "clause_1_reason": f"{unresolved} rows are OPEN_EC; an exact blocker is not a disposition (specification 1.8).",
            "clause_2_zero_ec_owned_unresolved_blocker": "MET" if not ec_blockers else "NOT MET",
            "clause_2_reason": "OPEN_EC rows with severity BLOCKER: " + (", ".join(ec_blockers) or "none"),
            "clause_3_independent_verification_recorded": "OPEN",
            "clause_3_reason": "This is the producer part (ECS-S5-42-D); the independent verification is a separate later item.",
            "claim": "Producer view only. No clause is claimed as met by this record.",
        },
    }


def cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_md(register: dict) -> str:
    rows = register["rows"]
    summary = register["summary"]
    out = [
        "# ECS-S5-42 cross-cutting register (generated)",
        "",
        "Generated by `build_cross_cutting_register.py`; do not edit. Producer record (ECS-S5-42-D): it does not claim the acceptance criterion.",
        "",
        f"Input revision: `{register['input_revision']}`. Rows: {summary['total']}.",
        "",
        "## Counts per status",
        "",
        "| Status | Rows |",
        "| --- | --- |",
    ]
    for status in STATUSES:
        out.append(f"| {status} | {summary['by_status'][status]} |")
    out += [
        "",
        "## Counts per severity (as written in the source; UNRATED where absent)",
        "",
        "| Severity | Rows |",
        "| --- | --- |",
    ]
    for severity, count in summary["by_severity"].items():
        out.append(f"| {severity} | {count} |")
    out += [
        "",
        "## Status by severity",
        "",
        "| Status | " + " | ".join(summary["by_severity"]) + " |",
        "| --- |" + " --- |" * len(summary["by_severity"]),
    ]
    for status in STATUSES:
        cells = [str(summary["status_by_severity"][status].get(severity, 0)) for severity in summary["by_severity"]]
        out.append(f"| {status} | " + " | ".join(cells) + " |")
    acc = summary["acceptance"]
    out += [
        "",
        "## Acceptance clauses (producer view)",
        "",
        "| Clause | State | Reason |",
        "| --- | --- | --- |",
        f"| Every cross-cutting finding dispositioned or exact-blocked on an external owner | {acc['clause_1_every_finding_dispositioned_or_exact_blocked']} | {cell(acc['clause_1_reason'])} |",
        f"| 0 EC-owned unresolved BLOCKER | {acc['clause_2_zero_ec_owned_unresolved_blocker']} | {cell(acc['clause_2_reason'])} |",
        f"| Independent verification recorded | {acc['clause_3_independent_verification_recorded']} | {cell(acc['clause_3_reason'])} |",
        "",
        "## EC-owned rows with severity BLOCKER",
        "",
    ]
    out += [f"- {rid}" for rid in summary["ec_owned_unresolved_blocker"]] or ["- none"]
    out += [
        "",
        "## OPEN_EC rows an agent can do now",
        "",
        "| Id | Work | Files | Proposed test |",
        "| --- | --- | --- | --- |",
    ]
    by_id = {row["id"]: row for row in rows}
    for rid in summary["open_ec_now"]:
        row = by_id[rid]
        out.append(f"| {cell(rid)} | {cell(row['settle'])} | {cell(', '.join(row['files']))} | {cell(row['test'])} |")
    out += ["", "## OPEN_EC rows that wait", "", "| Id | Severity | Waits for |", "| --- | --- | --- |"]
    for rid in summary["open_ec_waits"]:
        row = by_id[rid]
        out.append(f"| {cell(rid)} | {cell(row['severity'])} | {cell(row['settle'])} |")
    out += ["", "## All rows", "", "| Id | Severity | Status | Source | Title |", "| --- | --- | --- | --- | --- |"]
    for row in rows:
        src = row["source"]
        out.append(
            f"| {cell(row['id'])} | {cell(row['severity'])} | {row['status']} | {cell(src['path'])}:{src['line']} | {cell(row['title'][:140])} |"
        )
    out.append("")
    return "\n".join(out)


def build(root: Path = ROOT, verify_git: bool = False) -> tuple[str, str]:
    del root  # paths are anchored at module level so tests can monkeypatch the outputs only
    cache: dict[str, list[str]] = {}
    data = load_curated()
    w4 = w4_severities(cache)
    b_rows = derive_b_rows(cache, w4)
    apply_b_overrides(data.get("b_overrides", {}), b_rows, cache)
    rows = curated_rows(data, cache, w4) + b_rows
    sources = classify_sources(data, rows)
    problems = validate_rows(rows, cache, verify_git)
    if problems:
        raise RegisterError("; ".join(problems))
    register = {
        "version": 1,
        "item": "ECS-S5-42-D",
        "input_revision": INPUT_REVISION,
        "sources": sources,
        "summary": summarize(rows),
        "rows": rows,
    }
    json_text = json.dumps(register, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return json_text, render_md(register)


def validate_committed(verify_git: bool) -> list[str]:
    """Validate the committed JSON on its own, not through the rebuild."""
    try:
        data = json.loads(read(OUT_JSON))
    except (OSError, ValueError) as exc:
        return [f"cannot read {OUT_JSON.name}: {exc}"]
    rows = data.get("rows")
    if not isinstance(rows, list):
        return ["register JSON has no rows list"]
    cache: dict[str, list[str]] = {}
    try:
        return validate_rows(rows, cache, verify_git)
    except (KeyError, TypeError) as exc:
        return [f"register JSON is malformed: {exc!r}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit 1 on drift or an invalid register")
    parser.add_argument("--no-git", action="store_true", help="skip the ancestor check of FIXED commits")
    parser.add_argument("--show", action="store_true", help="print the resolved source line of every row")
    args = parser.parse_args(argv)
    verify_git = not args.no_git
    try:
        json_text, md_text = build(ROOT, verify_git)
    except RegisterError as exc:
        print(f"register error: {exc}", file=sys.stderr)
        return 1 if args.check else 2
    if args.show:
        cache: dict[str, list[str]] = {}
        for row in json.loads(json_text)["rows"]:
            src = row["source"]
            print(
                row["id"],
                row["status"],
                row["severity"],
                f"{src['path']}:{src['line']}",
                lines_of(src["path"], cache)[src["line"] - 1][:110],
            )
    if args.check:
        problems = []
        for path, text in ((OUT_JSON, json_text), (OUT_MD, md_text)):
            if not path.is_file():
                problems.append(f"{path.name} is missing")
            elif norm(path.read_bytes().decode("utf-8")) != text:
                problems.append(f"{path.name} drifted from the builder output")
        problems += validate_committed(verify_git)
        if problems:
            for problem in problems:
                print(f"check failed: {problem}", file=sys.stderr)
            return 1
        print("register is current")
        return 0
    for path, text in ((OUT_JSON, json_text), (OUT_MD, md_text)):
        path.write_bytes(text.encode("utf-8"))
    print(f"wrote {OUT_JSON.name} and {OUT_MD.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
