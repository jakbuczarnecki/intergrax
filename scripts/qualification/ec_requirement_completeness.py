"""EC-18 requirement completeness: Enterprise Campaign work items, findings and criteria C01-C25.

Reads repository records only; runs no test and changes nothing. Expected id sets come from the authoritative
sources (WBS, Campaign A findings, closure-criteria register). Every id must appear exactly once in the requirement
trace and have a recorded disposition backed by evidence. For findings the closure-criteria disposition rule applies:
a blocked or partial status is recorded but is not a disposition. Evidence receipts in prose are never parsed as
dispositions; they are only named next to an unsettled finding.

Exit codes: 0 no gap, 1 gaps, 2 a source is missing, unreadable or malformed (fail closed).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

QUALIFICATION = "docs/project/maintainers/qualification"
EQO = f"{QUALIFICATION}/enterprise_quality_oversight/eqo_closure"
ACCOUNTING = f"{EQO}/runs/ec_acceleration_03_4dc76c0e"

ROADMAP = f"{QUALIFICATION}/ENTERPRISE_CAMPAIGN_ROADMAP.md"
TRACE = f"{QUALIFICATION}/ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md"
CRITERIA = f"{QUALIFICATION}/ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md"
WBS = f"{EQO}/EQO_MASTER_COMPLETION_WBS.json"
DAG = f"{EQO}/EQO_MASTER_DEPENDENCY_DAG.json"
MATRIX = f"{EQO}/EQO_MASTER_CLOSURE_MATRIX.md"
FINDINGS = f"{QUALIFICATION}/enterprise_quality_oversight/campaign_a/findings/FINDINGS.jsonl"
TASK_ACCOUNTING = f"{ACCOUNTING}/TASK_151_ACCOUNTING.json"
W4_ACCOUNTING = f"{ACCOUNTING}/W4_186_ACCOUNTING.jsonl"
W3_PACKET = f"{ACCOUNTING}/W3_CONSOLIDATED_AUDIT_PACKET.json"
CRITERIA_ACCOUNTING = f"{ACCOUNTING}/C01_C25_ACCOUNTING.json"
OWNER_DELIVERY = f"{EQO}/runs/ec_acceleration_04_delta_02/PACKAGE_D_W4_OWNER_DELIVERY_EVIDENCE.jsonl"
CAMPAIGN_C = f"{EQO}/c"

# External ARCH-FREEZE milestones named by the requirement trace; they are not work items.
EXTERNAL_MILESTONES = frozenset({"FCS", "FCS ancestry", "M3", "ARCH-FREEZE-PT-Q02-GATE"})
SETTLED_FINDING_STATUSES = frozenset(
    {
        "ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION",
        "ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE",
        "ALREADY_CORRECTED_VERIFIED",
        "NONE_JUSTIFICATION_REUSED",
        "OWNER_PATCH_DELIVERED",
    }
)


class SourceError(Exception):
    """A source file is missing, unreadable or does not have the expected shape."""


@dataclass(frozen=True)
class Gap:
    kind: str  # work_item | finding | criterion
    code: str
    item: str
    detail: str = ""


@dataclass(frozen=True)
class Report:
    expected: dict[str, int]
    statuses: dict[str, dict[str, int]]
    gaps: tuple[Gap, ...]

    @property
    def verdict(self) -> str:
        return "GAPS" if self.gaps else "PASS"


def _text(root: Path, rel: str) -> str:
    try:
        return (root / rel).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise SourceError(f"{rel}: {type(exc).__name__}") from exc


def _json(root: Path, rel: str) -> object:
    try:
        return json.loads(_text(root, rel))
    except json.JSONDecodeError as exc:
        raise SourceError(f"{rel}: invalid JSON at line {exc.lineno}") from exc


def _records(value: object, rel: str, key: str) -> list[dict]:
    """A non-empty list of objects that all carry the string `key`."""
    if not isinstance(value, list) or not value:
        raise SourceError(f"{rel}: expected a non-empty list")
    if not all(isinstance(row, dict) and isinstance(row.get(key), str) and row[key] for row in value):
        raise SourceError(f"{rel}: every record needs a non-empty '{key}'")
    return value


def _field(root: Path, rel: str, name: str, key: str) -> list[dict]:
    document = _json(root, rel)
    if not isinstance(document, dict):
        raise SourceError(f"{rel}: expected an object")
    return _records(document.get(name), rel, key)


def _jsonl(root: Path, rel: str, key: str) -> list[dict]:
    try:
        rows = [json.loads(line) for line in _text(root, rel).splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise SourceError(f"{rel}: invalid JSON line") from exc
    return _records(rows, rel, key)


def _table(text: str, rel: str, heading: str, id_pattern: str) -> list[list[str]]:
    """Cells of the table rows under `heading` whose first cell matches `id_pattern`."""
    found = re.search(rf"^{re.escape(heading)}.*?$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not found:
        raise SourceError(f"{rel}: section '{heading}' not found")
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in found.group(1).splitlines()
        if line.startswith("|")
    ]
    matched = [row for row in rows if re.fullmatch(id_pattern, row[0])]
    if not matched:
        raise SourceError(f"{rel}: no rows under '{heading}'")
    return matched


def _once(kind: str, source: str, expected: set[str], ids: list[str]) -> list[Gap]:
    """Every expected id exactly once in `ids`, and nothing else."""
    counts = Counter(ids)
    gaps = [Gap(kind, f"{source}_MISSING", item) for item in sorted(expected - counts.keys())]
    gaps += [Gap(kind, f"{source}_DUPLICATE", i, f"{n} rows") for i, n in sorted(counts.items()) if n > 1]
    gaps += [Gap(kind, f"{source}_UNKNOWN_ID", item) for item in sorted(counts.keys() - expected)]
    return gaps


def _evidence(root: Path, kind: str, item: str, refs: object) -> list[Gap]:
    """Evidence references must exist, either next to the accounting or from the repository root."""
    if not isinstance(refs, list) or not refs:
        return [Gap(kind, "EVIDENCE_MISSING", item)]
    # A reference is a path, or an object that cites a `path` with a line and an excerpt.
    paths = [ref.get("path") if isinstance(ref, dict) else ref for ref in refs]
    return [
        Gap(kind, "EVIDENCE_UNRESOLVED", item, str(path))
        for path in paths
        if not (isinstance(path, str) and path and ((root / ACCOUNTING / path).is_file() or (root / path).is_file()))
    ]


def _declared(roadmap: str, pattern: str) -> re.Match[str]:
    found = re.search(pattern, roadmap)
    if not found:
        raise SourceError(f"{ROADMAP}: declared scope '{pattern}' not found")
    return found


def _dependencies(root: Path, tasks: list[dict], trace_rows: list[list[str]]) -> list[Gap]:
    ids = {task["TASK_ID"] for task in tasks}
    graph: dict[str, set[str]] = {}
    traced = {row[0]: row[-1] for row in trace_rows}
    gaps: list[Gap] = []
    for task in tasks:
        item, needs = task["TASK_ID"], task.get("Dependencies")
        if not isinstance(needs, list) or not all(isinstance(need, str) for need in needs):
            raise SourceError(f"{WBS}: {item} has no 'Dependencies' list")
        graph.setdefault(item, set()).update(needs)
        unknown = sorted(set(needs) - ids - EXTERNAL_MILESTONES)
        gaps += [Gap("work_item", "DEPENDENCY_UNKNOWN", item, need) for need in unknown]
        if item in traced:
            cell = {part.strip() for part in traced[item].split(",")} - {"", "—"}
            if cell != set(needs):
                gaps.append(Gap("work_item", "DEPENDENCY_TRACE_MISMATCH", item, traced[item]))

    def expand(node: str) -> list[str]:
        pattern = re.escape(node).replace(r"\*", r"\d+")
        return sorted(i for i in ids if re.fullmatch(pattern, i)) if "*" in node else [node]

    for edge in _field(root, DAG, "edges", "from"):
        if not isinstance(edge.get("to"), str):
            raise SourceError(f"{DAG}: edge without 'to'")
        sources, targets = expand(edge["from"]), expand(edge["to"])
        for node, found in ((edge["from"], sources), (edge["to"], targets)):
            if not found or any(n not in ids | EXTERNAL_MILESTONES for n in found):
                gaps.append(Gap("work_item", "DEPENDENCY_UNKNOWN", node, "dependency DAG"))
        # A wildcard on both sides is per work area (WB01 to WB01), not every pair.
        if "*" in edge["from"] and "*" in edge["to"]:
            pairs = list(zip(sources, targets))
        else:
            pairs = [(source, target) for source in sources for target in targets]
        for source, target in pairs:
            graph.setdefault(target, set()).add(source)
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as exc:
        gaps.append(Gap("work_item", "DEPENDENCY_CYCLE", " -> ".join(exc.args[1])))
    return list(dict.fromkeys(gaps))


def _work_items(root: Path, roadmap: str, trace: str) -> tuple[int, Counter[str], list[Gap]]:
    kind = "work_item"
    tasks = _field(root, WBS, "tasks", "TASK_ID")
    listed = [task["TASK_ID"] for task in tasks]
    expected = set(listed)
    gaps = [Gap(kind, "SOURCE_DUPLICATE", i) for i, n in Counter(listed).items() if n > 1]
    declared = int(_declared(roadmap, r"the (\d+) source work items")[1])
    if declared != len(expected):
        gaps.append(Gap(kind, "COUNT_MISMATCH", "work items", f"roadmap {declared}, WBS {len(expected)}"))

    rows = _table(trace, TRACE, "## WBS coverage", r"EQO-\S+")
    gaps += _once(kind, "TRACE", expected, [row[0] for row in rows])
    gaps += [Gap(kind, "TRACE_NO_ACCEPTANCE", row[0]) for row in rows if len(row) < 3 or not row[1]]

    records = _field(root, TASK_ACCOUNTING, "records", "task_id")
    gaps += _once(kind, "DISPOSITION", expected, [record["task_id"] for record in records])
    status_of = {record["task_id"]: str(record.get("status") or "") for record in records}
    needs = {task["TASK_ID"]: task.get("Dependencies") or [] for task in tasks}
    for record in records:
        item, status = record["task_id"], status_of[record["task_id"]]
        gaps += _evidence(root, kind, item, record.get("evidence_refs"))
        if not status:
            gaps.append(Gap(kind, "STATUS_MISSING", item))
        elif status in ("PARTIAL", "BLOCKED") and not record.get("exact_blocker"):
            gaps.append(Gap(kind, "BLOCKER_NOT_NAMED", item, status))
        elif status == "ACCEPTED" and (
            record.get("exact_blocker") or any(status_of.get(n, "ACCEPTED") != "ACCEPTED" for n in needs.get(item, []))
        ):
            gaps.append(Gap(kind, "STATUS_EXCEEDS_EVIDENCE", item, "open blocker or unaccepted dependency"))
    gaps += _dependencies(root, tasks, rows)
    return len(expected), Counter(status_of.values()), gaps


def _campaign_c_records(root: Path) -> list[tuple[str, str, bool]]:
    paths = sorted((root / CAMPAIGN_C).glob("*/CLOSURE.md"))
    if not paths:
        raise SourceError(f"{CAMPAIGN_C}: no Campaign C closure records")
    records = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        text = _text(root, rel)
        finding = re.search(r"\*\*Finding:\*\*\s*`?(EQOA-A\d-\d{3})", text)
        status = re.search(r"\*\*Disposition:\*\*\s*`([A-Z_]+)`", text)
        if not finding or not status:
            raise SourceError(f"{rel}: no finding id or disposition")
        records.append((finding[1], status[1], True))
    return records


def _findings(root: Path, roadmap: str, trace: str) -> tuple[int, Counter[str], list[Gap]]:
    kind = "finding"
    source = _jsonl(root, FINDINGS, "finding_id")
    listed = [row["finding_id"] for row in source]
    expected = set(listed)
    gaps = [Gap(kind, "SOURCE_DUPLICATE", i) for i, n in Counter(listed).items() if n > 1]
    declared = int(_declared(roadmap, r"(\d+) Campaign A findings")[1])
    if declared != len(expected):
        gaps.append(Gap(kind, "COUNT_MISMATCH", "findings", f"roadmap {declared}, source {len(expected)}"))
    rows = _table(trace, TRACE, "## Finding coverage", r"EQOA-\S+")
    gaps += _once(kind, "TRACE", expected, [row[0] for row in rows])

    # (finding, status, evidence present); the later owner delivery replaces the accounting status it covers.
    w4 = _jsonl(root, W4_ACCOUNTING, "finding_id")
    delivery = _jsonl(root, OWNER_DELIVERY, "finding_id")
    delivered = {
        row["finding_id"]: (
            str(row.get("disposition") or ""),
            row.get("validation_result") == "PASS" and bool(row.get("tested_sha")),
        )
        for row in delivery
    }
    gaps += [
        Gap(kind, "DISPOSITION_DUPLICATE", i, "owner delivery")
        for i, n in Counter(r["finding_id"] for r in delivery).items()
        if n > 1
    ]
    gaps += [
        Gap(kind, "DISPOSITION_UNKNOWN_ID", i, "owner delivery without accounting row")
        for i in sorted(delivered.keys() - {r["finding_id"] for r in w4})
    ]
    records: list[tuple[str, str, bool]] = []
    for row in w4:
        item, status = row["finding_id"], str(row.get("status") or "")
        refs = [*(row.get("evidence_refs") or []), *(row.get("source_evidence_paths") or [])]
        if item in delivered:
            records.append((item, *delivered[item]))
            continue
        records.append((item, status, bool(refs)))
        if status in SETTLED_FINDING_STATUSES and refs:
            gaps += _evidence(root, kind, item, row.get("evidence_refs") or refs)
    records += _campaign_c_records(root)

    merged = {r["finding_id"]: r.get("merged_into") for r in source if r.get("status") == "MERGED"}
    recorded = {item: (status, backed) for item, status, backed in records}
    for item, target in merged.items():
        if item not in recorded and target in recorded:
            records.append((item, *recorded[target]))
    ids = [item for item, _, _ in records]
    gaps += [Gap(kind, "DISPOSITION_DUPLICATE", i, f"{n} records") for i, n in Counter(ids).items() if n > 1]
    gaps += [Gap(kind, "DISPOSITION_UNKNOWN_ID", i) for i in sorted(set(ids) - expected)]

    area_of = {
        finding: workstream["workstream"]
        for workstream in _field(root, W3_PACKET, "workstreams", "workstream")
        for finding in workstream.get("finding_ids") or []
    }
    receipts = {
        path.name: set(re.findall(r"A\d-\d{3}", _text(root, path.relative_to(root).as_posix())))
        for path in sorted((root / QUALIFICATION).glob("EC*_RECEIPT.md"))
        if not path.name.startswith("EC18_")
    }

    def mentioned(item: str) -> str:
        names = [name for name, named in receipts.items() if item.removeprefix("EQOA-") in named]
        return f"; named in {', '.join(names)}" if names else ""

    for item in sorted(expected - set(ids)):
        where = f"{area_of[item]} work-area evidence only" if item in area_of else "no record"
        gaps.append(Gap(kind, "DISPOSITION_MISSING", item, where + mentioned(item)))
    for item, status, backed in records:
        if status not in SETTLED_FINDING_STATUSES:
            gaps.append(Gap(kind, "NOT_SETTLED", item, (status or "no status") + mentioned(item)))
        elif not backed:
            gaps.append(Gap(kind, "STATUS_EXCEEDS_EVIDENCE", item, f"{status} without evidence"))
    statuses = Counter(status for _, status, _ in records)
    statuses["(no per-finding record)"] = len(expected - set(ids))
    return len(expected), statuses, gaps


def _criteria(root: Path, roadmap: str, trace: str) -> tuple[int, Counter[str], list[Gap]]:
    kind = "criterion"
    listed = [row[0] for row in _table(_text(root, CRITERIA), CRITERIA, "## Criteria", r"C\d{2}")]
    expected = set(listed)
    gaps = [Gap(kind, "SOURCE_DUPLICATE", i) for i, n in Counter(listed).items() if n > 1]
    span = _declared(roadmap, r"\| EC-18 / R18 \|.*?\bC(\d{2})-C(\d{2})\b")
    declared = {f"C{n:02d}" for n in range(int(span[1]), int(span[2]) + 1)}
    gaps += [Gap(kind, "SOURCE_MISSING", item) for item in sorted(declared - expected)]
    gaps += [Gap(kind, "SOURCE_UNKNOWN_ID", item) for item in sorted(expected - declared)]
    expected |= declared

    traced = _table(trace, TRACE, "## C01–C25 coverage", r"C\d{2}")
    matrix = _table(_text(root, MATRIX), MATRIX, "# EQO master closure matrix", r"C\d{2}")
    records = _field(root, CRITERIA_ACCOUNTING, "rows", "id")
    gaps += _once(kind, "TRACE", expected, [row[0] for row in traced])
    gaps += _once(kind, "MATRIX", expected, [row[0] for row in matrix])
    gaps += _once(kind, "DISPOSITION", expected, [record["id"] for record in records])
    status_of = {record["id"]: str(record.get("status") or "") for record in records}
    for record in records:
        ref = record.get("evidence_ref")
        gaps += _evidence(root, kind, record["id"], [ref] if ref else [])
        if not status_of[record["id"]]:
            gaps.append(Gap(kind, "STATUS_MISSING", record["id"]))
    for source, rows in (("trace", traced), ("matrix", matrix)):
        for row in rows:
            if row[0] in status_of and row[1] != status_of[row[0]]:
                detail = f"{source} {row[1]}, accounting {status_of[row[0]]}"
                gaps.append(Gap(kind, "STATUS_CONFLICT", row[0], detail))
    return len(expected), Counter(status_of.values()), gaps


def check(root: Path) -> Report:
    roadmap, trace = _text(root, ROADMAP), _text(root, TRACE)
    results = {
        "work_item": _work_items(root, roadmap, trace),
        "finding": _findings(root, roadmap, trace),
        "criterion": _criteria(root, roadmap, trace),
    }
    return Report(
        expected={kind: total for kind, (total, _, _) in results.items()},
        statuses={kind: dict(sorted(statuses.items())) for kind, (_, statuses, _) in results.items()},
        gaps=tuple(
            sorted((g for _, _, gaps in results.values() for g in gaps), key=lambda g: (g.kind, g.code, g.item))
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)
    try:
        report = check(args.root)
    except SourceError as exc:
        print(f"EC-18 completeness: ERROR {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"verdict": report.verdict, **asdict(report)}, indent=2))
    else:
        print(f"EC-18 completeness: {report.verdict} ({len(report.gaps)} gaps)")
        for kind, total in report.expected.items():
            print(f"{kind}: expected {total}, statuses {report.statuses[kind]}")
        for gap in report.gaps:
            line = f"{gap.kind} {gap.code} {gap.item} {gap.detail}".rstrip()
            print(line.encode("ascii", "backslashreplace").decode())  # Windows consoles are not UTF-8
    return 1 if report.gaps else 0


if __name__ == "__main__":
    raise SystemExit(main())
