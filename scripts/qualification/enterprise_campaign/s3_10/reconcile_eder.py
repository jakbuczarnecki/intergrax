#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""ECS-S3-10: evidence-debt register reconciliation (read-only, deterministic).

Recomputes, from ``register.jsonl`` and the tracked dossier sources, the counts demanded by ECS-S3-10:
unique ``reg_id``, duplicates, orphans (a row without a resolvable origin, a source entry without exactly
one accounting category) and the verification of the identity "before values" of every row (origin,
title, owner text, source line, evidence pointers) against the source record. Severity, class and
disposition are later items (ECS-S3-11, -14, -15) and are not compared. The register is never written.
Output is a JSON document without timestamps; same inputs give the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess  # noqa: S404
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
REGISTER_DIR = REPO_ROOT / "docs/project/maintainers/qualification/enterprise_debt_register"
CAMPAIGN_A = REPO_ROOT / "docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a"

EXPECTED_ROWS = 1073
VERIFIED = "VERIFIED"
UNVERIFIABLE_UNTRACKED = "NOT_VERIFIABLE_UNTRACKED_PRIMARY_SOURCE"
FAILED = "FAILED"

_EVIDENCE = re.compile(r"^(?P<path>.+?)@(?P<sha>[0-9a-f]{40})(?::(?P<first>\d+)(?:-(?P<last>\d+))?)?$")

Row = Mapping[str, Any]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


class GitBlobs:
    """Existence and line count of ``<sha>:<path>`` through one ``git cat-file --batch`` process."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], int | None] = {}
        self._proc = subprocess.Popen(  # noqa: S603
            ["git", "cat-file", "--batch"],  # noqa: S607
            cwd=REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def lines(self, sha: str, path: str) -> int | None:
        """Line count of the blob, or None when the object does not exist."""
        key = (sha, path)
        if key in self._cache:
            return self._cache[key]
        assert self._proc.stdin is not None and self._proc.stdout is not None  # noqa: S101
        self._proc.stdin.write(f"{sha}:{path}\n".encode())
        self._proc.stdin.flush()
        header = self._proc.stdout.readline().decode().strip()
        result: int | None = None
        if not header.endswith(" missing"):
            parts = header.split()
            size = int(parts[2])
            data = self._proc.stdout.read(size)
            self._proc.stdout.read(1)
            if parts[1] == "blob":
                result = data.count(b"\n") + (0 if data.endswith(b"\n") or not data else 1)
        self._cache[key] = result
        return result

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.wait()


def check_evidence_pointer(pointer: str, blobs: GitBlobs) -> str | None:
    """None when the tracked pointer resolves, else a reason. ``ws:`` pointers are not tracked."""
    match = _EVIDENCE.match(pointer)
    if not match:
        return "unparsable pointer"
    count = blobs.lines(match["sha"], match["path"])
    if count is None:
        return f"object {match['sha'][:12]}:{match['path']} missing"
    for key in ("first", "last"):
        if match[key] and int(match[key]) > count:
            return f"line {match[key]} beyond {count} lines"
    return None


def expand_range(text: str) -> list[str]:
    """Expand ``G4-0501..G4-0507`` or ``G4-0501..0507`` to uids; a single uid stays itself."""
    if ".." not in text:
        return [text]
    left, right = text.split("..", 1)
    prefix, _, first = left.rpartition("-")
    last = right.rpartition("-")[2]
    width = len(first)
    return [f"{prefix}-{n:0{width}d}" for n in range(int(first), int(last) + 1)]


def anchor(row: Row) -> str | None:
    path = row.get("source_dossier_path")
    return path.split("#", 1)[1] if isinstance(path, str) and "#" in path else None


POINTER_CAP = 8
NARRATIVE_CAP = 240


def compare_evidence(row: Row, source: Sequence[str], truncations: dict[str, list[str]]) -> list[str]:
    """Compare the row evidence with the dossier evidence list.

    The ingest keeps at most ``POINTER_CAP`` pointers and cuts a narrative string at ``NARRATIVE_CAP``
    characters. Such a projection is recorded in ``truncations``; any other difference is a problem.
    """
    src_pointers = [s for s in source if s.startswith("ws:") or _EVIDENCE.match(s)]
    src_narrative = [s for s in source if s not in src_pointers]
    row_pointers = list(row["source_evidence"])
    row_narrative = list(row.get("source_evidence_narrative", []))
    problems: list[str] = []
    if not set(row_pointers) <= set(src_pointers):
        problems.append("source_evidence holds a pointer absent from the dossier")
    elif len(row_pointers) != min(POINTER_CAP, len(src_pointers)):
        problems.append(
            f"source_evidence keeps {len(row_pointers)} of {len(src_pointers)} pointers (cap {POINTER_CAP})"
        )
    elif len(row_pointers) < len(src_pointers):
        truncations.setdefault(row["reg_id"], []).append(f"pointers {len(row_pointers)}/{len(src_pointers)}")
    if len(row_narrative) != len(src_narrative):
        problems.append("narrative evidence count differs")
    else:
        for kept, full in zip(sorted(row_narrative), sorted(src_narrative), strict=True):
            if kept == full:
                continue
            if len(kept) == NARRATIVE_CAP and full.startswith(kept):
                truncations.setdefault(row["reg_id"], []).append(f"narrative cut at {NARRATIVE_CAP}")
            else:
                problems.append("narrative evidence differs")
    return problems


SOURCES_DIR = REPO_ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-10/sources"
_TOKEN = re.compile(r"T-IGX-\d+-[A-Z]|T-AF2-[A-Z0-9-]+|#\d+|PT-[A-Z0-9]+|DP-\d+|Q-WA-\d+|A4-\d+|W\d|[\w/]+\.py|\(S2b\)")


def verify_excerpt_row(row: Row) -> tuple[list[str], dict[str, Any]]:
    """Verify a post-ingest row against the tracked verbatim excerpt of its untracked primary source.

    The excerpt files are bound to ``sources/MANIFEST.json`` by sha256. The origin id and every
    ticket, node, PR, path or decision token of the row title and owner text must occur in the excerpt.
    """
    problems: list[str] = []
    manifest = json.loads((SOURCES_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    names = manifest["rows"].get(row["reg_id"], [])
    if not names:
        return ["no excerpt registered in sources/MANIFEST.json"], {}
    text = ""
    for name in names:
        data = (SOURCES_DIR / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["excerpts"][name]["sha256"]:
            problems.append(f"excerpt {name} digest differs from MANIFEST.json")
        text += data.decode("utf-8")
    origin_id = row["origin"]["id"]
    suffix = re.match(r"^(.+?)-(b\d)(b\d)$", origin_id)
    needed = {origin_id} if origin_id in text else set(suffix.groups()) if suffix else {origin_id}
    needed |= set(_TOKEN.findall(row["title"] + " " + row["owner_raw"]))
    missing = sorted(token for token in needed if token not in text)
    if missing:
        problems.append(f"tokens absent from the excerpt: {missing}")
    uncovered = [ev for ev in row["source_evidence"] if ev.startswith("ws:") and "FOLLOW_UPS.md" not in ev]
    note = {
        "excerpts": names,
        "tokens_checked": len(needed),
        "tokens_missing": missing,
        "workspace_pointers_not_covered": uncovered,
    }
    return problems, note


def verify_rows(
    rows: Sequence[Row],
    findings: Mapping[str, Mapping[str, Any]],
    entries: Mapping[str, Mapping[str, Any]],
    blobs: GitBlobs,
    truncations: dict[str, list[str]],
    excerpt_notes: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    verdicts: dict[str, dict[str, Any]] = {}
    for row in rows:
        origin = row["origin"]
        problems: list[str] = []
        basis = row.get("ingest_basis")
        source: Mapping[str, Any] | None = None
        status = VERIFIED
        if origin["kind"] == "EQOA_FINDING":
            source = findings.get(origin["id"])
            if source is None:
                problems.append("origin.id not in FINDINGS.jsonl")
            else:
                if row["title"] != source["title"][:600]:
                    problems.append("title differs")
                if row["owner_raw"] != source.get("owner"):
                    problems.append("owner_raw differs")
                problems.extend(compare_evidence(row, source.get("evidence", []), truncations))
                if anchor(row) != origin["id"]:
                    problems.append("source_dossier_path anchor differs")
        elif origin["kind"] == "A7_ENTRY":
            source = entries.get(origin["id"])
            if source is None:
                problems.append("origin.id not in A7/entries.jsonl uid")
            else:
                if row["title"] != source["title"][:600]:
                    problems.append("title differs")
                if row["owner_raw"] != source.get("owner"):
                    problems.append("owner_raw differs")
                if origin.get("entry_id") != source.get("entry_id"):
                    problems.append("entry_id differs")
                if origin.get("src_line") != source.get("line"):
                    problems.append("src_line differs")
                problems.extend(compare_evidence(row, source.get("evidence", []), truncations))
                if anchor(row) != origin["id"]:
                    problems.append("source_dossier_path anchor differs")
        elif basis == "IIAC_MANIFEST_POINTER":
            uids = expand_range(anchor(row) or "")
            missing = [u for u in uids if u not in entries]
            if missing:
                problems.append(f"range uids missing: {missing[:3]}")
            else:
                declared = re.search(r"\((\d+) limitations", row["title"])
                if not declared or int(declared[1]) != len(uids):
                    problems.append("limitation count in title differs from range size")
                if any(entries[u].get("source") != "IIAC manifest limitations" for u in uids):
                    problems.append("range entry from another register")
            if not any(origin["id"] in ev for ev in row["source_evidence"]):
                problems.append("manifest path not in source_evidence")
        elif basis in {"SKIP_CATEGORY", "NA_CATEGORY"}:
            source_path = anchor(row) or str(row.get("source_dossier_path", ""))
            target = REPO_ROOT / str(row["source_dossier_path"]).split("#", 1)[0]
            if not target.is_file():
                problems.append(f"source file missing: {source_path}")
        elif basis == "POST_INGEST_REGISTER_ITEM":
            row_problems, note = verify_excerpt_row(row)
            problems.extend(row_problems)
            excerpt_notes[row["reg_id"]] = note
        else:
            problems.append(f"unknown origin kind/basis {origin['kind']}/{basis}")
        for pointer in row["source_evidence"]:
            if pointer.startswith("ws:"):
                continue
            reason = check_evidence_pointer(pointer, blobs)
            if reason:
                problems.append(f"evidence: {reason}")
        if problems:
            status = FAILED
        verdicts[row["reg_id"]] = {"status": status, "problems": problems}
    return verdicts


def account_sources(
    rows: Sequence[Row], entries: Mapping[str, Mapping[str, Any]], exclusions: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, str], Counter[str]]:
    """Classify every A7 entry into exactly one accounting category."""
    row_uids = {r["origin"]["id"] for r in rows if r["origin"]["kind"] == "A7_ENTRY"}
    pointer_uids: Counter[str] = Counter()
    for row in rows:
        if row.get("ingest_basis") == "IIAC_MANIFEST_POINTER":
            pointer_uids.update(expand_range(anchor(row) or ""))
    excluded = {e["uid"] for e in exclusions}
    category: dict[str, str] = {}
    for uid, entry in entries.items():
        hits = [
            name
            for name, hit in (
                ("ROW", uid in row_uids),
                ("IIAC_POINTER_COVERED", pointer_uids[uid] > 0),
                ("EXCLUDED_NOT_AN_ENTRY_OPEN_UNKNOWN", uid in excluded),
            )
            if hit
        ]
        if len(hits) > 1:
            category[uid] = "DOUBLE:" + "+".join(hits)
        elif hits:
            category[uid] = hits[0]
        elif entry["kind"] == "NOT_AN_ENTRY":
            category[uid] = "NOT_AN_ENTRY_OTHER"
        elif entry["currency"] in {"RESOLVED", "CLOSED", "SUPERSEDED"}:
            category[uid] = "RESOLVED_CLOSED_SUPERSEDED_NOT_INGESTED"
        else:
            category[uid] = "ORPHAN_SOURCE"
    return category, Counter(category.values())


def compute(register_dir: Path) -> dict[str, Any]:
    register_path = register_dir / "register.jsonl"
    rows = read_jsonl(register_path)
    findings = {f["finding_id"]: f for f in read_jsonl(CAMPAIGN_A / "findings/FINDINGS.jsonl")}
    entries = {e["uid"]: e for e in read_jsonl(CAMPAIGN_A / "A7/entries.jsonl")}
    exclusions = read_jsonl(register_dir / "exclusions.jsonl")

    ids = [r["reg_id"] for r in rows]
    id_counts = Counter(ids)
    duplicates = sorted(i for i, n in id_counts.items() if n > 1)
    origin_counts = Counter(r["origin"]["id"] for r in rows if r.get("lifecycle_state") != "SUPERSEDED")
    duplicate_origins = sorted(i for i, n in origin_counts.items() if n > 1)

    truncations: dict[str, list[str]] = {}
    excerpt_notes: dict[str, dict[str, Any]] = {}
    blobs = GitBlobs()
    try:
        verdicts = verify_rows(rows, findings, entries, blobs, truncations, excerpt_notes)
    finally:
        blobs.close()
    by_status = Counter(v["status"] for v in verdicts.values())
    failed = {k: v["problems"] for k, v in verdicts.items() if v["status"] == FAILED}
    untracked = sorted(k for k, v in verdicts.items() if v["status"] == UNVERIFIABLE_UNTRACKED)

    category, category_counts = account_sources(rows, entries, exclusions)
    orphan_sources = sorted(u for u, c in category.items() if c == "ORPHAN_SOURCE" or c.startswith("DOUBLE:"))
    orphan_rows = sorted(
        r["reg_id"]
        for r in rows
        if (r["origin"]["kind"] == "EQOA_FINDING" and r["origin"]["id"] not in findings)
        or (r["origin"]["kind"] == "A7_ENTRY" and r["origin"]["id"] not in entries)
    )
    finding_ids_in_rows = {r["origin"]["id"] for r in rows if r["origin"]["kind"] == "EQOA_FINDING"}
    findings_not_in_rows = sorted(set(findings) - finding_ids_in_rows)
    reconciliation = json.loads((register_dir / "reconciliation.json").read_text(encoding="utf-8"))

    return {
        "register": "docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl",
        "register_sha256": hashlib.sha256(register_path.read_bytes()).hexdigest(),
        "rows_total": len(rows),
        "rows_expected": EXPECTED_ROWS,
        "rows_by_id_prefix": dict(sorted(Counter(i.rsplit("-", 1)[0] for i in ids).items())),
        "unique_reg_id": len(id_counts),
        "duplicate_reg_id": duplicates,
        "duplicate_origin_id": duplicate_origins,
        "orphan_rows": orphan_rows,
        "orphan_sources": orphan_sources,
        "findings_in_source": len(findings),
        "findings_not_in_rows": findings_not_in_rows,
        "a7_entries_in_source": len(entries),
        "a7_accounting": dict(sorted(category_counts.items())),
        "before_values": {
            "rows_verified": by_status.get(VERIFIED, 0),
            "rows_failed": by_status.get(FAILED, 0),
            "rows_not_verifiable_untracked_primary": by_status.get(UNVERIFIABLE_UNTRACKED, 0),
            "not_verifiable_reg_ids": untracked,
            "post_ingest_excerpt_checks": dict(sorted(excerpt_notes.items())),
            "failed": failed,
            "ingest_projection_rows": len(truncations),
            "ingest_projection": dict(sorted(truncations.items())),
            "ingest_projection_rule": (
                f"row keeps at most {POINTER_CAP} dossier pointers and cuts narrative at {NARRATIVE_CAP} characters; "
                "kept values equal the source, the full list stays in the dossier"
            ),
            "compared_fields": [
                "origin.id and kind resolve in the tracked dossier source",
                "title (first 600 characters), owner_raw, origin.entry_id, origin.src_line",
                "source_evidence equals the dossier evidence list",
                "every tracked path@sha[:line] pointer resolves to a git blob (line within file)",
                "IIAC pointer: uid range exists, limitation count equals title count",
                "post-ingest rows: origin id and title/owner tokens occur in the tracked verbatim excerpt (sources/)",
            ],
            "not_compared": "severity, classification, disposition, impact (ECS-S3-11, ECS-S3-14, ECS-S3-15)",
        },
        "reconciliation_json_rows_total": reconciliation.get("rows_total"),
        "reconciliation_json_agrees": reconciliation.get("rows_total") == len(rows),
        "single_register": sorted(
            str(p.relative_to(REPO_ROOT)).replace("\\", "/")
            for p in (REPO_ROOT / "docs/project/maintainers/qualification").rglob("register.jsonl")
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-dir", type=Path, default=REGISTER_DIR)
    parser.add_argument("--output", type=Path, default=None, help="write the JSON result to this file")
    args = parser.parse_args(argv)
    result = compute(args.register_dir)
    text = json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.flush()
    bv = result["before_values"]
    ok = (
        result["rows_total"] == EXPECTED_ROWS
        and result["unique_reg_id"] == EXPECTED_ROWS
        and not result["duplicate_reg_id"]
        and not result["orphan_rows"]
        and not result["orphan_sources"]
        and bv["rows_failed"] == 0
        and bv["rows_verified"] == EXPECTED_ROWS
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
