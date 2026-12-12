# © Artur Czarnecki. All rights reserved.
"""ECS-S1-16 F-4: read-only campaign-wide no-gate-bypass audit.

For every first-parent commit on the integration branch between the campaign baseline and the audited head:
the pull request that produced it, the checks the merge policy required at that time (the policy file of the
first parent), the result of each on the pull request head SHA, and the verdict.
Reads only: git log, rev-parse, show and gh pr list
(statusCheckRollup is the rollup of the PR head commit).

Usage: python audit_no_gate_bypass.py --head <sha> [--out-dir <dir>] [--gh-json <file>]
Limits: the rollup holds the latest run per check; a re-run replaces an earlier red result, which this script
cannot see. Squash merges only expose the PR head SHA through the API.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

BASELINE = "a3ca484201a870039925a07d756c21c3fc34400a"
POLICY = "governance/merge_policy/protected_paths.yaml"
ACCEPTED = {"SUCCESS", "SKIPPED", "NEUTRAL"}
GUARD_MARK = "through igx_gov"


def git(*args: str) -> str:
    out = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", check=False)
    return out.stdout if out.returncode == 0 else ""


def _gh_window(start: datetime, end: datetime, fields: str, depth: int = 0) -> list[dict]:
    """One ``gh pr list`` call for PRs merged in [start, end); halves the window on a timeout or a full page."""
    search = f"merged:{start:%Y-%m-%dT%H:%M:%SZ}..{end:%Y-%m-%dT%H:%M:%SZ}"
    limit = 60
    res = subprocess.run(
        [
            "gh",
            "pr",
            "list",
            "--state",
            "merged",
            "--base",
            "development",
            "--limit",
            str(limit),
            "--search",
            search,
            "--json",
            fields,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    data = json.loads(res.stdout) if res.returncode == 0 and res.stdout.strip() else None
    if data is not None and len(data) < limit:
        return data
    if depth > 8 or (end - start) < timedelta(minutes=2):
        raise SystemExit(f"window {search} cannot be read completely: {res.stderr.strip()[:200]}")
    mid = start + (end - start) / 2
    return _gh_window(start, mid, fields, depth + 1) + _gh_window(mid, end, fields, depth + 1)


def load_prs(gh_json: Path | None) -> list[dict]:
    if gh_json is not None:
        return json.loads(gh_json.read_text(encoding="utf-8"))
    fields = "number,headRefOid,mergeCommit,mergedAt,mergedBy,baseRefName,title,statusCheckRollup"
    start = datetime.fromisoformat(git("log", "-1", "--format=%cI", BASELINE).strip()).astimezone(UTC)
    start -= timedelta(hours=1)
    end = datetime.now(UTC) + timedelta(hours=1)
    prs: dict[int, dict] = {}
    step = timedelta(hours=12)
    cursor = start
    while cursor < end:
        for pr in _gh_window(cursor, min(cursor + step, end), fields):
            prs[pr["number"]] = pr
        cursor += step
    return list(prs.values())


def rollup(pr: dict) -> dict[str, str]:
    """Check name ``<workflow> / <job>`` -> conclusion (or status when not completed)."""
    result: dict[str, str] = {}
    for item in pr.get("statusCheckRollup") or []:
        if item.get("__typename") == "StatusContext":
            name, value = item.get("context", "?"), item.get("state", "?")
        else:
            wf, job = item.get("workflowName") or "", item.get("name", "?")
            name = f"{wf} / {job}" if wf else job
            value = item.get("conclusion") or item.get("status") or "?"
        # Several runs of one check: keep the worst (a red one must not vanish behind a later green one).
        prev = result.get(name)
        result[name] = value if prev is None or (value not in ACCEPTED and prev in ACCEPTED) else prev
    return result


_policy_cache: dict[str, dict] = {}


def policy_at(rev: str) -> tuple[str, dict]:
    blob = git("rev-parse", f"{rev}:{POLICY}").strip()
    if not blob:
        return "", {}
    if blob not in _policy_cache:
        _policy_cache[blob] = yaml.safe_load(git("show", blob)) or {}
    return blob, _policy_cache[blob]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--trace-path", action="append", default=[], help="path whose last change is traced")
    ap.add_argument("--gh-json", type=Path, default=None, help="read the PR records from this file instead of gh")
    ap.add_argument("--gh-save", type=Path, default=None, help="write the PR records read from gh to this file")
    args = ap.parse_args()
    head = git("rev-parse", args.head).strip()
    prs = load_prs(args.gh_json)
    if args.gh_save is not None:
        args.gh_save.write_text(json.dumps(prs), encoding="utf-8")
    by_merge = {(p.get("mergeCommit") or {}).get("oid"): p for p in prs}
    by_number = {p["number"]: p for p in prs}

    raw = git("log", "--first-parent", "-z", "--format=%H%x1f%P%x1f%cI%x1f%B", f"{BASELINE}..{head}")
    rows = []
    for entry in filter(None, raw.split("\0")):
        sha, parents, when, body = entry.split("\x1f", 3)
        first_parent = parents.split()[0]
        pr = by_merge.get(sha)
        subject = body.splitlines()[0] if body else ""
        anomalies = []
        if pr is None:
            m = re.search(r"\(#(\d+)\)\s*$", subject)
            pr = by_number.get(int(m.group(1))) if m else None
            if pr is not None:
                anomalies.append(
                    "commit carries the PR number in its subject but is not the merge commit GitHub recorded "
                    f"({(pr.get('mergeCommit') or {}).get('oid')}); the PR head SHA is used for the check results"
                )
        if len(parents.split()) == 1 and not git("diff-tree", "--no-commit-id", "-r", "--name-only", sha).strip():
            anomalies.append("commit changes no file (empty squash commit)")
        blob, pol = policy_at(first_parent)
        own_blob, _ = policy_at(sha)
        required = list(pol.get("required_checks") or [])
        informational = list(pol.get("informational_checks") or [])
        row = {
            "merge_sha": sha,
            "date": when,
            "subject": subject,
            "anomalies": anomalies,
            "parents": len(parents.split()),
            "pr": pr["number"] if pr else None,
            "pr_head_sha": pr["headRefOid"] if pr else None,
            "merged_by": ((pr or {}).get("mergedBy") or {}).get("login"),
            "via_guard_message": GUARD_MARK in body,
            "policy_blob": blob,
            "policy_changed_by_this_merge": bool(own_blob and own_blob != blob),
            "required_at_that_time": required,
            "informational_at_that_time": informational,
        }
        if pr is None:
            row.update(verdict="NO_PR", explanation="commit on the first-parent line without a merged PR record")
            rows.append(row)
            continue
        res = rollup(pr)
        row["required_results"] = {name: res.get(name, "MISSING") for name in required}
        bad_required = {n: v for n, v in row["required_results"].items() if v not in ACCEPTED}
        skipped_required = [n for n, v in row["required_results"].items() if v == "SKIPPED"]
        other_non_green = {
            n: v for n, v in res.items() if v not in ACCEPTED and n not in required and n not in informational
        }
        info_non_green = {n: v for n, v in res.items() if v not in ACCEPTED and n in informational}
        row.update(
            checks_total=len(res),
            all_results=res,
            required_not_green=bad_required,
            required_skipped=skipped_required,
            other_non_green_not_informational=other_non_green,
            informational_non_green=info_non_green,
        )
        if not required and not pol:
            verdict, why = "NO_POLICY", "no merge policy file at the first parent"
        elif bad_required:
            verdict, why = "VIOLATION_REQUIRED", "a required check was red, pending or missing on the head SHA"
        elif other_non_green:
            verdict, why = "VIOLATION_FAIL_CLOSED", "a non-informational, non-required check was non-green"
        elif skipped_required:
            verdict, why = "REQUIRED_SKIPPED", "a required check was SKIPPED (the policy accepts SKIPPED)"
        else:
            verdict, why = "CLEAN", "all required checks SUCCESS/NEUTRAL; no other non-green check"
        row.update(verdict=verdict, explanation=why)
        rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "NO_GATE_BYPASS_AUDIT.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    trace = {}
    by_sha = {r["merge_sha"]: r for r in rows}
    for path in args.trace_path:
        last = git("log", "--first-parent", "-1", "--format=%H%x1f%cI%x1f%s", head, "--", f":(top){path}").strip()
        sha, when, subj = (last.split("\x1f") + ["", ""])[:3]
        row = by_sha.get(sha)
        trace[path] = (
            {k: row.get(k) for k in ("merge_sha", "date", "pr", "subject", "verdict", "required_results")}
            if row
            else {"last_change_before_baseline": sha, "date": when, "subject": subj}
        )
    if trace:
        (args.out_dir / "RED_FILE_TRACE.json").write_text(
            json.dumps(trace, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    verdicts = Counter(r["verdict"] for r in rows)
    summary = {
        "baseline": BASELINE,
        "audited_head": head,
        "first_parent_commits": len(rows),
        "verdicts": dict(sorted(verdicts.items())),
        "non_squash_merges": [r["merge_sha"] for r in rows if r["parents"] > 1],
        "anomalies": [
            {"merge_sha": r["merge_sha"], "pr": r["pr"], "anomalies": r["anomalies"]} for r in rows if r["anomalies"]
        ],
        "not_via_guard_message": [r["merge_sha"] for r in rows if not r["via_guard_message"]],
        "distinct_policy_blobs": len({r["policy_blob"] for r in rows}),
        "required_sets_seen": sorted({tuple(r["required_at_that_time"]) for r in rows}),
        "required_skipped_by_check": dict(Counter(n for r in rows for n in r.get("required_skipped", []))),
        "findings": [
            {
                k: r.get(k)
                for k in (
                    "merge_sha",
                    "pr",
                    "subject",
                    "verdict",
                    "required_not_green",
                    "other_non_green_not_informational",
                )
            }
            for r in rows
            if r["verdict"] not in ("CLEAN", "REQUIRED_SKIPPED")
        ],
        "skipped_non_required_by_check": dict(
            Counter(n for r in rows for n, v in r.get("all_results", {}).items() if v == "SKIPPED").most_common()
        ),
        "informational_non_green_by_check": dict(
            Counter(n for r in rows for n in r.get("informational_non_green", {})).most_common()
        ),
        "policy_changed_by": [r["merge_sha"] for r in rows if r["policy_changed_by_this_merge"]],
        "limits": "rollup holds the latest run per check on the PR head; a re-run hides an earlier red run",
    }
    (args.out_dir / "NO_GATE_BYPASS_AUDIT_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({k: summary[k] for k in ("first_parent_commits", "verdicts", "distinct_policy_blobs")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
