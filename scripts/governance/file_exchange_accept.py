#!/usr/bin/env python3
"""File Exchange 1.5 acceptance reconciler (read-only; not certification).

Verdicts (exit codes): ACCEPTED 0, OPEN 2, RECOVERY 3, invalid input/contract violation 1.
It never exits 125 and writes nothing: the Coordinator records acceptance in the register row
printed as ACCEPTANCE_RECORD (the SPEC `Acceptance record:` field).

CI evidence rule: only runs whose headSha equals the candidate count. Per required workflow the
latest attempt wins, i.e. the run with the highest databaseId (a rerun succeeding after a failure
settles the workflow; a later failure overrides an earlier success).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.governance import file_exchange_contract as fxc
except ModuleNotFoundError:  # run as a script: scripts/governance is sys.path[0]
    import file_exchange_contract as fxc  # type: ignore[no-redef]

# Exact `name:` values: unit-tests.yml is "Regression gate"; "File Exchange" is the File Exchange workflow.
REQUIRED_WORKFLOWS = ("Regression gate", "File Exchange")
DEFAULT_TARGET = "origin/development"
RUN_FIELDS = "databaseId,headSha,status,conclusion,workflowName,event,url"
FAILED_CONCLUSIONS = frozenset({"failure", "cancelled", "timed_out", "startup_failure"})
EXIT_CODES = {"ACCEPTED": 0, "OPEN": 2, "RECOVERY": 3}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # argparse exits 2, which would collide with OPEN
        raise ValueError(message)


def load_runs(candidate: str, runs_json: Path | None, repo: Path) -> list[dict[str, Any]]:
    if runs_json is not None:
        data = json.loads(runs_json.read_text(encoding="utf-8"))
    else:
        cmd = ["gh", "run", "list", "--commit", candidate, "--json", RUN_FIELDS, "--limit", "50"]
        out = subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True, encoding="utf-8").stdout
        data = json.loads(out)
    ok = isinstance(data, list) and all(isinstance(r, dict) for r in data)
    fxc.require(ok, "Runs JSON must be a list of objects")
    return data


def workflow_state(runs: list[dict[str, Any]], candidate: str, workflow: str) -> dict[str, Any]:
    mine = [r for r in runs if r.get("headSha") == candidate and r.get("workflowName") == workflow]
    if not mine:
        return {"workflow": workflow, "state": "MISSING"}
    latest = max(mine, key=lambda r: r.get("databaseId") if type(r.get("databaseId")) is int else -1)
    status, conclusion = latest.get("status"), latest.get("conclusion") or ""
    if status != "completed":
        state = "PENDING"
    elif conclusion == "success":
        state = "SUCCESS"
    elif conclusion in FAILED_CONCLUSIONS:
        state = "FAILED"
    else:
        state = "NOT_SUCCESS"
    return {
        "workflow": workflow,
        "state": state,
        "run": latest.get("databaseId"),
        "status": status,
        "conclusion": conclusion,
        "url": latest.get("url"),
    }


def reconcile(
    repo: Path,
    report_path: str,
    runs: list[dict[str, Any]] | None,
    target: str,
    workflows: tuple[str, ...],
    runs_loader: Any = None,
) -> dict[str, Any]:
    """Pure read of repo + REPORT/SPEC; returns the verdict detail. Raises ValueError on invalid input."""
    rel = Path(report_path)
    rel = rel.resolve().relative_to(repo.resolve()) if rel.is_absolute() else rel
    rel_posix = rel.as_posix()
    fxc.require(bool(fxc.REPORT_PATH.fullmatch(rel_posix)), "Invalid coordination report path")
    report = (repo / rel_posix).read_text(encoding="utf-8")
    spec = (repo / rel_posix.removesuffix("REPORT.md") / "SPEC.md").read_text(encoding="utf-8")
    fxc.validate_spec(repo, spec, fxc.CURRENT_VERSION)
    data = fxc.validate_report(spec, report, fxc.CURRENT_VERSION)
    fxc.require(data is not None, "Missing receipt")
    status = fxc.report_status(report)
    candidate = fxc.sha(data["candidate"])
    fxc.require(fxc.git_ok(repo, "rev-parse", "--verify", "-q", f"{target}^{{commit}}"), f"Unknown target ref {target}")
    register = fxc.field(spec, "Acceptance record")
    spec_gates = fxc.parse_gates(fxc.field(spec, "Mandatory gates"))

    recovery: set[str] = set()
    open_: set[str] = set()
    if status == "FAILED":
        recovery.add("REPORT_FAILED")
    elif status != "COMPLETE":
        open_.add("REPORT_NOT_COMPLETE")

    on_target = False
    if not fxc.git_ok(repo, "cat-file", "-e", f"{candidate}^{{commit}}"):
        recovery.add("CANDIDATE_UNREACHABLE")
    elif fxc.git_ok(repo, "merge-base", "--is-ancestor", candidate, target):
        on_target = True
    else:
        open_.add("CANDIDATE_NOT_ON_TARGET")

    if runs is None:
        runs = runs_loader(candidate)
    states = [workflow_state(runs, candidate, w) for w in workflows]
    for st in states:
        name = st["workflow"]
        if st["state"] == "MISSING":
            open_.add(f"CI_MISSING:{name}")
        elif st["state"] == "PENDING":
            open_.add(f"CI_PENDING:{name}")
        elif st["state"] == "NOT_SUCCESS":
            open_.add(f"CI_NOT_SUCCESS:{name}")
        elif st["state"] == "FAILED":
            recovery.add(f"CI_{st['conclusion'].upper()}:{name}")
            if status == "COMPLETE":
                recovery.add("REPORT_COMPLETE_CONTRADICTED_BY_CI")

    pending_post = sorted(
        k for k, g in (data.get("gates") or {}).items() if spec_gates.get(k) == "post" and g.get("status") == "PENDING"
    )
    ci_done = all(st["state"] == "SUCCESS" for st in states)
    if pending_post and not ci_done:
        open_.add("POST_GATE_PENDING:" + ",".join(pending_post))

    if recovery:
        verdict, reasons = "RECOVERY", recovery
    elif open_:
        verdict, reasons = "OPEN", open_
    else:
        verdict, reasons = "ACCEPTED", {"REPORT_COMPLETE", "PRE_GATES_PASS", "CI_SUCCESS", "ON_TARGET"}
    return {
        "verdict": verdict,
        "reasons": sorted(reasons),
        "candidate": candidate,
        "report_status": status,
        "target": target,
        "on_target": on_target,
        "ci": states,
        "post_gates_settled": pending_post if verdict == "ACCEPTED" else [],
        "acceptance_record": register,
        "report": rel_posix,
    }


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--require-workflow", action="append", dest="workflows")
    parser.add_argument("--json", action="store_true", dest="as_json")
    try:
        args = parser.parse_args(argv)
        repo = args.repo
        runs = load_runs_for(args) if args.runs_json else None
        result = reconcile(
            repo,
            args.report,
            runs,
            args.target,
            tuple(args.workflows or REQUIRED_WORKFLOWS),
            runs_loader=lambda cand: load_runs(cand, None, repo),
        )
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] File Exchange accept: {exc}", file=sys.stderr)
        return 1
    print(f"{result['verdict']}: {','.join(result['reasons'])} candidate={result['candidate']}")
    print(f"ACCEPTANCE_RECORD: {result['acceptance_record']}")
    if args.as_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    return EXIT_CODES[result["verdict"]]


def load_runs_for(args: argparse.Namespace) -> list[dict[str, Any]]:
    return load_runs("", args.runs_json, args.repo)


if __name__ == "__main__":
    raise SystemExit(main())
