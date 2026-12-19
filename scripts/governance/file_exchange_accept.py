#!/usr/bin/env python3
"""File Exchange 1.5 acceptance reconciler (read-only; not certification).

Verdicts (exit codes): ACCEPTED 0, OPEN 2, RECOVERY 3, invalid input/contract violation 1.
It never exits 125 and writes nothing: the Coordinator records acceptance in the register row
printed as ACCEPTANCE_RECORD (the SPEC `Acceptance record:` field).

Published facts only: SPEC and REPORT are read with `git show <target>:<path>`, never from the working
tree. P is the REPORT publication commit on the target (first-parent, so a merge commit is P); the candidate
must be an ancestor of P.
CI evidence: the evidence set E is the candidate plus every commit on candidate..P that touches no protected
product path (PS = Product write paths + optional `Verified product paths` field, else + the candidate's own
product diff vs the Product baseline); with PS empty a commit qualifies only if it changes `coordination/` only.
"File Exchange" runs count on P only; every other
required workflow (Regression gate) counts on E. Only `push` runs count (`workflow_dispatch` with
--allow-dispatch; `pull_request` never). Per workflow the latest run is the maximum of
(updatedAt, databaseId); a newer failed run than the latest success contradicts the REPORT (RECOVERY).
Foreign CI-only changes (T-IGX-146-A): if P is outside E only because candidate..P changed CI-defining paths that are
not product paths (PS without the CI-defining set) and not File Exchange trust anchors, P stays acceptable when the
latest push Regression gate run on the gate witnesses W (P plus every commit on candidate..P whose diff to P touches no
protected path, i.e. the same CI and product content as P) is green; W then joins E and the output lists the tolerated
paths and the commits that introduced them (`foreign_ci`). Otherwise the result stays OPEN.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    from scripts.governance import file_exchange_contract as fxc
except ModuleNotFoundError:  # run as a script: scripts/governance is sys.path[0]
    import file_exchange_contract as fxc  # type: ignore[no-redef]

# Exact `name:` values: unit-tests.yml is "Regression gate"; "File Exchange" is the File Exchange workflow.
REQUIRED_WORKFLOWS = ("Regression gate", "File Exchange")
PUBLICATION_WORKFLOW = "File Exchange"
DEFAULT_TARGET = "origin/development"
REGRESSION_WORKFLOW = "Regression gate"
# When a run record carries its workflow file (`workflowPath` or `path`), only this file counts for the workflow name.
WORKFLOW_PATHS = {"Regression gate": ".github/workflows/unit-tests.yml"}
RUN_FIELDS = "databaseId,headSha,status,conclusion,workflowName,event,attempt,updatedAt,url"
FAILED_CONCLUSIONS = frozenset({"failure", "timed_out"})
RERUN_CONCLUSIONS = frozenset({"cancelled", "startup_failure", "skipped", "neutral", "stale"})
EXIT_CODES = {"ACCEPTED": 0, "OPEN": 2, "RECOVERY": 3}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # argparse exits 2, which would collide with OPEN
        raise ValueError(message)


def load_runs(shas: list[str], runs_json: Path | None, repo: Path) -> list[dict[str, Any]]:
    if runs_json is not None:
        data = json.loads(runs_json.read_text(encoding="utf-8"))
    else:
        data = []
        for commit in shas:
            cmd = ["gh", "run", "list", "--commit", commit, "--json", RUN_FIELDS, "--limit", "50"]
            out = subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True, encoding="utf-8").stdout
            part = json.loads(out)
            fxc.require(isinstance(part, list), "Runs JSON must be a list of objects")
            data.extend(part)
    ok = isinstance(data, list) and all(isinstance(r, dict) for r in data)
    fxc.require(ok, "Runs JSON must be a list of objects")
    return data


def _key(run: dict[str, Any]) -> tuple[str, int]:
    stamp = run.get("updatedAt")
    ident = run.get("databaseId")
    return (stamp if isinstance(stamp, str) else "", ident if type(ident) is int else -1)


def _classify(run: dict[str, Any]) -> str:
    conclusion = run.get("conclusion") or ""
    if run.get("status") != "completed":
        return "PENDING"
    if conclusion == "success":
        return "SUCCESS"
    if conclusion in FAILED_CONCLUSIONS:
        return "FAILED"
    if conclusion in RERUN_CONCLUSIONS:
        return "RERUN_REQUIRED"
    return "NOT_SUCCESS"


def _workflow_file_ok(run: dict[str, Any], workflow: str) -> bool:
    expected = WORKFLOW_PATHS.get(workflow)
    for key in ("workflowPath", "path"):
        value = run.get(key)
        if expected is not None and value is not None:
            return isinstance(value, str) and value.split("@", 1)[0] == expected
    return True


def workflow_state(
    runs: list[dict[str, Any]],
    shas: set[str],
    workflow: str,
    allow_dispatch: bool = False,
    equivalent: set[str] | None = None,
) -> dict[str, Any]:
    events = {"push", "workflow_dispatch"} if allow_dispatch else {"push"}
    mine = [
        r
        for r in runs
        if r.get("headSha") in shas
        and r.get("workflowName") == workflow
        and r.get("event") in events
        and _workflow_file_ok(r, workflow)
    ]
    if not mine:
        return {"workflow": workflow, "state": "MISSING"}
    if equivalent is not None:
        latest_by_sha: dict[str, dict[str, Any]] = {}
        for run in mine:
            if run["headSha"] not in latest_by_sha or _key(run) > _key(latest_by_sha[run["headSha"]]):
                latest_by_sha[run["headSha"]] = run
        # Wider evidence counts only when the same-tree set has no runs or all its latest runs are green:
        # a failed, pending or cancelled run there cannot be hidden by a success on a foreign commit.
        if any(_classify(r) != "SUCCESS" for sha, r in latest_by_sha.items() if sha in equivalent):
            mine = [r for r in mine if r["headSha"] in equivalent]
    latest = max(mine, key=_key)
    state = _classify(latest)
    successes = [_key(r) for r in mine if _classify(r) == "SUCCESS"]
    best_success = max(successes) if successes else None
    by_sha: dict[str, dict[str, Any]] = {}
    for run in mine:
        sha = run["headSha"]
        if sha not in by_sha or _key(run) > _key(by_sha[sha]):
            by_sha[sha] = run
    failed = [
        r for r in by_sha.values() if _classify(r) == "FAILED" and (best_success is None or _key(r) > best_success)
    ]
    if failed:
        latest = max(failed, key=_key)
        state = "FAILED"
    return {
        "workflow": workflow,
        "state": state,
        "run": latest.get("databaseId"),
        "sha": latest.get("headSha"),
        "attempt": latest.get("attempt"),
        "status": latest.get("status"),
        "conclusion": latest.get("conclusion") or "",
        "url": latest.get("url"),
    }


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def ci_settled_by(gate: str, workflows: tuple[str, ...]) -> list[str]:
    """Required workflows named by the gate id (the only CI mapping the contract supports)."""
    return [w for w in workflows if _slug(w) in _slug(gate)]


def _path_entries(items: Sequence[str], what: str) -> set[str]:
    out: set[str] = set()
    for raw in items:
        item = raw.strip()
        bad = (
            not item
            or item in {".", "*"}
            or item.startswith("/")
            or re.match(r"^[A-Za-z]:", item) is not None
            or "\\" in item
            or "*" in item
            or "./" in item
            or item.endswith("/.")
            or "//" in item
            or ".." in item.split("/")
        )
        fxc.require(not bad, f"Invalid path entry in {what}: {raw!r}")
        out.add(item)
    return out


CI_DEFINING_PATHS = (
    "tests/",
    ".github/",
    "pyproject.toml",
    "uv.lock",
    "scripts/ci/",
    "scripts/docs/",
    "scripts/gates/",
    "scripts/governance/",
    "scripts/maintenance/",
    "scripts/qualification/",
    "scripts/release/",
)


def _under(name: str, paths: set[str]) -> bool:
    return any(name == p or name.startswith(p if p.endswith("/") else p + "/") for p in paths)


def _covered(name: str, protected: set[str]) -> bool:
    if name.rsplit("/", 1)[-1] == "conftest.py":
        return True
    return _under(name, protected)


def product_paths(repo: Path, spec: str, candidate: str) -> set[str]:
    """Product path set: write paths + `Verified product paths`, else + the candidate's product diff (fail-closed)."""
    write = fxc.field(spec, "Product write paths")
    paths = _path_entries(sorted(fxc.split_fields(write)), "Product write paths")
    verified = re.findall(r"^-[ \t]+Verified product paths:[ \t]*([^\r\n]*)\r?$", spec, re.M)
    fxc.require(len(verified) <= 1, "Expected at most one Verified product paths field")
    if verified:
        value = verified[0].strip()
        fxc.require(bool(value) and value != "NONE", "Verified product paths must list paths")
        return paths | _path_entries(value.split(","), "Verified product paths")
    baseline = fxc.field(spec, "Product baseline").split("/")[0].strip().rstrip(".")
    fxc.require(bool(fxc.SHA.fullmatch(baseline)), "Product baseline commit is not a full SHA")
    fxc.require(
        fxc.git_ok(repo, "cat-file", "-e", f"{baseline}^{{commit}}"), "Product baseline commit is not in this clone"
    )
    diff = fxc.git(repo, "diff", "--name-only", "-z", "--no-renames", baseline, candidate)
    return paths | {name for name in diff.split("\0") if name and not name.startswith("coordination/")}


def protected_paths(repo: Path, spec: str, candidate: str) -> set[str]:
    """Protected product path set PS (fail-closed); empty means the coordination-only rule applies."""
    paths = product_paths(repo, spec, candidate)
    return paths | set(CI_DEFINING_PATHS) if paths else set()


# Gate definition (T-IGX-146-A D-2 plus audit hardening F-1/F-2): every workflow file (a decoy workflow could reuse
# the name "Regression gate") and every gate runner script; a foreign change here voids acceptance.
TRUST_ANCHOR_PREFIXES = (".github/workflows/", "scripts/ci/")


def is_trust_anchor(name: str) -> bool:
    """File Exchange trust anchor: a path component naming file_exchange / file-exchange (checker, reconciler,
    contract and admission modules, their tests and fixtures), any workflow file or any `scripts/ci/` file."""
    if name.lower().startswith(TRUST_ANCHOR_PREFIXES):
        return True
    return any("file_exchange" in part or "file-exchange" in part for part in name.lower().split("/"))


def foreign_ci_only(names: Sequence[str], product: set[str]) -> list[str] | None:
    """CI-defining names when every protected change is CI-only; None when any change must still void."""
    ci = set(CI_DEFINING_PATHS)
    tolerated = []
    for name in names:
        if _under(name, product):
            return None  # (a)/(b): SPEC write paths or Verified/derived product paths
        if _covered(name, ci):
            if is_trust_anchor(name):
                return None  # (c): File Exchange trust anchor
            tolerated.append(name)
    return tolerated


def introducing_commits(repo: Path, candidate: str, publication: str, paths: set[str]) -> list[str]:
    """Non-merge commits on candidate..P that change any of `paths` (per commit, no path list on the command line)."""
    out = []
    for commit in fxc.git(repo, "rev-list", f"{candidate}..{publication}").splitlines():
        names = fxc.git(repo, "diff-tree", "--no-commit-id", "--name-only", "--no-renames", "-r", "-z", commit)
        if paths.intersection(names.split("\0")):
            out.append(commit)
    return out


def _diff_names(repo: Path, old: str, new: str) -> list[str]:
    return [n for n in fxc.git(repo, "diff", "--name-only", "-z", "--no-renames", old, new).split("\0") if n]


def _early(base: dict[str, Any], recovery: set[str], open_: set[str]) -> dict[str, Any]:
    verdict, reasons = ("RECOVERY", recovery) if recovery else ("OPEN", open_)
    return {**base, "verdict": verdict, "reasons": sorted(reasons)}


def reconcile(
    repo: Path,
    report_path: str,
    runs: list[dict[str, Any]] | None,
    target: str,
    workflows: tuple[str, ...],
    runs_loader: Any = None,
    allow_dispatch: bool = False,
) -> dict[str, Any]:
    """Pure read of published repo facts; returns the verdict detail. Raises ValueError on invalid input."""
    rel = Path(report_path)
    rel = rel.resolve().relative_to(repo.resolve()) if rel.is_absolute() else rel
    rel_posix = rel.as_posix()
    fxc.require(
        bool(fxc.REPORT_PATH.fullmatch(rel_posix)) and fxc.artifact_path_valid(rel_posix, repo),
        "Invalid coordination report path",
    )
    spec_path = rel_posix.removesuffix("REPORT.md") + "SPEC.md"
    fxc.require(fxc.git_ok(repo, "rev-parse", "--verify", "-q", f"{target}^{{commit}}"), f"Unknown target ref {target}")
    base: dict[str, Any] = {
        "candidate": None,
        "report_status": None,
        "target": target,
        "on_target": False,
        "ci": [],
        "evidence_commits": [],
        "report_commit": None,
        "post_gates_settled": [],
        "acceptance_record": None,
        "foreign_ci": None,
        "report": rel_posix,
    }
    publication = fxc.git(repo, "log", "-1", "--first-parent", "--format=%H", target, "--", rel_posix)
    if not publication:
        return _early(base, set(), {"REPORT_NOT_PUBLISHED"})
    base["report_commit"] = publication
    base["on_target"] = True

    spec_history = fxc.git(repo, "log", "--format=%H", target, "--", spec_path).splitlines()
    fxc.require(len(spec_history) == 1, "Missing or changed immutable SPEC")
    spec_commit = spec_history[0]
    spec = fxc.git(repo, "show", f"{target}:{spec_path}")
    report = fxc.git(repo, "show", f"{target}:{rel_posix}")
    introduced = fxc.introducing_commit(repo, spec_path, target)
    version = fxc.contract_for(repo, introduced)
    if version == fxc.LEGACY_VERSION:
        fxc.require(
            fxc.template_version(spec) != fxc.CURRENT_VERSION, "SPEC declares contract 1.5 without activation ancestry"
        )
        fxc.require(False, "legacy artifact: acceptance reconcile requires File Exchange 1.5")
    fxc.validate_spec(repo, spec, version)
    data = fxc.validate_report(spec, report, version)
    fxc.require(data is not None, "Missing receipt")
    status = fxc.report_status(report)
    candidate = fxc.sha(data["candidate"])
    base.update(candidate=candidate, report_status=status, acceptance_record=fxc.field(spec, "Acceptance record"))
    spec_gates = fxc.parse_gates(fxc.field(spec, "Mandatory gates"))

    recovery: set[str] = set()
    open_: set[str] = set()
    if status == "FAILED":
        recovery.add("REPORT_FAILED")
    elif status != "COMPLETE":
        open_.add("REPORT_NOT_COMPLETE")

    if not fxc.git_ok(repo, "cat-file", "-e", f"{candidate}^{{commit}}"):
        open_.add("CANDIDATE_NOT_FETCHED")
        return _early(base, recovery, open_)
    if not fxc.git_ok(repo, "merge-base", "--is-ancestor", candidate, publication):
        base["on_target"] = False
        open_.add("CANDIDATE_NOT_ON_TARGET")
        return _early(base, recovery, open_)
    if data["tree"] != fxc.git(repo, "rev-parse", f"{candidate}^{{tree}}"):
        recovery.add("RECEIPT_TREE_MISMATCH")
    if data["spec_commit"] != spec_commit:
        recovery.add("RECEIPT_SPEC_COMMIT_MISMATCH")

    protected = protected_paths(repo, spec, candidate)
    evidence = [candidate]
    equivalent = {candidate}  # same product tree: coordination-only changes since the candidate
    between = fxc.git(repo, "rev-list", "--ancestry-path", f"{candidate}..{publication}").splitlines()
    for commit in sorted(between):
        changed = [
            n for n in fxc.git(repo, "diff", "--name-only", "-z", "--no-renames", candidate, commit).split("\0") if n
        ]
        coordination_only = all(name.startswith("coordination/") for name in changed)
        if coordination_only:
            equivalent.add(commit)
        if coordination_only if not protected else not any(_covered(name, protected) for name in changed):
            evidence.append(commit)
    foreign: dict[str, Any] | None = None
    witnesses: set[str] = set()
    if publication not in evidence and protected:
        tolerated = foreign_ci_only(_diff_names(repo, candidate, publication), product_paths(repo, spec, candidate))
        if tolerated:
            # Gate witnesses: same protected (CI-defining and product) content as P.
            witnesses = {publication}
            for commit in between:
                if not any(_covered(name, protected) for name in _diff_names(repo, commit, publication)):
                    witnesses.add(commit)
            introduced = introducing_commits(repo, candidate, publication, set(tolerated))
            foreign = {
                "paths": sorted(tolerated),
                "commits": introduced,
                "gate_witnesses": sorted(witnesses),
                "gate": None,
            }
    if publication not in evidence and foreign is None:
        open_.add("PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT")

    if runs is None:
        runs = runs_loader(sorted({*evidence, publication, *witnesses}))
    if foreign is not None:
        gate = workflow_state(runs, witnesses, REGRESSION_WORKFLOW, allow_dispatch)
        foreign["gate"] = gate
        if gate["state"] == "SUCCESS":
            evidence.extend(sorted(witnesses - set(evidence)))
        else:
            open_.add(f"FOREIGN_CI_CHANGE_GATE_NOT_GREEN:{REGRESSION_WORKFLOW}")
    base["evidence_commits"] = evidence
    base["foreign_ci"] = foreign
    states = []
    for w in workflows:
        shas = {publication} if w == PUBLICATION_WORKFLOW else set(evidence)
        states.append(workflow_state(runs, shas, w, allow_dispatch, equivalent))
    for st in states:
        name = st["workflow"]
        if st["state"] == "MISSING":
            open_.add(f"CI_MISSING:{name}")
        elif st["state"] == "PENDING":
            open_.add(f"CI_PENDING:{name}")
        elif st["state"] == "NOT_SUCCESS":
            open_.add(f"CI_NOT_SUCCESS:{name}")
        elif st["state"] == "RERUN_REQUIRED":
            open_.add(f"CI_RERUN_REQUIRED:{name}")
        elif st["state"] == "FAILED":
            recovery.add(f"CI_{st['conclusion'].upper()}:{name}")
            if status == "COMPLETE":
                recovery.add("REPORT_COMPLETE_CONTRADICTED_BY_CI")

    success = {st["workflow"] for st in states if st["state"] == "SUCCESS"}
    pending_post = sorted(
        k for k, g in (data.get("gates") or {}).items() if spec_gates.get(k) == "post" and g.get("status") == "PENDING"
    )
    settled, unsettled, ci_waiting = [], [], []
    for gate in pending_post:
        named = ci_settled_by(gate, workflows)
        if not named:
            unsettled.append(gate)
        elif all(w in success for w in named):
            settled.append(gate)
        else:
            ci_waiting.append(gate)
    if unsettled:
        open_.add("POST_GATE_UNSETTLED:" + ",".join(unsettled))
    if ci_waiting:
        open_.add("POST_GATE_PENDING:" + ",".join(ci_waiting))

    if recovery:
        verdict, reasons = "RECOVERY", recovery
    elif open_:
        verdict, reasons = "OPEN", open_
    else:
        verdict, reasons = "ACCEPTED", {"REPORT_COMPLETE", "PRE_GATES_PASS", "CI_SUCCESS", "ON_TARGET"}
        if base["foreign_ci"] is not None:
            reasons.add("FOREIGN_CI_ONLY_TOLERATED")
    return {
        **base,
        "verdict": verdict,
        "reasons": sorted(reasons),
        "ci": states,
        "post_gates_settled": settled if verdict == "ACCEPTED" else [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--require-workflow", action="append", dest="workflows")
    parser.add_argument("--allow-dispatch", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    try:
        args = parser.parse_args(argv)
        repo = args.repo
        runs = load_runs([], args.runs_json, repo) if args.runs_json else None
        result = reconcile(
            repo,
            args.report,
            runs,
            args.target,
            tuple(args.workflows or REQUIRED_WORKFLOWS),
            runs_loader=lambda shas: load_runs(shas, None, repo),
            allow_dispatch=args.allow_dispatch,
        )
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] File Exchange accept: {exc}", file=sys.stderr)
        return 1
    print(f"{result['verdict']}: {','.join(result['reasons'])} candidate={result['candidate']}")
    print(f"ACCEPTANCE_RECORD: {result['acceptance_record']}")
    foreign = result.get("foreign_ci")
    if foreign:
        gate = foreign["gate"] or {}
        print(
            f"FOREIGN_CI_ONLY: commits={','.join(foreign['commits'])} paths={','.join(foreign['paths'])} "
            f"gate={gate.get('state')} run={gate.get('run')} sha={gate.get('sha')}"
        )
    if args.as_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    return EXIT_CODES[result["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
