# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""``igx_gov ci-run``: the agent's channel for a heavy test run (R3).

A broad local run stays Operator-only (``IGX_OPERATOR_HEAVY_TESTS``, the pytest admission and the bash guard are
unchanged). An agent that needs a heavy profile asks the existing regression gate workflow for it instead:

- the profile is one of the workflow's ``workflow_dispatch`` profiles that run tests on one head (``HEAVY``);
- the run is bound to an exact 40-hex SHA: ``diagnostics_full`` and ``pt_v03`` (the PT-V03 sets ``harness_01`` and
  ``ebh_5``, each a whole directory; a run with no test or a skipped one fails) check out ``qualification_sha``
  and fail on a mismatch; ``pt_b01`` (``tenant_x``, ``dup_x`` and the R15 ``roadmap_replay_x`` node, ``trace_x``)
  and ``pt_b02`` (``harness_01`` with ``--maxfail=3``) work the same way; ``enterprise`` and ``full`` run on the head
  of ``--ref``, which must be that SHA on the remote;
- every dispatched run is named ``ci <profile> @ <sha>`` (``run-name``), so a run on that SHA is found again: a
  passed or running one is reused, never dispatched twice;
- at most ``MAX_RUNNING`` heavy runs are in progress at once (cost); the workflow's job timeouts bound each run;
- the evidence is the run on that SHA (its conclusion and uploaded artifacts), never a local claim.

The command prints the wait to record (``igx_goal wait <goal> --kind checks --arg ci:<profile>@<sha>``); the goal
engine probes it and re-opens the item when the run ends. Exit 0: dispatched or reused; 2: refused (bad input, SHA
not the remote head, limit, failed run without ``--again``); 1: GitHub did not answer.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from scripts.hooks import igx_reconcile as rc

HEAVY = ("enterprise", "full", "diagnostics_full", "pt_v03", "pt_b01", "pt_b02")
SHA_BOUND = rc.SHA_BOUND_PROFILES
MAX_RUNNING = 2
_SHA = re.compile(r"[0-9a-f]{40}")
_TIMEOUT = 30


def _gh(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(  # noqa: S603
            ["gh", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=_TIMEOUT,  # noqa: S607
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _remote_head(ref: str, cwd: Path) -> str | None:
    try:
        done = subprocess.run(  # noqa: S603
            ["git", "ls-remote", "origin", f"refs/heads/{ref}"],  # noqa: S607
            cwd=cwd, capture_output=True, text=True, check=False, timeout=_TIMEOUT,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.split()[0] if done.returncode == 0 and done.stdout.split() else ""


def _runs(cwd: Path) -> list[dict] | None:
    fields = "databaseId,displayTitle,headSha,headBranch,status,conclusion,url"
    done = _gh(
        ["run", "list", "--workflow", rc.CI_WORKFLOW, "--event", "workflow_dispatch", "--json", fields,
         "--limit", "100"],
        cwd,
    )  # fmt: skip
    try:
        found = json.loads(done.stdout) if done and done.returncode == 0 else None
    except ValueError:
        return None
    return found if isinstance(found, list) else None


def plan(profile: str, sha: str, ref: str, head: str | None, runs: list[dict], again: bool) -> tuple[str, str]:
    """Pure: ``(action, why)`` with action ``dispatch``, ``reuse`` or ``refuse``."""
    if profile not in HEAVY:
        return "refuse", f"profile {profile!r} is not a heavy CI profile ({', '.join(HEAVY)})"
    if not _SHA.fullmatch(sha):
        return "refuse", "--sha must be a full 40-hex commit id"
    if profile in SHA_BOUND and ref != "development":
        return "refuse", f"{profile} runs only from development (the reviewed workflow tests the SHA)"
    if profile not in SHA_BOUND and head != sha:  # the run tests the head of --ref: it must be this SHA
        return "refuse", f"origin/{ref} is at {head or 'nothing'}, not {sha}: push it first, or name its branch"
    ref_id = f"ci:{profile}@{sha}"
    if (run := rc.ci_run_of(ref_id, runs)) is not None:
        state = rc._ci([run])  # noqa: SLF001
        if state == "satisfied":
            return "reuse", f"run {run.get('databaseId')} passed on {sha}: {run.get('url', '')}"
        if state == "live":
            return "reuse", f"run {run.get('databaseId')} is in progress on {sha}: {run.get('url', '')}"
        if not again:
            return "refuse", f"run {run.get('databaseId')} failed on {sha}; fix it, or rerun with --again"
    running = [
        r for r in runs
        if str(r.get("status") or "").lower() != "completed" and str(r.get("displayTitle") or "").startswith("ci ")
    ]  # fmt: skip
    if len(running) >= MAX_RUNNING:
        return "refuse", f"{len(running)} heavy runs in progress (limit {MAX_RUNNING}): wait for one to end"
    return "dispatch", f"{rc.ci_title(profile, sha)} on {ref}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="igx_gov ci-run", description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", required=True, choices=HEAVY)
    parser.add_argument("--sha", required=True, help="exact 40-hex commit to test")
    parser.add_argument("--ref", required=True, help="branch the run starts from (enterprise/full: its remote head)")
    parser.add_argument("--again", action="store_true", help="dispatch again after a failed run on this SHA")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cwd = Path.cwd()
    head = _remote_head(args.ref, cwd) if args.profile not in SHA_BOUND else None
    runs = _runs(cwd)
    if runs is None or (args.profile not in SHA_BOUND and head is None):
        print("ci-run: GitHub did not answer (offline, no gh or no access); nothing dispatched", file=sys.stderr)
        return 1
    action, why = plan(args.profile, args.sha, args.ref, head, runs, args.again)
    wait = f"python -m scripts.hooks.igx_goal wait <goal> --kind checks --arg ci:{args.profile}@{args.sha}"
    if action == "refuse":
        print(f"ci-run: refused: {why}", file=sys.stderr)
        return 2
    if action == "dispatch" and not args.dry_run:
        fields = ["-f", f"profile={args.profile}"]
        if args.profile in SHA_BOUND:
            fields += ["-f", f"qualification_sha={args.sha}"]
        done = _gh(["workflow", "run", rc.CI_WORKFLOW, "--ref", args.ref, *fields], cwd)
        if done is None or done.returncode != 0:
            print(f"ci-run: dispatch failed: {(done.stderr if done else '').strip()}", file=sys.stderr)
            return 1
    print(f"ci-run: {action}{' (dry run)' if args.dry_run else ''}: {why}")
    print(f"record the wait: {wait} --item <id> --session <owner> --epoch <epoch>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
