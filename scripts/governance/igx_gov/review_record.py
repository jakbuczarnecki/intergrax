# © Artur Czarnecki. All rights reserved.
"""``igx_gov review-record``: the reviewer's only write (T-IGX-178-A).

Appends ``Review: PASS @ <sha>`` and ``Reviewer session: <id>`` to the ``## Review`` section of the PR's own ticket,
optionally sets ``## Lifecycle state``, commits only that ticket file (parent = the reviewed head, ``Ref:`` trailer)
and fast-forward pushes it to the PR branch. It refuses when:

- ``--session``/``--sha``/``--ticket`` are malformed, or the state is not a post-plan state;
- the PR is neither open nor merged (a merged PR takes ``record_merged``: the same command records the review after
  merge as one commit on ``origin/development`` pushed to a new ``igx/review-*`` branch and opened as a PR, only
  after the landed change is proven identical to the reviewed head), not based on ``development``, its head is not
  ``--sha`` (GitHub and ``origin``), or its body does not carry exactly ``Ref: <ticket>``;
- the merge-control self-check differs from ``origin/development`` (exit 3, as ``igx_gov merge``);
- the reviewer session is any implementer session (current or previous) of the base or head ticket, or of the
  ticket at any commit in ``origin/development..<sha>`` (C4);
- the edit would change anything outside ``## Review`` / ``## Lifecycle state`` or any path but the ticket.

The commit is built with plumbing (``hash-object``, a temporary index, ``write-tree``, ``commit-tree``), so the
working tree is never touched, and pushed without force (a moved branch is rejected by git). The C4 guarantee of
``agent_merge.check_review`` (commits after the reviewed sha touch only Review/Lifecycle) therefore holds for the
result. A ``cli_<uuid>`` session (``review-run``, in-process) must also pass
``agent_merge.headless_review_error``. Honest limit: all sessions share one GitHub token; the session id is
self-asserted and bound by the bash guard to the desktop session record (a process control, not identity proof).
Exit codes: 0 ok, 2 refused, 3 human required (self-check), 125 tool failure.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from scripts.governance import agent_merge as am
from scripts.governance.ticket_approval import POST_PLAN_STATES, all_implementer_sessions

TICKET_RE = re.compile(r"^governance/tickets/T-IGX-[0-9]{3}-[A-Z]\.md$")
STATE_LINE_RE = re.compile(r"^(##\s+Lifecycle state\s*\n+\s*)(\w+)(\s*)$", re.MULTILINE | re.IGNORECASE)
REVIEW_HEAD_RE = re.compile(r"^##\s+Review\s*$", re.MULTILINE)
NEXT_HEAD_RE = re.compile(r"^##\s", re.MULTILINE)
PR_FIELDS = "number,state,headRefOid,headRefName,baseRefName,body,mergeCommit"
SECTIONS = ("Review", "Lifecycle state")

EnvRunner = Callable[..., "tuple[int, str, str]"]


class Refused(RuntimeError):
    """A condition failed; nothing is written."""


def default_runner(cmd: Sequence[str], env: Mapping[str, str] | None = None) -> tuple[int, str, str]:
    done = subprocess.run(  # noqa: S603
        list(cmd),
        cwd=am.REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
        env={**os.environ, **env} if env else None,
    )
    return am.decoded(cmd, done.returncode, done.stdout, done.stderr)


def _call(run: EnvRunner, *cmd: str, env: Mapping[str, str] | None = None) -> str:
    code, out, err = run(cmd, env) if env else run(cmd)
    if code != 0:
        raise am.ToolError(f"{' '.join(cmd[:4])} ... failed ({code}): {err.strip()[:300]}")
    return out


def add_review(text: str, sha: str, session: str, state: str | None, extra: str = "") -> str:
    """Ticket text with the review lines appended to ``## Review`` (created when absent) and the state set."""
    lines = f"Review: PASS @ {sha}\nReviewer session: {session}\n{extra}"
    head = REVIEW_HEAD_RE.search(text)
    if head is None:
        new = text.rstrip("\n") + f"\n\n## Review\n\n{lines}"
    else:
        nxt = NEXT_HEAD_RE.search(text, head.end())
        end = nxt.start() if nxt else len(text)
        body = text[head.end() : end].rstrip("\n")
        tail = text[end:]
        new = text[: head.end()] + body + "\n\n" + lines + ("\n" + tail if tail else "")
    if state is not None:
        new, count = STATE_LINE_RE.subn(lambda m: f"{m.group(1)}{state}{m.group(3)}", new, count=1)
        if count != 1:
            raise Refused("ticket has no '## Lifecycle state' section to set")
    return new


def build_commit(run: EnvRunner, sha: str, ticket: str, text: str, message: str) -> str:
    """Commit object with parent ``sha`` whose tree differs from ``sha`` only in ``ticket`` (working tree untouched)."""
    listed = _call(run, "git", "ls-tree", sha, "--", ticket).split()
    if len(listed) < 4 or listed[1] != "blob":
        raise Refused(f"{ticket} is not a file at {sha[:12]}")
    with tempfile.TemporaryDirectory(prefix="igx-review-record-") as tmp:
        blob_file, index = Path(tmp) / "ticket.md", Path(tmp) / "index"
        blob_file.write_bytes(text.encode("utf-8"))
        blob = _call(run, "git", "hash-object", "-w", "--no-filters", "--", str(blob_file)).strip()
        env = {"GIT_INDEX_FILE": str(index)}
        _call(run, "git", "read-tree", sha, env=env)
        _call(run, "git", "update-index", "--cacheinfo", f"{listed[0]},{blob},{ticket}", env=env)
        tree = _call(run, "git", "write-tree", env=env).strip()
    commit = _call(run, "git", "commit-tree", tree, "-p", sha, "-m", message).strip()
    changed = [p for p in _call(run, "git", "diff", "--name-only", "--no-renames", sha, commit).splitlines() if p]
    if changed != [ticket]:
        raise Refused(f"review commit would change {changed[:5]}, not only {ticket}")
    return commit


def record_merged(
    run: EnvRunner, pr: dict, number: int, ticket: str, sha: str, session: str, state: str | None, dry_run: bool
) -> int:
    """Review of a PR merged before its review: one new commit on origin/development that changes only the ticket
    ``## Review`` section, pushed to a new branch and opened as a PR (never a push to development)."""
    merge_oid = str((pr.get("mergeCommit") or {}).get("oid") or "")
    if not am.SHA_RE.match(merge_oid):
        raise Refused(f"merged PR {number} reports no merge commit")
    refspecs = (f"+refs/heads/{am.BASE_BRANCH}:{am.BASE_REF}", f"refs/pull/{number}/head")
    _call(run, "git", "fetch", "--quiet", "origin", *refspecs)
    if _call(run, "git", "rev-parse", "--verify", f"{sha}^{{commit}}").strip() != sha:
        raise Refused(f"reviewed head {sha[:12]} is not available locally")
    if run(("git", "merge-base", "--is-ancestor", merge_oid, am.BASE_REF))[0] != 0:
        raise Refused(f"merge commit {merge_oid[:12]} is not an ancestor of origin/{am.BASE_BRANCH}")
    if differs := am.self_check(run):
        print(f"[FAIL] self-check: working copy differs from origin/{am.BASE_BRANCH}: {differs[:8]}", file=sys.stderr)
        return am.EXIT_HUMAN
    if error := am.landed_identity_error(run, merge_oid, sha, ticket):
        raise Refused(error)
    tip = _call(run, "git", "rev-parse", "--verify", am.BASE_REF).strip()
    text = _call(run, "git", "show", f"{tip}:{ticket}")
    code, base, _ = run(("git", "show", f"{merge_oid}^1:{ticket}"))
    implementers = (
        all_implementer_sessions(base if code == 0 else "", text)
        | all_implementer_sessions(_call(run, "git", "show", f"{sha}:{ticket}"))
        | am.history_implementers(run, sha, ticket, f"{merge_oid}^1")
    )
    if am.same_session({session}, implementers):
        raise Refused("C4: reviewer session is an implementer session (current or previous) of this ticket")
    new_text = add_review(text, sha, session, state, f"Reviewed PR: #{number} merged as {merge_oid}\n")
    if am.strip_sections(text, SECTIONS) != am.strip_sections(new_text, SECTIONS):
        raise Refused("edit would change the ticket outside ## Review / ## Lifecycle state")
    tid = Path(ticket).stem
    message = (
        f"governance: record independent review PASS for {tid} after merge\n\nReview: PASS @ {sha}\n"
        f"Reviewer session: {session}\nReviewed PR: #{number} merged as {merge_oid}\n\nRef: {ticket}\n"
    )
    commit = build_commit(run, tip, ticket, new_text, message)
    branch = f"igx/review-{tid.lower()}-{sha[:8]}"
    if dry_run:
        print(f"[DRY-RUN] would push {commit} to new branch {branch} and open a PR into {am.BASE_BRANCH}")
        return am.EXIT_OK
    _call(run, "git", "push", "origin", f"{commit}:refs/heads/{branch}")
    title = f"{tid}: record independent review PASS after merge"
    body = f"Records the independent review of PR #{number} (merged as {merge_oid}).\n\nRef: {ticket}"
    url = _call(run, "gh", "pr", "create", "--base", am.BASE_BRANCH, "--head", branch, "--title", title, "--body", body)
    print(f"[OK] review recorded after merge on {branch}: {commit} {url.strip()}")
    return am.EXIT_OK


def record(
    run: EnvRunner,
    number: int,
    ticket: str,
    sha: str,
    session: str,
    state: str | None = None,
    dry_run: bool = False,
) -> int:
    """Record the review. A ``cli_<uuid>`` session (from ``review-run``) must have a valid headless transcript."""
    try:
        if am.CLI_SESSION_RE.match(session):
            if error := am.headless_review_error(session, number, sha, ticket):
                raise Refused(f"headless reviewer session refused: {error}")
        elif not am.SESSION_RE.match(session):
            raise Refused("--session is not a host session id (local_/cloud_/remote_<uuid>)")
        if not am.SHA_RE.match(sha):
            raise Refused("--sha is not a 40-hex SHA")
        if not TICKET_RE.match(ticket):
            raise Refused("--ticket must be governance/tickets/T-IGX-<NNN>-<L>.md (the only path this tool writes)")
        if state is not None and state not in POST_PLAN_STATES:
            raise Refused(f"--state must be one of {sorted(POST_PLAN_STATES)}")
        pr = json.loads(_call(run, "gh", "pr", "view", str(number), "--json", PR_FIELDS) or "{}")
        branch = str(pr.get("headRefName") or "")
        merged = pr.get("state") == "MERGED"
        if pr.get("state") != "OPEN" and not merged:
            raise Refused(f"PR {number} is {pr.get('state')!r}, neither OPEN nor MERGED")
        if pr.get("baseRefName") != am.BASE_BRANCH or not branch or branch in (am.BASE_BRANCH, "main"):
            raise Refused(f"PR {number} must target {am.BASE_BRANCH} from a feature branch")
        if pr.get("headRefOid") != sha:
            raise Refused(f"PR head {str(pr.get('headRefOid'))[:12]} is not the reviewed --sha {sha[:12]}")
        refs = sorted(set(am.REF_RE.findall(str(pr.get("body") or ""))))
        if refs != [ticket]:
            raise Refused(f"PR body must carry exactly 'Ref: {ticket}', found {refs}")
        if merged:
            return record_merged(run, pr, number, ticket, sha, session, state, dry_run)
        _call(
            run,
            "git",
            "fetch",
            "--quiet",
            "origin",
            f"+refs/heads/{am.BASE_BRANCH}:{am.BASE_REF}",
            f"refs/heads/{branch}",
        )
        differs = am.self_check(run)
        if differs:
            print(
                f"[FAIL] self-check: working copy differs from origin/{am.BASE_BRANCH}: {differs[:8]}", file=sys.stderr
            )
            return am.EXIT_HUMAN
        remote = _call(run, "git", "ls-remote", "origin", f"refs/heads/{branch}").split()
        if not remote or remote[0] != sha:
            raise Refused(f"origin/{branch} is {remote[0][:12] if remote else 'missing'}, not --sha")
        text = _call(run, "git", "show", f"{sha}:{ticket}")
        code, base, _ = run(("git", "show", f"{am.BASE_REF}:{ticket}"))
        implementers = all_implementer_sessions(base if code == 0 else "", text) | am.history_implementers(
            run, sha, ticket
        )
        if am.same_session({session}, implementers):
            raise Refused("C4: reviewer session is an implementer session (current or previous) of this ticket")
        new_text = add_review(text, sha, session, state)
        if am.strip_sections(text, SECTIONS) != am.strip_sections(new_text, SECTIONS):
            raise Refused("edit would change the ticket outside ## Review / ## Lifecycle state")
        ticket_id = Path(ticket).stem
        message = (
            f"governance: record review PASS for {ticket_id}\n\nReview: PASS @ {sha}\nReviewer session: {session}\n\n"
            f"Ref: {ticket}\n"
        )
        commit = build_commit(run, sha, ticket, new_text, message)
        if dry_run:
            print(f"[DRY-RUN] would push {commit} to origin/{branch}")
            return am.EXIT_OK
        _call(run, "git", "push", "origin", f"{commit}:refs/heads/{branch}")
    except Refused as exc:
        print(f"[FAIL] review-record: {exc}", file=sys.stderr)
        return am.EXIT_FAIL
    except (am.ToolError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] igx_gov review-record: {exc}", file=sys.stderr)
        return am.EXIT_TOOL
    print(f"[OK] review recorded on {branch}: {commit}")
    return am.EXIT_OK


def main(argv: list[str] | None = None, *, run: EnvRunner = default_runner) -> int:
    parser = argparse.ArgumentParser(prog="igx_gov review-record", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pr", type=int, required=True, help="PR number")
    parser.add_argument("--ticket", required=True, help="governance/tickets/T-IGX-<NNN>-<L>.md (the PR Ref ticket)")
    parser.add_argument("--sha", required=True, help="the reviewed PR head SHA (40 hex)")
    parser.add_argument("--session", required=True, help="host session id of the reviewing session")
    parser.add_argument("--state", help="optional new ## Lifecycle state (post-plan state)")
    parser.add_argument("--dry-run", action="store_true", help="build the commit, push nothing")
    args = parser.parse_args(argv)
    return record(run, args.pr, args.ticket, args.sha, args.session, args.state, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
