# © Artur Czarnecki. All rights reserved.
"""``igx_gov review-record``: the reviewer's only write.

Appends ``Review: PASS @ <sha>`` and ``Reviewer session: <id>`` to the ``## Review`` section of the PR description
(created when absent) with ``gh pr edit``. The PR description is the review record; nothing is committed. It refuses
when:

- ``--session``/``--sha`` are malformed;
- the PR is not open, not based on ``development``, or its head is not ``--sha`` (GitHub and ``origin``);
- the merge-control self-check differs from ``origin/development`` (exit 3, as ``igx_gov merge``);
- the PR description has no single ``Implementer session:`` line, or the reviewer session is that implementer (C4).

A ``cli_<uuid>`` session (``review-run``, in-process) must also pass ``agent_merge.headless_review_error``. Honest
limit: all sessions share one GitHub token; the session id is self-asserted and bound by the bash guard to the desktop
session record (a process control, not identity proof). The merge guard re-checks every field at the head SHA.
Exit codes: 0 ok, 2 refused (fix and retry), 3 human required (self-check), 125 tool failure.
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

REVIEW_HEAD_RE = re.compile(r"^##\s+Review\s*$", re.MULTILINE)
NEXT_HEAD_RE = re.compile(r"^##\s", re.MULTILINE)
PR_FIELDS = "number,state,headRefOid,headRefName,baseRefName,body"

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


def add_review(text: str, sha: str, session: str) -> str:
    """PR description with the review lines appended to ``## Review`` (created when absent)."""
    text = text.replace("\r\n", "\n")
    lines = f"Review: PASS @ {sha}\nReviewer session: {session}\n"
    head = REVIEW_HEAD_RE.search(text)
    if head is None:
        return text.rstrip("\n") + f"\n\n## Review\n\n{lines}"
    nxt = NEXT_HEAD_RE.search(text, head.end())
    end = nxt.start() if nxt else len(text)
    body = text[head.end() : end].rstrip("\n")
    tail = text[end:]
    return text[: head.end()] + body + "\n\n" + lines + ("\n" + tail if tail else "")


def record(run: EnvRunner, number: int, sha: str, session: str, dry_run: bool = False) -> int:
    """Record the review. A ``cli_<uuid>`` session (from ``review-run``) must have a valid headless transcript."""
    try:
        if am.CLI_SESSION_RE.match(session):
            if error := am.headless_review_error(session, number, sha):
                raise Refused(f"headless reviewer session refused: {error}")
        elif not am.SESSION_RE.match(session):
            raise Refused("--session is not a host session id (local_/cloud_/remote_<uuid>)")
        if not am.SHA_RE.match(sha):
            raise Refused("--sha is not a 40-hex SHA")
        pr = json.loads(_call(run, "gh", "pr", "view", str(number), "--json", PR_FIELDS) or "{}")
        branch = str(pr.get("headRefName") or "")
        if pr.get("state") != "OPEN":
            raise Refused(f"PR {number} is {pr.get('state')!r}, not OPEN")
        if pr.get("baseRefName") != am.BASE_BRANCH or not branch or branch in (am.BASE_BRANCH, "main"):
            raise Refused(f"PR {number} must target {am.BASE_BRANCH} from a feature branch")
        if pr.get("headRefOid") != sha:
            raise Refused(f"PR head {str(pr.get('headRefOid'))[:12]} is not the reviewed --sha {sha[:12]}")
        _call(run, "git", "fetch", "--quiet", "origin", f"+refs/heads/{am.BASE_BRANCH}:{am.BASE_REF}")
        differs = am.self_check(run)
        if differs:
            print(
                f"[FAIL] self-check: working copy differs from origin/{am.BASE_BRANCH}: {differs[:8]}", file=sys.stderr
            )
            print(f"[ADVICE] {am.self_check_advice(run, differs)}", file=sys.stderr)
            return am.EXIT_HUMAN
        remote = _call(run, "git", "ls-remote", "origin", f"refs/heads/{branch}").split()
        if not remote or remote[0] != sha:
            raise Refused(f"origin/{branch} is {remote[0][:12] if remote else 'missing'}, not --sha")
        body = str(pr.get("body") or "").replace("\r\n", "\n")
        implementers = am.IMPLEMENTER_RE.findall(body)
        if len(implementers) != 1:
            raise Refused("C4: PR description needs exactly one 'Implementer session:' line")
        if am.same_session({session}, set(implementers)):
            raise Refused("C4: reviewer session is the implementer session")
        new_body = add_review(body, sha, session)
        if dry_run:
            print(f"[DRY-RUN] would append 'Review: PASS @ {sha}' to the description of PR {number}")
            return am.EXIT_OK
        with tempfile.TemporaryDirectory(prefix="igx-review-record-") as tmp:
            body_file = Path(tmp) / "body.md"
            body_file.write_text(new_body, encoding="utf-8", newline="\n")
            _call(run, "gh", "pr", "edit", str(number), "--body-file", str(body_file))
    except Refused as exc:
        print(f"[FAIL] review-record: {exc}", file=sys.stderr)
        return am.EXIT_FAIL
    except (am.ToolError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] igx_gov review-record: {exc}", file=sys.stderr)
        return am.EXIT_TOOL
    print(f"[OK] review recorded in the description of PR {number}")
    return am.EXIT_OK


def main(argv: list[str] | None = None, *, run: EnvRunner = default_runner) -> int:
    parser = argparse.ArgumentParser(prog="igx_gov review-record", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pr", type=int, required=True, help="PR number")
    parser.add_argument("--sha", required=True, help="the reviewed PR head SHA (40 hex)")
    parser.add_argument("--session", required=True, help="host session id of the reviewing session")
    parser.add_argument("--dry-run", action="store_true", help="check only, change nothing on GitHub")
    args = parser.parse_args(argv)
    return record(run, args.pr, args.sha, args.session, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
