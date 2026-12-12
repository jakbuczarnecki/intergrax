"""``igx_gov publish-run``: delegate one guarded merge to a fresh headless publication session.

For a session that may not merge its own work (C5). Nothing is bypassed: the publication session runs the ordinary
``igx_gov merge`` under the project hooks with its own ``cli_<uuid>`` id, and the guard checks its transcript.
The session runs inside ``scripts/hooks/igx_bounded.py`` and waits up to ``agent_merge.PUBLISH_WAIT_MINUTES`` for
the required checks; when it ends without a merge, the merged state is re-checked before any verdict.
Exit codes are the guard's: 0 merged and confirmed on ``origin/development``, 2 BLOCK_PUBLICATION (an agent fixes
it), 3 the Operator's decision (OPERATOR_MERGE_READY or HUMAN_MERGE_REQUIRED), 125 tool error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import review_record as rr
from scripts.governance.igx_gov.review_run import Claude, bounded_claude, default_claude, main_repo

PUBLISH_LIMIT_S = 1500
TIMEOUT_EXIT = 124  # igx_bounded: the limit ended the process tree

PR_FIELDS = "state,headRefOid,mergeCommit"


def claude_argv(prompt: str, session_uuid: str, command: str, model: str, budget: float) -> list[str]:
    # Project settings stay loaded on purpose: the Bash hook and the deny rules apply to the publication session.
    return [
        "claude",
        "-p",
        prompt,
        "--tools",
        "Bash",
        "--allowedTools",
        f"Bash({command})",
        "--permission-mode",
        "dontAsk",
        "--setting-sources",
        "project",
        "--strict-mcp-config",
        "--model",
        model,
        "--max-budget-usd",
        str(budget),
        "--output-format",
        "json",
        "--session-id",
        session_uuid,
    ]


def guard_output(session: str, command: str, home: Path | None = None) -> str:
    """Tool results of the merge command, read from the transcript (never the model's summary of them)."""
    records, error = am.headless_records(session, home)
    if error:
        raise am.ToolError(error)
    calls: set[str] = set()
    found: list[str] = []
    for rec in records:
        content = (rec.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and (block.get("input") or {}).get("command") == command:
                calls.add(str(block.get("id")))
            if block.get("type") == "tool_result" and str(block.get("tool_use_id")) in calls:
                body = block.get("content")
                parts = (
                    [str(p.get("text") or "") for p in body if isinstance(p, dict)] if isinstance(body, list) else []
                )
                found.append("\n".join(parts) if isinstance(body, list) else str(body or ""))
    return "\n".join(found)


def pr_state(run: rr.EnvRunner, number: int) -> dict:
    return json.loads(rr._call(run, "gh", "pr", "view", str(number), "--json", PR_FIELDS) or "{}")


def integrated(run: rr.EnvRunner, number: int, sha: str) -> str | None:
    """The merge commit of the PR when its head ``sha`` is merged into ``origin/development``."""
    pr = pr_state(run, number)
    oid = str((pr.get("mergeCommit") or {}).get("oid") or "")
    if pr.get("state") != "MERGED" or pr.get("headRefOid") != sha or not oid:
        return None
    rr._call(run, "git", "fetch", "--quiet", "origin", f"+refs/heads/{am.BASE_BRANCH}:{am.BASE_REF}")
    return oid if run(("git", "merge-base", "--is-ancestor", oid, am.BASE_REF))[0] == 0 else None


def publish_run(
    run: rr.EnvRunner,
    number: int,
    sha: str,
    *,
    model: str = "haiku",
    budget: float = 1.0,
    dry_run: bool = False,
    claude: Claude = default_claude,
    output: Callable[[str, str], str] = guard_output,
    cwd: Path = am.REPO,
) -> int:
    try:
        if not am.SHA_RE.match(sha):
            raise rr.Refused("--sha is not a 40-hex SHA")
        pr = pr_state(run, number)
        if not dry_run and (oid := integrated(run, number, sha)):
            print(f"[PUBLISHED] PR {number} is already integrated as {oid}")
            return am.EXIT_OK
        if pr.get("state") != "OPEN" or pr.get("headRefOid") != sha:
            raise rr.Refused(
                f"PR {number} is {pr.get('state')!r} at {str(pr.get('headRefOid'))[:12]}, not open at --sha"
            )
        rr._call(run, "git", "fetch", "--quiet", "origin", f"+refs/heads/{am.BASE_BRANCH}:{am.BASE_REF}")
        if differs := am.self_check(run):
            raise rr.Refused(
                f"merge controls differ from origin/{am.BASE_BRANCH}: {differs[:5]}; "
                f"{am.self_check_advice(run, differs)}"
            )
        session_uuid = str(uuid.uuid4())
        session = f"cli_{session_uuid}"
        command = am.publish_command(number, sha, session, dry_run=dry_run)
        prompt = am.render_publish_prompt(number, sha, session, dry_run=dry_run)
        code, out, err = claude(claude_argv(prompt, session_uuid, command, model, budget), cwd)
        proof = main_repo(run) / ".tmp" / "proof" / "publish" / f"{number}-{sha[:8]}"
        proof.mkdir(parents=True, exist_ok=True)
        (proof / "result.json").write_text(out, encoding="utf-8")
        # The guard may have merged even when the session ended badly, so integration is checked first.
        oid = None if dry_run else integrated(run, number, sha)
        if code == TIMEOUT_EXIT and not oid:
            # Re-checked above: the guard may have merged just before the limit; it did not, so checks are pending.
            raise rr.Refused(
                f"the publication session hit its time limit and PR {number} is not merged; run publish-run again"
            )
        if code != 0 and not oid:
            raise am.ToolError(f"claude exited {code}: {err.strip()[:300]}")
        text = output(session, command)
        print(text.strip()[-4000:])
        if "[STOP_EXECUTION]" in text:
            return am.EXIT_HUMAN
        if oid:
            print(f"[PUBLISHED] PR {number} integrated into {am.BASE_BRANCH} as {oid} by {session}")
            return am.EXIT_OK
        if "[OPERATOR_MERGE_READY]" in text or "[HUMAN_MERGE_REQUIRED]" in text:
            return am.EXIT_HUMAN
        if dry_run and "[DRY-RUN]" in text:
            return am.EXIT_OK
        if "[BLOCKED]" in text or "[BLOCK_PUBLICATION]" in text:
            print(f"[BLOCK_PUBLICATION] PR {number}: fix the [FAIL] lines above, then run publish-run again")
            return am.EXIT_FAIL
        raise am.ToolError(f"no guard verdict and no integration; see {proof / 'result.json'}")
    except rr.Refused as exc:
        print(f"[BLOCK_PUBLICATION] publish-run: {exc}", file=sys.stderr)
        return am.EXIT_FAIL
    except (am.ToolError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] igx_gov publish-run: {exc}", file=sys.stderr)
        return am.EXIT_TOOL


def main(
    argv: list[str] | None = None, *, run: rr.EnvRunner = rr.default_runner, claude: Claude = default_claude
) -> int:
    parser = argparse.ArgumentParser(prog="igx_gov publish-run", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pr", type=int, required=True, help="PR number")
    parser.add_argument("--sha", required=True, help="the PR head SHA to publish (40 hex)")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--max-budget-usd", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true", help="the publication session only checks, merges nothing")
    args = parser.parse_args(argv)
    if claude is default_claude:
        claude = bounded_claude(f"publish-{args.pr}-{args.sha[:8]}", PUBLISH_LIMIT_S)
    return publish_run(
        run, args.pr, args.sha, model=args.model, budget=args.max_budget_usd, dry_run=args.dry_run, claude=claude
    )


if __name__ == "__main__":
    raise SystemExit(main())
