# © Artur Czarnecki. All rights reserved.
"""``igx_gov review-run``: autonomous headless C4 code review of a PR head.

Runs ``claude -p`` (print mode) as a separate process with its own session id, a fixed repository-owned prompt
(``agent_merge.render_review_prompt``), read-only tools (Read, Grep, Glob; ``--restricted``) and the exact candidate
SHA checked out as a detached worktree under ``<repo-parent>/_wt/<repo>/review-<pr>-<sha8>`` (no candidate
``CLAUDE.md`` is loaded there). The reviewer sees ``pr.md`` (the PR description), ``review.diff``, ``files.txt``
and ``tree/``.

An existing verified PASS for the same head SHA is reused (no second review). The claude process runs inside
``scripts/hooks/igx_bounded.py`` (wall-clock limit, end state, no duplicate run of the same PR and sha).

On ``VERDICT: PASS <sha>`` and a transcript that passes ``agent_merge.headless_review_error`` the review is recorded
through ``review_record.record`` with ``Reviewer session: cli_<uuid>``; a FAIL verdict or an invalid transcript
exits 2 and writes nothing. Evidence: ``.tmp/proof/review/<pr>-<sha8>/result.json`` in the main repository.

Honest limit: this is local process control. All sessions share one GitHub token and the transcript is a local
file, so ``cli_<uuid>`` is not identity proof. It is an ordinary C4 code review only: ``cli_`` sessions are
C4 code review only; review-run writes only the PR description ``## Review`` lines and never an IIAC manifest; IIAC/G6
certification is unchanged.
Exit codes: 0 ok, 2 refused or review FAIL, 3 human required (self-check), 125 tool failure.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

from scripts.governance import agent_merge as am
from scripts.governance.igx_gov import review_record as rr

REVIEW_TIMEOUT_S = 1800
BOUNDED = am.REPO / "scripts" / "hooks" / "igx_bounded.py"
Claude = Callable[[Sequence[str], Path], "tuple[int, str, str]"]


def resolve_claude() -> str:
    """Return a directly executable claude path (CreateProcess cannot run npm ``.cmd`` shims)."""
    found = (shutil.which("claude.exe") if os.name == "nt" else None) or shutil.which("claude")
    if found is None:
        raise am.ToolError("claude CLI not found on PATH")
    is_shim = found.lower().endswith((".cmd", ".bat")) or (os.name == "nt" and not Path(found).suffix)
    if not is_shim:
        return found
    exe = Path(found).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    if exe.is_file():
        return str(exe)
    raise am.ToolError(f"claude resolves to a script shim ({found}); native claude.exe not found next to it")


def default_claude(argv: Sequence[str], cwd: Path) -> tuple[int, str, str]:
    done = subprocess.run(  # noqa: S603
        [resolve_claude(), *list(argv)[1:]],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=REVIEW_TIMEOUT_S,
    )
    return done.returncode, done.stdout or "", done.stderr or ""


def bounded_claude(name: str, limit_s: float = REVIEW_TIMEOUT_S) -> Claude:
    """``default_claude`` run inside ``igx_bounded``: a limit, an end state on disk, one live run per ``name``.

    The wrapper logs stdout and stderr together; the claude JSON result is the last line that parses as an object.
    """

    def run_bounded(argv: Sequence[str], cwd: Path) -> tuple[int, str, str]:
        tasks = cwd / ".bounded"
        command = [
            sys.executable, str(BOUNDED), "run", "--name", name, "--limit", str(limit_s), "--dir", str(tasks),
            "--rerun", "--", resolve_claude(), *list(argv)[1:],
        ]  # fmt: skip
        done = subprocess.run(  # noqa: S603
            command, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            timeout=limit_s + 120,
        )  # fmt: skip
        log = tasks / f"{name}.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        lines = [ln for ln in text.splitlines() if ln.strip().startswith("{")]
        return done.returncode, (lines[-1] if lines else text), done.stderr or ""

    return run_bounded


def claude_argv(prompt: str, session_uuid: str, ctx: Path, model: str, budget: float) -> list[str]:
    return [
        "claude",
        "-p",
        prompt,
        "--restricted",
        "--tools",
        ",".join(sorted(am.REVIEW_TOOLS)),
        "--permission-mode",
        "dontAsk",
        "--strict-mcp-config",
        "--model",
        model,
        "--max-budget-usd",
        str(budget),
        "--output-format",
        "json",
        "--session-id",
        session_uuid,
        "--add-dir",
        str(ctx / "tree"),
    ]


def verdict_line(result: str) -> str:
    lines = [ln.strip() for ln in result.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def validate_pr(run: rr.EnvRunner, number: int, sha: str) -> dict:
    """Same PR conditions as ``review_record.record`` (open, base, head)."""
    if not am.SHA_RE.match(sha):
        raise rr.Refused("--sha is not a 40-hex SHA")
    pr = json.loads(rr._call(run, "gh", "pr", "view", str(number), "--json", rr.PR_FIELDS) or "{}")
    branch = str(pr.get("headRefName") or "")
    if pr.get("state") != "OPEN":
        raise rr.Refused(f"PR {number} is {pr.get('state')!r}, not OPEN")
    if pr.get("baseRefName") != am.BASE_BRANCH or not branch or branch in (am.BASE_BRANCH, "main"):
        raise rr.Refused(f"PR {number} must target {am.BASE_BRANCH} from a feature branch")
    if pr.get("headRefOid") != sha:
        raise rr.Refused(f"PR head {str(pr.get('headRefOid'))[:12]} is not the reviewed --sha {sha[:12]}")
    return pr


def reusable_pass(pr: dict, number: int, sha: str) -> str | None:
    """The reviewer session of a PASS already recorded for exactly this head ``sha``, verified; else None."""
    section = am.REVIEW_SECTION_RE.search(str(pr.get("body") or "").replace("\r\n", "\n"))
    review = section.group(1) if section else ""
    lines = am.REVIEW_ANY_RE.findall(review)
    reviews, reviewers = am.REVIEW_RE.findall(review), am.REVIEWER_RE.findall(review)
    if not lines or not am.REVIEW_RE.match(lines[-1]) or not reviews or not reviewers or reviews[-1] != sha:
        return None
    reviewer = reviewers[-1]
    if not am.CLI_SESSION_RE.match(reviewer) or am.headless_review_error(reviewer, number, sha):
        return None
    record, _ = am.load_review_record(number, sha, reviewer)
    return reviewer if record is not None else None


def main_repo(run: rr.EnvRunner) -> Path:
    common = Path(rr._call(run, "git", "rev-parse", "--path-format=absolute", "--git-common-dir").strip())
    return common.parent


def review_run(
    run: rr.EnvRunner,
    number: int,
    sha: str,
    *,
    model: str = "sonnet",
    budget: float = 2.0,
    dry_run: bool = False,
    keep: bool = False,
    claude: Claude = default_claude,
    record: Callable[..., int] = rr.record,
) -> int:
    ctx: Path | None = None
    tree: Path | None = None
    try:
        pr = validate_pr(run, number, sha)
        if reused := reusable_pass(pr, number, sha):
            print(f"[REUSED] PR {number}: verified PASS of {reused} at {sha}; no new review")
            return am.EXIT_OK
        differs = am.self_check(run)
        if differs:
            print(
                f"[FAIL] self-check: working copy differs from origin/{am.BASE_BRANCH}: {differs[:8]}", file=sys.stderr
            )
            print(f"[ADVICE] {am.self_check_advice(run, differs)}", file=sys.stderr)
            return am.EXIT_HUMAN
        rr._call(
            run,
            "git",
            "fetch",
            "--quiet",
            "origin",
            f"+refs/heads/{am.BASE_BRANCH}:{am.BASE_REF}",
            f"refs/pull/{number}/head",
        )
        base = rr._call(run, "git", "merge-base", am.BASE_REF, sha).strip()
        repo = main_repo(run)
        ctx = repo.parent / "_wt" / repo.name / f"review-{number}-{sha[:8]}"
        tree = ctx / "tree"
        if ctx.exists():
            run(("git", "worktree", "remove", "--force", str(tree)))
            shutil.rmtree(ctx, ignore_errors=True)
        ctx.mkdir(parents=True)
        rr._call(run, "git", "worktree", "add", "--detach", str(tree), sha)
        (ctx / "review.diff").write_text(rr._call(run, "git", "diff", base, sha), encoding="utf-8")
        (ctx / "files.txt").write_text(rr._call(run, "git", "diff", "--name-status", base, sha), encoding="utf-8")
        (ctx / "pr.md").write_text(str(pr.get("body") or ""), encoding="utf-8")

        session_uuid = str(uuid.uuid4())
        prompt = am.render_review_prompt(number, sha)
        code, out, err = claude(claude_argv(prompt, session_uuid, ctx, model, budget), ctx)
        proof = repo / ".tmp" / "proof" / "review" / f"{number}-{sha[:8]}"
        proof.mkdir(parents=True, exist_ok=True)
        (proof / "result.json").write_text(out, encoding="utf-8")
        if code != 0:
            try:
                failed = json.loads(out)
            except ValueError:
                failed = None
            result = str(failed.get("result") or "")[:300] if isinstance(failed, dict) else ""
            raise am.ToolError(f"claude exited {code}: {err.strip()[:300]} {result}".rstrip())
        try:
            data = json.loads(out)
        except ValueError as exc:
            raise am.ToolError(f"claude output is not JSON: {exc}") from exc
        if not isinstance(data, dict) or data.get("session_id") != session_uuid or data.get("is_error"):
            raise am.ToolError("claude result has a different session_id or is_error")
        session = f"cli_{session_uuid}"
        problem = am.headless_review_error(session, number, sha)
        if verdict_line(str(data.get("result") or "")) == "VERDICT: FAIL" or problem:
            reason = problem or "reviewer verdict FAIL"
            print(f"[FAIL] review-run: {reason}; findings: {proof / 'result.json'}", file=sys.stderr)
            return am.EXIT_FAIL
        implementers = am.IMPLEMENTER_RE.findall(str(pr.get("body") or "").replace("\r\n", "\n"))
        am.write_review_record(proof.parent, number, sha, session, implementers, proof / "result.json")
        return record(run, number, sha, session, dry_run)
    except rr.Refused as exc:
        print(f"[FAIL] review-run: {exc}", file=sys.stderr)
        return am.EXIT_FAIL
    except (am.ToolError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] igx_gov review-run: {exc}", file=sys.stderr)
        return am.EXIT_TOOL
    finally:
        if tree is not None and ctx is not None and not keep:
            run(("git", "worktree", "remove", "--force", str(tree)))
            shutil.rmtree(ctx, ignore_errors=True)


def main(
    argv: list[str] | None = None, *, run: rr.EnvRunner = rr.default_runner, claude: Claude = default_claude
) -> int:
    parser = argparse.ArgumentParser(prog="igx_gov review-run", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pr", type=int, required=True, help="PR number")
    parser.add_argument("--sha", required=True, help="the reviewed PR head SHA (40 hex)")
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--max-budget-usd", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true", help="review, change nothing on GitHub")
    parser.add_argument("--keep", action="store_true", help="keep the review worktree")
    args = parser.parse_args(argv)
    if claude is default_claude:
        claude = bounded_claude(f"review-{args.pr}-{args.sha[:8]}")
    return review_run(
        run,
        args.pr,
        args.sha,
        model=args.model,
        budget=args.max_budget_usd,
        dry_run=args.dry_run,
        keep=args.keep,
        claude=claude,
    )


if __name__ == "__main__":
    raise SystemExit(main())
