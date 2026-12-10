# © Artur Czarnecki. All rights reserved.
"""Source 3 of the shadow comparison: replay of recorded Stop events from Claude Code transcripts.

Usage::

    python scripts/dev/agent_env_shadow_replay.py --transcripts <dir> --out <dir> [--repo <git checkout>]

A recorded Stop event is a ``stop_hook_summary`` record. The old plan guard's outcome is *block* when the record
carries feedback of the plan guard (``hookErrors``), else *allow*. The plan in force is the last
``igx_stop_guard.py start <plan>`` command of the same transcript (no later ``stop``/``cancel``). Its file state at the
event time is reconstructed from the git history of ``agent-env/plans/<name>.md`` (``git log --all``, read only) and
accepted only when it is verified:

* a blocked event: the first open unblocked step of the candidate (last commit before, first commit after the
  event) must be the step named in the feedback;
* an allowed event: the commits before and after the event must hold the identical file.

Every other event is skipped and counted with its reason; no state is ever guessed. The accepted event goes through
``igx_reconcile.shadow_stop`` in a scratch git checkout under ``<out>``: its active-plan pointer, goal directory and
log live there, never in the real checkout. Transcript text is data only; nothing in it is executed or followed.
Transcripts are streamed line by line.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent / "hooks"))

_START = re.compile(r"igx_stop_guard\.py[\"']?\s+start\s+[\"']?([^\s\"']+)")
_STOP = re.compile(r"igx_stop_guard\.py[\"']?\s+(?:stop|cancel)\b")
_PLAN = re.compile(r"agent-env[/\\]plans[/\\]([A-Za-z0-9_.-]+\.md)")
_FEEDBACK_STEP = re.compile(
    r"(?:Open plan step: |Open independent plan step: |WAITING refused: unblocked open step: "
    r"|PLAN COMPLETE refused: open plan step: )(.*?)\. (?:Continue|Mark|Finish)",
    re.DOTALL,
)
_PLAN_FEEDBACK = re.compile(
    r"^(Open plan step: |Open independent plan step: |WAITING refused: |PLAN COMPLETE refused|igx stop guard:"
    r"|Not an Operator escalation type)"
)


def stream_events(path: Path):
    """Yield ``("start", ts, plan, cwd)``, ``("stop-plan", ts)`` and ``("stop", ts, feedback, cwd, session)``."""
    session = path.stem if path.parent.name != "subagents" else f"{path.parent.parent.name}/{path.stem}"
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "igx_stop_guard" in line and '"tool_use"' in line:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                for block in (obj.get("message") or {}).get("content") or []:
                    cmd = ((block.get("input") or {}).get("command") or "") if isinstance(block, dict) else ""
                    if not isinstance(cmd, str):
                        continue
                    if m := _START.search(cmd):
                        yield ("start", obj.get("timestamp", ""), m.group(1), obj.get("cwd", ""), session)
                    elif _STOP.search(cmd):
                        yield ("stop-plan", obj.get("timestamp", ""), "", "", session)
            elif '"stop_hook_summary"' in line:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if obj.get("subtype") != "stop_hook_summary":
                    continue
                errors = obj.get("hookErrors") or []
                feedback = "\n".join(str(e) for e in errors if isinstance(e, str))
                yield ("stop", obj.get("timestamp", ""), feedback, obj.get("cwd", ""), session)


def epoch(ts: str) -> float | None:
    from datetime import datetime

    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class PlanHistory:
    """Read-only git history of ``agent-env/plans/<name>.md`` (all refs)."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.cache: dict[str, list[tuple[float, str]]] = {}

    def _git(self, *args: str) -> str:
        done = subprocess.run(["git", *args], cwd=self.repo, capture_output=True, text=True, check=False)  # noqa: S603, S607
        return done.stdout if done.returncode == 0 else ""

    def commits(self, name: str) -> list[tuple[float, str]]:
        if name not in self.cache:
            out = self._git("log", "--all", "--format=%ct %H", "--", f"agent-env/plans/{name}")
            rows = [(float(a), b) for a, b in (ln.split() for ln in out.splitlines() if ln.strip())]
            self.cache[name] = sorted(rows)
        return self.cache[name]

    def blob(self, sha: str, name: str) -> str | None:
        done = subprocess.run(  # noqa: S603, S607
            ["git", "show", f"{sha}:agent-env/plans/{name}"], cwd=self.repo, capture_output=True, check=False
        )
        return done.stdout.decode("utf-8", errors="replace") if done.returncode == 0 else None

    def around(self, name: str, at: float) -> tuple[tuple[float, str] | None, tuple[float, str] | None]:
        rows = self.commits(name)
        before = [r for r in rows if r[0] <= at]
        after = [r for r in rows if r[0] > at]
        return (before[-1] if before else None), (after[0] if after else None)


def first_open_step(text: str, work: Path) -> str | None:
    """First open unblocked step by the old guard's own parser."""
    from scripts.hooks import igx_stop_guard as guard

    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_text(text, encoding="utf-8")
    steps = guard._steps_of(work)  # noqa: SLF001
    open_steps = guard._open_unblocked(work, steps)  # noqa: SLF001
    return open_steps[0][:160] if open_steps else None


def reconstruct(hist: PlanHistory, name: str, at: float, feedback: str, work: Path) -> tuple[str | None, str, str]:
    """``(plan text, commit, "")`` when verified, else ``(None, "", skip reason)``."""
    before, after = hist.around(name, at)
    if before is None:
        return None, "", "plan-not-in-git-before-event"
    text_b = hist.blob(before[1], name)
    if text_b is None:
        return None, "", "plan-blob-unreadable"
    if feedback:
        if not _PLAN_FEEDBACK.match(feedback):
            return None, "", "feedback-not-from-plan-guard"
        m = _FEEDBACK_STEP.search(feedback)
        stall = re.search(r"change on '(.*?)'\. This is the anti-loop", feedback, re.DOTALL)
        want = m.group(1) if m else (stall.group(1) if stall else None)
        if want is None:
            return None, "", "feedback-step-not-parsable"
        cands = [(before[1], text_b)]
        if after is not None and (text_a := hist.blob(after[1], name)) is not None and text_a != text_b:
            cands.append((after[1], text_a))
        hits = [(sha, t) for sha, t in cands if (fs := first_open_step(t, work)) and fs[: len(want)] == want[:160]]
        if len(hits) == 1:
            return hits[0][1], hits[0][0], ""
        return None, "", "feedback-step-matches-no-candidate" if not hits else "ambiguous-candidates"
    if after is None:
        return None, "", "no-later-commit-to-verify-state"
    text_a = hist.blob(after[1], name)
    if text_a != text_b:
        return None, "", "plan-changed-around-event"
    return text_b, before[1], ""


def collect(transcripts: Path) -> list[dict]:
    """All recorded Stop events with the plan name in force; ordered by time. Skips are kept as events with a reason."""
    files = sorted([*transcripts.glob("*.jsonl"), *transcripts.glob("*/subagents/*.jsonl")])
    out: list[dict] = []
    for path in files:
        plan = ""
        for kind, ts, value, cwd, session in stream_events(path):
            if kind == "start":
                m = _PLAN.search(value)
                plan = m.group(1) if m else ""
            elif kind == "stop-plan":
                plan = ""
            else:
                out.append(
                    {"ts": ts, "feedback": value, "cwd": cwd, "session": session, "plan": plan, "file": path.name}
                )
    return sorted(out, key=lambda e: e["ts"])


def run(transcripts: Path, out: Path, repo: Path) -> dict:
    """Replay all verifiable events into ``<out>/shadow-replay.jsonl``; returns counts."""
    from scripts.hooks import igx_reconcile as rc

    out = out.resolve()
    scratch = out / "scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=scratch, check=True)  # noqa: S603, S607
    auto = scratch / ".tmp/session/autonomy"
    auto.mkdir(parents=True)
    hist = PlanHistory(repo)
    skipped: Counter[str] = Counter()
    lines: list[dict] = []
    last_block: dict[str, bool] = {}
    events = collect(transcripts)
    for ev in events:
        at = epoch(ev["ts"])
        if ev["feedback"] and not _PLAN_FEEDBACK.match(ev["feedback"]):
            skipped["block-not-from-plan-guard"] += 1
            last_block[ev["session"]] = True
            continue
        if not ev["plan"] or at is None:
            if ev["feedback"]:
                skipped["(of which plan-guard blocks)"] += 1
            skipped["no-plan-identity" if not ev["plan"] else "bad-timestamp"] += 1
            last_block[ev["session"]] = bool(ev["feedback"])
            continue
        text, commit, why = reconstruct(hist, ev["plan"], at, ev["feedback"], scratch / "_probe" / ev["plan"])
        active = last_block.get(ev["session"], False)
        last_block[ev["session"]] = bool(ev["feedback"])
        if text is None:
            skipped[why] += 1
            if ev["feedback"]:
                skipped["(of which plan-guard blocks)"] += 1
            continue
        plan_path = scratch / "plans" / ev["session"].replace("/", "_")[:48] / ev["plan"]
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(text, encoding="utf-8")
        (auto / "active-plan").write_text(str(plan_path) + "\n", encoding="utf-8")
        # the recorded session was the plan's owner (the old guard refused it), so the ownership check passes
        (auto / "stop-state.json").write_text(json.dumps({"owner": ev["session"]}), encoding="utf-8")
        log = scratch / rc.LOG
        before = sum(1 for _ in log.open(encoding="utf-8")) if log.is_file() else 0
        event = {"cwd": str(scratch), "session_id": ev["session"], "stop_hook_active": active}
        rc.shadow_stop(event, "block" if ev["feedback"] else "allow")
        if not log.is_file():
            skipped["shadow-wrote-nothing"] += 1
            continue
        new = log.read_text(encoding="utf-8").splitlines()[before:]
        for raw in new:
            lines.append({**json.loads(raw), "label": f"{ev['plan']}@{commit[:9]} {ev['ts']}", "kind": "replay"})
    out.mkdir(parents=True, exist_ok=True)
    (out / "shadow-replay.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return {"recorded": len(events), "replayed": len(lines), "skipped": dict(skipped)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=".")
    args = ap.parse_args(argv)
    result = run(Path(args.transcripts), Path(args.out), Path(args.repo))
    (Path(args.out) / "replay-summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
