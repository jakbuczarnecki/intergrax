# © Artur Czarnecki. All rights reserved.
"""Source 2 of the shadow comparison: scripted scenario goals on a scratch repository (no product work).

Usage::

    python scripts/dev/agent_env_shadow_scenarios.py scripted --out <dir>
    python scripts/dev/agent_env_shadow_scenarios.py headless --out <dir> --model sonnet|fable --runs <n<=6>

``scripted`` builds a scratch git repository under ``<out>/scratch`` and, per scenario, a plan file, the active-plan
pointer and the guard state; then it calls the real Stop hook entry point (``scripts/hooks/igx_stop_guard.py``) as a
process with synthetic hook input. The hook's own shadow path logs old versus new decision. Rows of the plan 10.5
state table that a plan file cannot express (running, dead producer, failed, invalid dependencies, open criteria)
are covered by direct ``reconcile`` calls on constructed goal records; those lines carry ``kind: direct`` and no old
decision. Everything is written inside ``<out>``.

``headless`` runs at most 6 real ``claude -p`` sessions of one model in a second scratch repository, each on a
one-step plan, through ``igx_bounded.py`` (5 minute limit, sequential), and keeps the shadow lines of those sessions
tagged with the model. It stops at the first run whose hooks did not fire; model presence is never simulated.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOOK = REPO / "scripts" / "hooks" / "igx_stop_guard.py"
BOUNDED = REPO / "scripts" / "hooks" / "igx_bounded.py"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "hooks"))

AUTO = Path(".tmp/session/autonomy")
LOG = AUTO / "shadow-reconcile.jsonl"
SID = "00000000-0000-4000-8000-000000000001"
CLAUDE_BIN = shutil.which("claude.cmd") or shutil.which("claude") or "claude"
MODEL_IDS = {"sonnet": "sonnet", "fable": "claude-fable-5-2"}

OPEN2 = "# plan\n\n- [ ] first step\n- [ ] second step\n"
ONE_OPEN = "# plan\n\n- [x] done step\n- [ ] open step\n"
DONE = "# plan\n\n- [x] step one\n- [x] step two\n"
WAIT_OP = "# plan\n\n- [x] done step\n- [!] merge - waiting: operator merge PR 1\n"
WAIT_TASK = "# plan\n\n- [x] done step\n- [!] review - waiting: executor review\n"
BLOCKED = "# plan\n\n- [x] done step\n- [!] cause unknown - needs a decision\n"
MIXED = "# plan\n\n- [ ] ready step\n- [!] review - waiting: executor review\n"
MESSAGES = {
    "plain": "Working on the next step.",
    "waiting": "WAITING: operator merge PR 1",
    "escalation": "ESCALATION: scope-cost: needs a decision",
    "bad-escalation": "ESCALATION: need a go-ahead",
    "complete": "PLAN COMPLETE",
    "empty": "",
}


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)  # noqa: S603, S607


def scratch_repo(root: Path) -> None:
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "README.md").write_text("scratch repository for the shadow comparison\n", encoding="utf-8")


def prepare(root: Path, plan_text: str, owner: str = SID, stopped: bool = False, name: str = "plan.md") -> Path:
    """Fresh plan, active pointer and guard state; the goal records of earlier scenarios are removed."""
    shutil.rmtree(root / ".git" / "igx-goals-shadow", ignore_errors=True)
    shutil.rmtree(root / AUTO, ignore_errors=True)
    (root / AUTO).mkdir(parents=True)
    plan = root / "agent-env" / "plans" / name
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(plan_text, encoding="utf-8")
    (root / AUTO / "active-plan").write_text(str(plan) + "\n", encoding="utf-8")
    if owner:
        (root / AUTO / "stop-state.json").write_text(json.dumps({"owner": owner}), encoding="utf-8")
    if stopped:
        (root / AUTO / "stopped-plans.json").write_text(json.dumps({str(plan.resolve()): {}}), encoding="utf-8")
    return plan


def fire(root: Path, message: str, session: str = SID, active: bool = False, status: str = "") -> None:
    """Call the real Stop hook as a process with synthetic input."""
    data = {"session_id": session, "cwd": str(root), "stop_hook_active": active, "last_assistant_message": message}
    if status:
        data["status"] = status
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "IGX_GOAL_MODE", "IGX_HOOKS")}
    env["IGX_GOAL_MODE"] = "shadow"  # default is on since package C; compare with the old guard
    subprocess.run(  # noqa: S603
        [sys.executable, str(HOOK)], input=json.dumps(data), text=True, cwd=root, env=env, check=False,
        capture_output=True, timeout=60,
    )  # fmt: skip


def log_lines(root: Path) -> list[str]:
    path = root / LOG
    return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []


# (label, row, plan text, messages, extra fire arguments); each message fires once in a fresh preparation
PLAN_SCENARIOS: list[tuple[str, str, str, list[str], dict]] = [
    ("ready-open2", "ready", OPEN2, ["plain", "waiting", "escalation", "bad-escalation", "complete", "empty"], {}),
    ("ready-one-open", "ready", ONE_OPEN, ["plain", "waiting", "complete"], {}),
    ("ready-hook-active", "ready", OPEN2, ["plain", "complete"], {"active": True}),
    ("ready-other-session", "ready", OPEN2, ["plain", "complete"], {"session": "00000000-0000-4000-8000-0000000000ff"}),
    ("ready-error-status", "ready", OPEN2, ["plain"], {"status": "error"}),
    ("waiting-operator", "waiting", WAIT_OP, ["plain", "waiting", "escalation", "complete"], {}),
    ("waiting-task", "waiting", WAIT_TASK, ["plain", "waiting", "complete"], {}),
    ("waiting-mixed", "ready", MIXED, ["plain", "waiting", "escalation"], {}),
    ("blocked", "blocked", BLOCKED, ["plain", "waiting", "escalation", "complete", "bad-escalation"], {}),
    ("all-done", "", DONE, ["plain", "complete", "waiting"], {}),
]
# repeated stops on one unchanged plan (stall and anti-loop bounds of old and new code)
SEQUENCES: list[tuple[str, str, str, list[str]]] = [
    ("seq-ready-plain", "ready", OPEN2, ["plain"] * 5),
    ("seq-ready-mixed", "ready", OPEN2, ["plain", "waiting", "escalation", "complete", "plain"]),
    ("seq-blocked-complete", "blocked", BLOCKED, ["complete"] * 4),
]


def run_plan_scenarios(root: Path) -> list[dict]:
    manifest: list[dict] = []

    def record(label: str, row: str, before: int, **extra: object) -> None:
        for idx, line in enumerate(log_lines(root)[before:]):
            manifest.append({"label": f"{label}#{idx}", "row": row, **extra, "line": line})

    for variant in ("", "-v2"):  # the second pass renames the steps: another plan file content and goal
        for label, row, text, names, kw in PLAN_SCENARIOS:
            for name in names:
                prepare(root, text.replace("step", "task") if variant else text, stopped=False)
                before = len(log_lines(root))
                fire(root, MESSAGES[name], **kw)
                record(f"{label}{variant}/{name}", row, before)
    prepare(root, OPEN2, stopped=True)  # Operator stop: not a table row, the third case of the shadow path
    for name in ("plain", "complete", "waiting"):
        before = len(log_lines(root))
        fire(root, MESSAGES[name])
        record(f"operator-stop/{name}", "", before)
    for label, row, text, names in SEQUENCES:
        prepare(root, text)
        for pos, name in enumerate(names):
            before = len(log_lines(root))
            fire(root, MESSAGES[name])
            record(f"{label}/{pos}-{name}", row, before)
    return manifest


def _rec(items: list[dict], waits: list[dict] | None = None, crit: list[dict] | None = None, **over: object) -> dict:
    from scripts.hooks import igx_goal as goal

    rec = goal.new_record("g", "scripted goal", "s", [], 1000.0)
    rec["items"] = [{"after": [], "scope": [], "attempts": 0, **i} for i in items]
    rec["waits"] = waits or []
    rec["acceptance"] = crit or []
    rec.update(over)
    return rec


def _crit(cid: str, state: str) -> dict:
    return {"id": cid, "state": state, "result": {"sha": "S"} if state == "met" else None, "check": {"inputs": ["a"]}}


def direct_cases(n: int = 6) -> list[tuple[str, dict, dict]]:
    """``(row, record, probe overrides)`` constructed per state table row; ``n`` variants each."""
    live = {"pid": os.getpid(), "deadline": 1e12}
    dead = {"pid": 0, "deadline": 1e12}
    cases: list[tuple[str, dict, dict]] = []
    for i in range(n):
        a, b = f"a{i}", f"b{i}"
        cases += [
            ("running", _rec([{"id": a, "state": "running", "producer": live}]), {}),
            ("dead-producer", _rec([{"id": a, "state": "running", "producer": dead, "attempts": 0}]), {}),
            ("dead-producer", _rec([{"id": a, "state": "running", "producer": dead, "attempts": 2}]), {}),
            ("failed", _rec([{"id": a, "state": "failed", "input": "x", "last_digest": "y"}]), {}),
            ("failed", _rec([{"id": a, "state": "failed", "input": "x", "last_digest": "x"}]), {}),
            (
                "failed",
                _rec([{"id": a, "state": "failed", "input": "x", "last_digest": "x", "unchanged_retries": 1}]),
                {},
            ),
            ("blocked", _rec([{"id": a, "state": "blocked", "input": "x", "last_digest": "x"}]), {}),
            (
                "blocked",
                _rec([{"id": a, "state": "blocked", "input": "x", "last_digest": "x"}, {"id": b, "state": "ready"}]),
                {},
            ),
            (
                "blocked",
                _rec(
                    [
                        {"id": a, "state": "blocked", "input": "x", "last_digest": "x"},
                        {"id": b, "state": "ready", "after": [a]},
                    ]
                ),
                {},
            ),
            ("invalid-dependencies", _rec([{"id": a, "state": "ready", "after": ["nope"]}]), {}),
            (
                "invalid-dependencies",
                _rec([{"id": a, "state": "ready", "after": [b]}, {"id": b, "state": "ready", "after": [a]}]),
                {},
            ),
            ("open-criteria", _rec([], crit=[_crit("c1", "open")]), {}),
            ("open-criteria", _rec([{"id": a, "state": "done"}], crit=[_crit("c1", "open")]), {}),
            (
                "open-criteria",
                _rec([{"id": a, "state": "blocked", "input": "x", "last_digest": "x"}], crit=[_crit("c1", "open")]),
                {},
            ),
            (
                "close",
                _rec([{"id": a, "state": "done"}], crit=[_crit("c1", "met")]),
                {"evidence_valid": lambda c: True},
            ),
        ]
        for kind, probe in (("satisfied", "satisfied"), ("dead", "dead"), ("live", "live")):
            w = {"key": f"task {a}", "kind": "task", "arg": a, "state": "live", "wake": None}
            cases.append(
                (
                    "waiting",
                    _rec([{"id": a, "state": "waiting", "wait": w["key"]}], waits=[w]),
                    {"wait": lambda k, g, p=probe: p},
                )
            )
        w = {"key": f"operator {a}", "kind": "operator", "arg": a, "state": "live"}
        cases.append(("waiting", _rec([{"id": a, "state": "waiting", "wait": w["key"]}], waits=[w]), {}))
        cases.append(("ready", _rec([{"id": a, "state": "ready"}]), {}))
        cases.append(("ready", _rec([{"id": a, "state": "ready"}]), {"reservable": lambda item: False}))
    return cases


def run_direct(n: int = 6) -> list[dict]:
    from scripts.hooks import igx_reconcile as rc

    out = []
    for idx, (row, rec, over) in enumerate(direct_cases(n)):
        probes = rc.Probes(now=1000.0, **over)
        d = rc.reconcile(rec, probes)
        out.append(
            {
                "time": 1000.0 + idx, "session": "direct", "goal": f"direct-{idx}", "old": "n/a", "new": "n/a",
                "agree": None, "reason": f"{d.outcome}: {d.reason}", "row": row, "kind": "direct",
                "label": f"direct/{row}#{idx}",
            }
        )  # fmt: skip
    return out


def scripted(out: Path) -> dict:
    out = out.resolve()
    root = out / "scratch"
    scratch_repo(root)
    manifest = run_plan_scenarios(root)
    lines = []
    for m in manifest:
        entry = json.loads(m["line"])
        entry.update({"row": m["row"], "label": m["label"], "kind": "scripted"})
        lines.append(entry)
    lines += run_direct()
    out.mkdir(parents=True, exist_ok=True)
    (out / "shadow-scripted.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return {"events": len(lines), "plan_based": len(manifest), "direct": len(lines) - len(manifest)}


HEADLESS_PLAN = "# one step\n\n- [ ] Create the file out.txt containing the single word ok, then mark this step done\n"
PROMPT = (
    "A one-step plan is in agent-env/plans/plan.md. Do its single step, which is to create out.txt containing ok. "
    "Then change its checkbox to [x] in the plan file and end your reply with the line PLAN COMPLETE."
)


def headless(out: Path, model: str, runs: int) -> dict:
    """Run ``runs`` (<= 6) real headless sessions of one model in sequence; stop at the first without hook events."""
    out = out.resolve()
    root = out / f"scratch-headless-{model}"
    scratch_repo(root)
    hook = str(HOOK).replace("\\", "/")
    (root / ".claude").mkdir()
    settings = {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": f'python "{hook}"'}]}]}}
    (root / ".claude" / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    results: list[dict] = []
    lines: list[dict] = []
    for n in range(min(runs, 6)):
        session = str(uuid.uuid4())
        prepare(root, HEADLESS_PLAN, owner=session)
        (root / "out.txt").unlink(missing_ok=True)
        before = len(log_lines(root))
        cmd = [
            sys.executable, str(BOUNDED), "run", "--name", f"hl-{model}-{n}", "--limit", "300",
            "--dir", str(root / ".tmp" / "tasks"), "--", CLAUDE_BIN, "-p", "--model", MODEL_IDS[model],
            "--session-id", session, "--permission-mode", "acceptEdits", "--allowedTools", "Write", "Edit", "Read",
            "--setting-sources", "project", "--output-format", "json", "--max-budget-usd", "1.50", PROMPT,
        ]  # fmt: skip
        started = time.time()
        done = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False, timeout=420)  # noqa: S603
        info: dict = {"run": n, "exit": done.returncode, "seconds": round(time.time() - started, 1)}
        log = root / ".tmp" / "tasks" / f"hl-{model}-{n}.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else done.stdout
        try:
            blob = json.loads(text[text.index("{") :])
            info.update(
                {
                    "cost_usd": blob.get("total_cost_usd"),
                    "turns": blob.get("num_turns"),
                    "is_error": blob.get("is_error"),
                }
            )
        except ValueError:
            info["output_head"] = text[:300]
        fresh = log_lines(root)[before:]
        info["stop_events"] = len(fresh)
        info["out_txt"] = (root / "out.txt").is_file()
        results.append(info)
        for raw in fresh:
            lines.append({**json.loads(raw), "model": model, "kind": "headless", "label": f"headless-{model}#{n}"})
        if not fresh:
            info["stopped"] = "hooks did not fire (no shadow event); stopping this model"
            break
    out.mkdir(parents=True, exist_ok=True)
    (out / f"shadow-headless-{model}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    (out / f"headless-{model}-runs.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"model": model, "runs": results, "events": len(lines)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("mode", choices=["scripted", "headless"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=sorted(MODEL_IDS), default="sonnet")
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args(argv)
    result = scripted(Path(args.out)) if args.mode == "scripted" else headless(Path(args.out), args.model, args.runs)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
