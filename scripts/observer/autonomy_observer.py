"""AUTONOMY OBSERVER - command line and daemon loop.

Usage (from the repository root; see scripts/observer/README.md; agents use the igx-observer skill):

    uv run python -m scripts.observer.autonomy_observer start            # every open goal, generated name
    uv run python -m scripts.observer.autonomy_observer start --exp exp-03 --goal <goal-id>
    uv run python -m scripts.observer.autonomy_observer status
    uv run python -m scripts.observer.autonomy_observer mark --kind merge --pr 1600 --goal <goal-id>
    uv run python -m scripts.observer.autonomy_observer report --summary
    uv run python -m scripts.observer.autonomy_observer stop             # + final report and evidence zip
    uv run python -m scripts.observer.autonomy_observer resume
    uv run python -m scripts.observer.autonomy_observer list

The observer is a deterministic, LLM-free, read-only process: it never runs a mutating git/gh command and
never writes into Goal Records, hooks, agent configuration or the repository tree.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from scripts.observer import obs_lifecycle
from scripts.observer import obs_sources as src
from scripts.observer.obs_store import (
    SCHEMA,
    Experiment,
    atomic_write_json,
    default_data_root,
    digest,
    make_event,
    read_json,
    redact,
    single_instance,
    utc_iso,
)

# Goal Record states that end a goal; every other record is a goal the observer can monitor (stopped included).
FINISHED_GOAL_STATES = ("done", "closed", "cancelled", "abandoned")
START_TIMEOUT_S = 30.0
DEFAULT_INTERVAL_S = 15.0


# =========================================================================== environment discovery


def git_common_dir(cwd: Path) -> Path | None:
    for cand in (cwd, *cwd.parents):
        g = cand / ".git"
        if g.is_dir():
            return g
        if g.is_file():
            text = g.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                if line.startswith("gitdir:"):
                    gd = Path(line.split(":", 1)[1].strip())
                    if not gd.is_absolute():
                        gd = (cand / gd).resolve()
                    return gd.parent.parent if gd.parent.name == "worktrees" else gd
    return None


class Env:
    """Paths of every monitored source (all overridable for tests)."""

    def __init__(self, args: argparse.Namespace) -> None:
        cwd = Path.cwd()
        common = Path(args.git_common_dir) if getattr(args, "git_common_dir", None) else git_common_dir(cwd)
        if common is None:
            raise SystemExit("not inside a git repository (pass --git-common-dir)")
        self.common = common
        self.main_root = common.parent
        self.goals_dir = Path(args.goals_dir) if getattr(args, "goals_dir", None) else common / "igx-goals"
        explicit = [Path(p) for p in getattr(args, "reconcile_log", None) or []]
        self.discover_logs = not explicit
        self.reconcile_logs = explicit or [self.main_root / ".tmp" / "session" / "autonomy" / "reconcile.jsonl"]
        if getattr(args, "projects_dir", None):
            self.tx_roots = [Path(p) for p in args.projects_dir]
        else:
            from scripts.governance.token_usage import default_roots  # noqa: PLC0415

            self.tx_roots = [p for _, p in default_roots() if p.is_dir()]
        self.prefixes = getattr(args, "repo_prefix", None) or src.repo_prefixes(self.main_root)
        self.profiles = (
            [Path(p) for p in args.desktop_profile]
            if getattr(args, "desktop_profile", None)
            else src.desktop_profiles()
        )
        self.ledger = common / "igx-worktree-ledger.jsonl"
        self.github = not getattr(args, "no_github", False)

    def reconcile_paths(self) -> list[Path]:
        """Main log plus the logs igx_reconcile writes in each worktree (its session's git root)."""
        logs = list(self.reconcile_logs)
        if not self.discover_logs:
            return logs
        rel = Path(".tmp") / "session" / "autonomy" / "reconcile.jsonl"
        for base in (self.main_root.parent / "_wt" / self.main_root.name, self.main_root / ".claude" / "worktrees"):
            try:
                logs += sorted(d / rel for d in base.iterdir() if (d / rel).is_file())
            except OSError:
                continue
        return logs


def data_root(args: argparse.Namespace) -> Path:
    return Path(args.data_dir) if getattr(args, "data_dir", None) else default_data_root()


def current_experiment(args: argparse.Namespace) -> Experiment:
    root = data_root(args)
    name = getattr(args, "exp", None)
    if not name:
        cur = root / "CURRENT"
        if not cur.is_file():
            raise SystemExit(f"no experiment selected and no {cur}")
        name = cur.read_text(encoding="utf-8").strip()
    exp = Experiment(root / name)
    if not exp.exists():
        raise SystemExit(f"experiment {name} not found under {root}")
    return exp


# =========================================================================== one observation pass


class Observer:
    def __init__(
        self,
        exp: Experiment,
        env: Env,
        goals: list[str],
        *,
        historical: bool = False,
        gh_interval: float = 300.0,
        snapshot_interval: float = 300.0,
    ) -> None:
        self.exp = exp
        self.env = env
        self.goals = goals
        self.historical = historical
        self.gh_interval = gh_interval
        self.snapshot_interval = snapshot_interval
        self.state = exp.load_state()
        self.tick_no = int(self.state.get("tick", 0))
        self._tx_cache: list | None = None
        self._logs: list[Path] | None = None

    def baseline(self) -> None:
        """LIVE baseline: every existing source is state, not history (cursors at the current end)."""
        st = self.state
        st.setdefault("cursors", {})
        for path, key, _parent in src.discover_transcripts(self.env.tx_roots, self.env.prefixes):
            ctx = src.Ctx(self.exp.exp_id, st)
            src.read_new_lines(ctx, path, src.tx_cursor(path), from_end=True)
        ctx = src.Ctx(self.exp.exp_id, st)
        for p in self.env.reconcile_paths():
            src.read_new_lines(ctx, p, f"reconcile:{self._label(p)}", from_end=True)
        src.read_new_lines(ctx, self.env.ledger, "wt-ledger", from_end=True)
        st["baselined"] = time.time()

    def _label(self, p: Path) -> str:
        return "main" if p == self.env.reconcile_logs[0] else f"log-{digest(str(p).lower())[:10]}"

    def _safe(self, ctx: src.Ctx, name: str, fn: Any, *a: Any, **kw: Any) -> Any:
        """One failing source must not lose the events other sources already produced in this pass."""
        try:
            return fn(*a, **kw)
        except Exception as exc:  # noqa: BLE001 - isolate every collector
            ctx.problems.append(f"collector-error:{name}")
            with contextlib.suppress(OSError), (self.exp.root / "observer.log").open("a", encoding="utf-8") as fh:
                fh.write(f"{utc_iso()} {name} error: {type(exc).__name__}: {redact(str(exc), 300)}\n")
            return None

    def tick(self) -> dict:
        t0 = time.perf_counter()
        ctx = src.Ctx(self.exp.exp_id, self.state, historical=self.historical)
        n = self.tick_no
        # 1. goal records (stat-gated) and reservations
        self._safe(ctx, "goals", src.collect_goals, ctx, self.env.goals_dir, self.goals)
        self._safe(ctx, "alloc", src.collect_alloc, ctx, self.env.goals_dir)
        # 2. reconcile logs (main checkout and worktrees; list refreshed every 4th tick)
        if self._logs is None or n % 4 == 0:
            self._logs = self.env.reconcile_paths()
        for p in self._logs:
            self._safe(ctx, "reconcile", src.collect_reconcile, ctx, p, self._label(p), self.goals)
        # 3. desktop registry and live session processes (every 4th / 2nd tick)
        if n % 4 == 0:
            self._safe(ctx, "registry", src.collect_registry, ctx, self.env.profiles)
        procs = None
        if n % 2 == 0 and not self.historical:
            procs = self._safe(ctx, "processes", src.collect_processes, ctx, self.env.profiles)
        # 4. transcripts (file list refreshed every 4th tick; reads are size-gated)
        if self._tx_cache is None or n % 4 == 0:
            self._tx_cache = self._safe(ctx, "discover", src.discover_transcripts, self.env.tx_roots, self.env.prefixes)
        since = self.state.get("since")
        for path, key, parent in self._tx_cache or []:
            if since:
                try:
                    if path.stat().st_mtime < since:
                        continue
                except OSError:
                    continue
            self._safe(ctx, "transcript", src.collect_transcript, ctx, path, key, parent, from_end=False)
        if not self.historical:
            last = float(self.state.get("tick_at") or 0)
            if last and time.time() - last > obs_lifecycle.ACTIVITY_WINDOW_S:  # the machine slept or stalled
                ctx.ev(
                    key=f"observer-gap|{last:.3f}",
                    type="observer-gap",
                    source="observer",
                    ts=time.time(),
                    data={"last_pass": last},
                )
                for lc in (self.state.get("lifecycle") or {}).values():
                    lc["last"] = None
            since = float(self.exp.meta.get("created_t") or 0)
            history = [] if "spawn_items" in ctx.state else self.exp.events()
            self._safe(ctx, "lifecycle", obs_lifecycle.observe, ctx, self._tx_cache or [], since, history)
        # 5. worktree ledger
        self._safe(ctx, "ledger", src.collect_worktree_ledger, ctx, self.env.ledger, from_end=False)
        # 6. GitHub (rate-limited, read-only)
        now = time.time()
        if self.env.github and now - float(self.state.get("gh_at", 0)) >= self.gh_interval:
            prs = self._safe(ctx, "gh", src.gh_pr_list, self.env.main_root, 200 if self.historical else 60)
            self.state["gh_at"] = now
            if prs is None:
                ctx.problems.append("github-unavailable")
            else:
                self._safe(ctx, "github", src.collect_github, ctx, prs)
        written = self.exp.append_events(ctx.events)
        tok = self.exp.append_tokens(ctx.tokens)
        dt = time.perf_counter() - t0
        self.tick_no += 1
        self.state["tick"] = self.tick_no
        stats = self.state.setdefault("stats", {"ticks": 0, "tick_s": 0.0, "bytes": 0, "events": 0, "max_tick_s": 0})
        stats["ticks"] += 1
        stats["tick_s"] = round(stats["tick_s"] + dt, 4)
        stats["max_tick_s"] = round(max(stats["max_tick_s"], dt), 4)
        stats["bytes"] += ctx.bytes_read
        stats["events"] += written
        if procs is not None:
            self.state["live_sessions"] = procs
        self.state["tick_at"] = round(now, 3)
        self.state["last_problems"] = sorted(set(ctx.problems))
        if now - float(self.state.get("snap_at", 0)) >= self.snapshot_interval:
            self.snapshot(ctx.problems)
            self.state["snap_at"] = now
        self.exp.save_state(self.state)
        return {
            "events": written,
            "tokens": tok,
            "bytes": ctx.bytes_read,
            "tick_s": round(dt, 4),
            "problems": sorted(set(ctx.problems)),
        }

    def snapshot(self, problems: list[str]) -> None:
        goals = {}
        for gid, g in (self.state.get("goals") or {}).items():
            snap = g.get("snap") or {}
            items = snap.get("items") or {}
            counts: dict[str, int] = {}
            for it in items.values():
                counts[it["state"]] = counts.get(it["state"], 0) + 1
            crit = snap.get("crit") or {}
            accepted = sum(
                1
                for it in items.values()
                if it["state"] == "done"
                and it["criteria"]
                and all((crit.get(c) or {}).get("state") == "met" for c in it["criteria"])
            )
            waits: dict[str, int] = {}
            for w in (snap.get("waits") or {}).values():
                if w["state"] == "live":
                    waits[w["kind"]] = waits.get(w["kind"], 0) + 1
            goals[gid] = {
                "items": counts,
                "total": len(items),
                "accepted": accepted,
                "criteria_met": sum(1 for c in crit.values() if c["state"] == "met"),
                "criteria": len(crit),
                "live_waits": waits,
                "owner": snap.get("owner"),
                "epoch": snap.get("epoch"),
                "stopped": snap.get("stopped"),
                "status": snap.get("status"),
            }
        res = src.resources(self.env.main_root)
        res["live_claude_sessions"] = self.state.get("live_sessions")
        self.exp.append_snapshot(
            {
                "ts": utc_iso(),
                "t": round(time.time(), 3),
                "exp": self.exp.exp_id,
                "goals": goals,
                "resources": res,
                "observer": {**src.own_overhead(), **(self.state.get("stats") or {})},
                "problems": sorted(set(problems)),
            }
        )


# =========================================================================== commands


def detect_goals(goals_dir: Path, *, include_finished: bool = False) -> list[dict]:
    """Goal Records that are not finished (stopped goals included), read-only with shared-delete opens."""
    found = []
    for path in sorted(goals_dir.glob("*.json")):
        if path.stem == "alloc":
            continue
        rec = read_json(path)
        if not isinstance(rec, dict) or "items" not in rec:
            continue
        status = str(rec.get("status") or "")
        if status in FINISHED_GOAL_STATES and not include_finished:
            continue
        found.append({"goal": path.stem, "status": status, "stopped": bool(rec.get("stopped"))})
    return found


def _goals(args: argparse.Namespace, *, include_finished: bool = False) -> list[str]:
    """Named goals, else the open Goal Records (``include_finished``: every Goal Record, for history)."""
    if args.goal:
        return list(args.goal)
    if getattr(args, "detected_goals", None) is None:
        found = detect_goals(Env(args).goals_dir, include_finished=include_finished)
        args.detected_goals = [g["goal"] for g in found]
    if not args.detected_goals:
        raise SystemExit("no goal found in the Goal Records; name the goals with --goal")
    return list(args.detected_goals)


_SOURCE_FLAGS = ("goals_dir", "git_common_dir", "projects_dir", "repo_prefix", "reconcile_log", "desktop_profile")


def observer_alive(exp_dir: Path, pid: int) -> bool:
    """A live pid that also holds the experiment's OS lock (a reused pid of a stale pid file does not)."""
    if not src._pid_alive(pid):
        return False
    with single_instance(exp_dir / "observer.lock") as free:
        return not free


def running_observers(root: Path) -> list[dict]:
    """Experiments under ``root`` whose daemon process is alive (pid file + live process holding the lock)."""
    out: list[dict] = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        pid_file = d / "observer.pid"
        if not pid_file.is_file():
            continue
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if observer_alive(d, pid):
            out.append({"experiment": d.name, "pid": pid})
    return out


def _refuse_if_running(root: Path, args: argparse.Namespace) -> None:
    live = running_observers(root)
    if live and not getattr(args, "allow_concurrent", False):
        raise SystemExit(
            json.dumps({"error": "an observer is already running", "running": live, "hint": "stop or resume it"})
        )


def cmd_init(args: argparse.Namespace, *, mode: str) -> Experiment:
    root = data_root(args)
    name = args.exp or f"{mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    exp = Experiment(root / name)
    if exp.exists():
        raise SystemExit(f"experiment {name} already exists (use 'resume --exp {name}' to continue it)")
    goals = _goals(args, include_finished=mode == "historical")
    exp.root.mkdir(parents=True, exist_ok=False)
    env = Env(args)
    atomic_write_json(
        exp.meta_path,
        {
            "id": name,
            "mode": mode,
            "goals": goals,
            "created": utc_iso(),
            "created_t": time.time(),
            "schema": SCHEMA,
            "goals_dir": str(env.goals_dir),
            "reconcile_logs": [str(p) for p in env.reconcile_paths()],
            "transcript_roots": len(env.tx_roots),
            "repo_prefixes": env.prefixes,
            "github": env.github,
            "since": getattr(args, "since", None) or "",
            "interval": getattr(args, "interval", None),
            "sources": {f: getattr(args, f, None) for f in (*_SOURCE_FLAGS, "no_github")},
        },
    )
    return exp


def cmd_start(args: argparse.Namespace) -> int:
    root = data_root(args)
    root.mkdir(parents=True, exist_ok=True)
    # held from the running-observer check until the daemon is verified, so two starts cannot both pass it
    with single_instance(root / "start.lock") as ok:
        if not ok and not getattr(args, "allow_concurrent", False):
            raise SystemExit(json.dumps({"error": "another observer start is in progress"}))
        return _start(args, root)


def _start(args: argparse.Namespace, root: Path) -> int:
    _refuse_if_running(root, args)
    if args.interval is None:
        args.interval = DEFAULT_INTERVAL_S
    exp = cmd_init(args, mode="live")
    env = Env(args)
    obs = Observer(exp, env, _goals(args))
    obs.baseline()
    obs.tick()  # baseline pass: goal-baseline events, registry/process/PR state without events
    exp.append_events(
        [
            make_event(
                exp.exp_id,
                key="experiment-start",
                type="experiment-start",
                source="observer",
                ts=time.time(),
                after={"goals": _goals(args)},
                reason="LIVE baseline",
            )
        ]
    )
    (exp.root.parent / "CURRENT").write_text(exp.root.name, encoding="utf-8")
    if args.foreground:
        return run_loop(exp, env, _goals(args), args.interval)
    return spawn_daemon(exp, args, _goals(args))


def _await_daemon(exp: Experiment, timeout: float, proc: subprocess.Popen | None = None) -> int:
    """pid the new daemon wrote to its (fresh) pid file while the spawned process still runs, else 0."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return 0
        with contextlib.suppress(OSError, ValueError):
            pid = int(exp.pid_path.read_text(encoding="utf-8").strip())
            if src._pid_alive(pid):
                return pid
        time.sleep(0.25)
    return 0


def spawn_daemon(exp: Experiment, args: argparse.Namespace, goals: list[str]) -> int:
    if exp.pid_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            old = int(exp.pid_path.read_text(encoding="utf-8").strip())
            if observer_alive(exp.root, old):
                print(json.dumps({"error": "this experiment is already observed", "pid": old}))
                return 1
        with contextlib.suppress(OSError):
            exp.pid_path.unlink()
    cmd = [
        sys.executable,
        "-m",
        "scripts.observer.autonomy_observer",
        "run",
        "--exp",
        exp.root.name,
        "--data-dir",
        str(exp.root.parent),
        "--interval",
        str(args.interval),
    ]
    for g in goals:
        cmd += ["--goal", g]
    for flag in _SOURCE_FLAGS:
        val = getattr(args, flag, None)
        for v in val if isinstance(val, list) else [val] if val else []:
            cmd += [f"--{flag.replace('_', '-')}", str(v)]
    if getattr(args, "no_github", False):
        cmd.append("--no-github")
    log = (exp.root / "observer.log").open("ab")
    kw: dict = {"stdout": log, "stderr": log, "stdin": subprocess.DEVNULL, "cwd": str(Path.cwd())}
    if sys.platform == "win32":
        detached, group, breakaway = 0x00000008, 0x00000200, 0x01000000
        try:
            proc = subprocess.Popen(cmd, creationflags=detached | group | breakaway, **kw)
        except OSError:
            proc = subprocess.Popen(cmd, creationflags=detached | group, **kw)
    else:
        proc = subprocess.Popen(cmd, start_new_session=True, **kw)
    pid = _await_daemon(exp, float(getattr(args, "start_timeout", None) or START_TIMEOUT_S), proc)
    out: dict[str, Any] = {
        "experiment": exp.root.name,
        "verified": bool(pid),
        "pid": pid or proc.pid,
        "goals": goals,
        "interval_s": args.interval,
        "dir": str(exp.root),
    }
    if not pid:
        log = exp.root / "observer.log"
        out["log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-800:] if log.is_file() else ""
    print(json.dumps(out, indent=1))
    return 0 if pid else 1


def cmd_resume(args: argparse.Namespace) -> int:
    """Restart the daemon of an existing LIVE experiment; every file is appended to, nothing is reset."""
    exp = current_experiment(args)
    if exp.meta.get("mode") != "live":
        raise SystemExit(f"experiment {exp.root.name} is {exp.meta.get('mode')}, only LIVE experiments resume")
    with single_instance(exp.root.parent / "start.lock") as ok:
        if not ok and not getattr(args, "allow_concurrent", False):
            raise SystemExit(json.dumps({"error": "another observer start is in progress"}))
        return _resume(exp, args)


def _resume(exp: Experiment, args: argparse.Namespace) -> int:
    _refuse_if_running(exp.root.parent, args)
    saved = exp.meta.get("sources") or {}
    for flag in (*_SOURCE_FLAGS, "no_github"):
        if not getattr(args, flag, None) and saved.get(flag):
            setattr(args, flag, saved[flag])
    if args.interval is None:
        args.interval = float(exp.meta.get("interval") or DEFAULT_INTERVAL_S)
    goals = list(args.goal or exp.meta.get("goals") or [])
    (exp.root.parent / "CURRENT").write_text(exp.root.name, encoding="utf-8")
    return spawn_daemon(exp, args, goals)


def run_loop(exp: Experiment, env: Env, goals: list[str], interval: float, max_ticks: int = 0) -> int:
    with single_instance(exp.lock_path) as ok:
        if not ok:
            print("another observer is running for this experiment", file=sys.stderr)
            return 3
        with contextlib.suppress(OSError):
            exp.stop_path.unlink()
        exp.pid_path.write_text(str(os.getpid()), encoding="utf-8")
        meta = exp.meta
        if meta.pop("stopped_at", None):
            meta.setdefault("resumed_at", []).append(utc_iso())
            atomic_write_json(exp.meta_path, meta)
        _lower_priority()
        obs = Observer(exp, env, goals)
        last_pass = obs.state.get("tick_at")  # of the previous process, read before this one ticks
        for lc in (obs.state.get("lifecycle") or {}).values():
            lc["last"] = None  # a restarted observer states the current phase again: the gap is not counted
        if not obs.state.get("baselined"):
            obs.baseline()
        exp.append_events(
            [
                make_event(
                    exp.exp_id,
                    key=f"observer-start|{os.getpid()}|{time.time_ns()}",
                    type="observer-start",
                    source="observer",
                    ts=time.time(),
                    data={"pid": os.getpid(), "resumed_tick": obs.tick_no, "last_pass": last_pass},
                )
            ]
        )
        stop = {"flag": False}

        def _sig(*_a: object) -> None:
            stop["flag"] = True

        for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
            if s is not None:
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(s, _sig)
        ticks = 0
        try:
            while not stop["flag"] and not exp.stop_path.exists():
                try:
                    obs.tick()
                except Exception as exc:  # noqa: BLE001 - a broken source must never kill the observer
                    with (exp.root / "observer.log").open("a", encoding="utf-8") as fh:
                        fh.write(f"{utc_iso()} tick error: {type(exc).__name__}: {redact(str(exc), 300)}\n")
                ticks += 1
                if max_ticks and ticks >= max_ticks:
                    break
                deadline = time.time() + interval
                while time.time() < deadline and not stop["flag"] and not exp.stop_path.exists():
                    time.sleep(min(1.0, interval))
        finally:
            obs.snapshot([])
            exp.append_events(
                [
                    make_event(
                        exp.exp_id,
                        key=f"observer-stop|{os.getpid()}|{time.time_ns()}",
                        type="observer-stop",
                        source="observer",
                        ts=time.time(),
                        data={"pid": os.getpid(), "ticks": obs.tick_no},
                    )
                ]
            )
            meta = exp.meta
            meta["stopped_at"] = utc_iso()
            atomic_write_json(exp.meta_path, meta)
            with contextlib.suppress(OSError):
                exp.pid_path.unlink()
    return 0


def _lower_priority() -> None:
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415

        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    else:
        with contextlib.suppress(OSError):
            os.nice(10)


def cmd_run(args: argparse.Namespace) -> int:
    exp = current_experiment(args)
    goals = args.goal or exp.meta.get("goals") or _goals(args)
    interval = args.interval if args.interval is not None else float(exp.meta.get("interval") or DEFAULT_INTERVAL_S)
    return run_loop(exp, Env(args), goals, interval, args.max_ticks)


def cmd_stop(args: argparse.Namespace) -> int:
    """Stop the daemon (never a monitored goal), confirm it ended, then write the final report and bundle."""
    exp = current_experiment(args)
    pid, was_running = _pid_state(exp)
    exp.stop_path.write_text(utc_iso(), encoding="utf-8")
    deadline = time.time() + args.wait
    while was_running and exp.pid_path.exists() and time.time() < deadline:
        time.sleep(0.5)
    if _pid_state(exp)[1]:
        print(json.dumps({"stopped": False, "pid": pid, "hint": "still running; re-run stop or end the pid"}))
        return 1
    out: dict[str, Any] = {"stopped": True, "experiment": exp.root.name, "pid": pid, "was_running": was_running}
    if not getattr(args, "no_finalize", False):
        _rep, paths = write_report(exp)
        bundle, files = write_bundle(exp, getattr(args, "out", None))
        out.update({"report": paths["md"], "summary": paths["summary"], "bundle": str(bundle), "bundle_files": files})
    print(json.dumps(out, indent=1))
    return 0


def _next_name(root: Path, previous: str) -> str:
    """``EXP-03`` -> ``EXP-04``; otherwise a numbered successor. Never an existing directory."""
    m = re.fullmatch(r"(.*?)(\d+)", previous)
    stem, width, n = (m.group(1), len(m.group(2)), int(m.group(2))) if m else (f"{previous}-", 1, 1)
    while True:
        n += 1
        name = f"{stem}{n:0{width}d}"
        if not (root / name).exists():
            return name


def cmd_reset(args: argparse.Namespace) -> int:
    """New measurement: end the current experiment (data kept) and start a new one. Goals are never touched."""
    root = data_root(args)
    previous = current_experiment(args)
    name = args.name or _next_name(root, previous.root.name)
    if (root / name).exists():
        raise SystemExit(f"experiment {name} already exists; nothing was stopped")
    others = [o for o in running_observers(root) if o["experiment"] != previous.root.name]
    if others and not args.allow_concurrent:
        raise SystemExit(json.dumps({"error": "another observer is running; nothing was stopped", "running": others}))
    saved = previous.meta.get("sources") or {}
    for flag in (*_SOURCE_FLAGS, "no_github"):
        if not getattr(args, flag, None) and saved.get(flag):
            setattr(args, flag, saved[flag])
    if args.interval is None:
        args.interval = previous.meta.get("interval")
    goals = list(args.goal or previous.meta.get("goals") or [])
    stop_args = argparse.Namespace(**{**vars(args), "exp": previous.root.name, "no_finalize": False, "out": None})
    stopped, started = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stopped):
        code = cmd_stop(stop_args)
    ended = json.loads(stopped.getvalue())
    if code:
        print(json.dumps({"reset": False, "previous": ended}, indent=1))
        return code
    args.exp, args.goal = name, goals or None
    with contextlib.redirect_stdout(started):
        code = cmd_start(args)
    text = started.getvalue().strip()
    out = {"reset": not code, "previous": ended, "new": json.loads(text) if text else {"experiment": name}}
    print(json.dumps(out, indent=1))
    return code


def _last_snapshot(exp: Experiment) -> dict | None:
    lines = exp.snapshots_path.read_text(encoding="utf-8").splitlines() if exp.snapshots_path.is_file() else []
    for line in reversed(lines):
        with contextlib.suppress(ValueError):
            return json.loads(line)
    return None


def _pid_state(exp: Experiment) -> tuple[str, bool]:
    pid = exp.pid_path.read_text(encoding="utf-8").strip() if exp.pid_path.is_file() else ""
    return pid, bool(pid) and pid.isdigit() and observer_alive(exp.root, int(pid))


def _age(t: Any, now: float) -> float | None:
    return round(now - float(t), 1) if t else None


def cmd_status(args: argparse.Namespace) -> int:
    from scripts.observer.obs_store import parse_iso  # noqa: PLC0415

    exp = current_experiment(args)
    st = exp.load_state()
    pid, alive = _pid_state(exp)
    last = _last_snapshot(exp) or {}
    now = time.time()
    meta = exp.meta
    end = now if alive else (parse_iso(meta.get("stopped_at") or "") or now)
    created = float(meta.get("created_t") or now)
    keep = ("items", "total", "status", "stopped")
    snap_goals = last.get("goals") or {}
    goals = {g: {k: v for k, v in snap_goals.get(g, {}).items() if k in keep} for g in meta.get("goals") or []}
    stats = st.get("stats") or {}
    print(
        json.dumps(
            {
                "experiment": exp.root.name,
                "mode": meta.get("mode"),
                "pid": pid,
                "running": alive,
                "created": meta.get("created"),
                "stopped_at": meta.get("stopped_at"),
                "resumed_at": meta.get("resumed_at") or [],
                "duration_s": round(end - created, 1),
                "interval_s": meta.get("interval"),
                "goals": goals,
                "ticks": st.get("tick"),
                "events": stats.get("events"),
                "last_pass_age_s": _age(st.get("tick_at"), now),
                "last_snapshot_age_s": _age(last.get("t"), now),
                "collector_problems": st.get("last_problems") or [],
                "observer": last.get("observer"),
            },
            indent=1,
        )
    )
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    root = data_root(args)
    cur = (root / "CURRENT").read_text(encoding="utf-8").strip() if (root / "CURRENT").is_file() else ""
    rows = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        exp = Experiment(d)
        if not exp.exists():
            continue
        meta = exp.meta
        _pid, alive = _pid_state(exp)
        rows.append(
            {
                "experiment": d.name,
                "current": d.name == cur,
                "mode": meta.get("mode"),
                "running": alive,
                "created": meta.get("created"),
                "stopped_at": meta.get("stopped_at"),
                "goals": meta.get("goals"),
                "events_bytes": exp.events_path.stat().st_size if exp.events_path.is_file() else 0,
            }
        )
    print(json.dumps({"root": str(root), "experiments": rows}, indent=1))
    return 0


def cmd_goals(args: argparse.Namespace) -> int:
    """Goals a start without --goal would monitor (read-only view of the Goal Records)."""
    print(json.dumps({"goals": detect_goals(Env(args).goals_dir)}, indent=1))
    return 0


def cmd_mark(args: argparse.Namespace) -> int:
    """Manual operator mark: interventions the observer cannot detect (UI clicks, phone, verbal)."""
    exp = current_experiment(args)
    ts = time.time()
    if args.at:
        from scripts.observer.obs_store import parse_iso  # noqa: PLC0415

        ts = parse_iso(args.at) or ts
    pr = (args.pr or "").lstrip("#").strip()
    goal = args.goal or ""
    monitored = exp.meta.get("goals") or []
    if not goal and len(monitored) == 1:
        goal = monitored[0]
    kind = {
        "intervention": "operator-intervention",
        "resume": "operator-resume",
        "stop": "operator-stop",
        "answer": "operator-answer",
        "merge": "operator-merge",
        "note": "operator-note",
        "approval": "operator-approval",
    }[args.kind]
    ev = make_event(
        exp.exp_id,
        key=f"manual|{ts}|{args.kind}|{args.note}",
        type=kind,
        source="manual-mark",
        ts=ts,
        goal=goal,
        session=args.session or "",
        item=args.item or "",
        pr=pr,
        reason=args.note or "",
        operator="confirmed",
        phase="" if args.kind == "note" else "intervention",
        confidence="fact",
        data={"distinct": True} if args.distinct else None,
    )
    exp.append_manual(ev)
    from scripts.observer import obs_report  # noqa: PLC0415

    view = obs_report.View(exp)
    seen = next((e for e in view.events if e.get("id") == ev["id"]), ev)
    goals = view.goals_of(seen)
    out: dict[str, Any] = {
        "marked": ev["id"],
        "type": kind,
        "ts": ev["ts"],
        "goals": goals,
        "counted": obs_report.is_intervention(seen) and bool(goals),
    }
    if seen.get("dup_of"):
        out["duplicate_of"] = seen["dup_of"]
    if not goals:
        out["warning"] = "no goal resolved (give --goal, --session or a PR of a goal item); counted in no goal"
    print(json.dumps(out))
    return 0


def cmd_classify(args: argparse.Namespace) -> int:
    """Independent-audit verdict on one event (e.g. an escalation: necessary / unnecessary)."""
    exp = current_experiment(args)
    rec = {
        "kind": "classification",
        "event": args.event,
        "verdict": args.verdict,
        "by": args.by,
        "basis": redact(args.basis or "", 400),
        "ts": utc_iso(),
    }
    exp.append_manual(rec)
    print(json.dumps(rec))
    return 0


def cmd_historical(args: argparse.Namespace) -> int:
    exp = cmd_init(args, mode="historical")
    env = Env(args)
    obs = Observer(exp, env, _goals(args), historical=True)
    if args.since:
        from scripts.observer.obs_store import parse_iso  # noqa: PLC0415

        obs.state["since"] = parse_iso(args.since)
    t0 = time.perf_counter()
    passes = 0
    while True:  # repeat until every source is drained (reads are chunked)
        out = obs.tick()
        passes += 1
        if out["bytes"] == 0 or passes > 500:
            break
    obs.snapshot([])
    obs.exp.save_state(obs.state)
    (exp.root.parent / "CURRENT_HISTORICAL").write_text(exp.root.name, encoding="utf-8")
    print(
        json.dumps(
            {
                "experiment": exp.root.name,
                "passes": passes,
                "seconds": round(time.perf_counter() - t0, 1),
                "stats": obs.state.get("stats"),
            }
        )
    )
    return 0


def write_report(exp: Experiment, goals: list[str] | None = None) -> tuple[dict, dict[str, str]]:
    """Build the report and write JSON, markdown and the compact summary under <exp>/reports/."""
    from scripts.observer import obs_report  # noqa: PLC0415

    rep = obs_report.build(exp, goals=goals or None)
    out_dir = exp.root / "reports"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    paths = {
        "json": out_dir / f"report-{stamp}.json",
        "md": out_dir / f"report-{stamp}.md",
        "summary": out_dir / f"summary-{stamp}.md",
    }
    paths["json"].write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    md = obs_report.render_markdown(rep)
    paths["md"].write_text(md, encoding="utf-8")
    (out_dir / "latest.md").write_text(md, encoding="utf-8")
    summary = obs_report.render_summary(rep, str(paths["md"]))
    paths["summary"].write_text(summary, encoding="utf-8")
    (out_dir / "latest-summary.md").write_text(summary, encoding="utf-8")
    return rep, {k: str(v) for k, v in paths.items()}


def cmd_report(args: argparse.Namespace) -> int:
    exp = current_experiment(args)
    rep, paths = write_report(exp, args.goal)
    if args.json:
        print(json.dumps(rep, indent=1))
    else:
        print(Path(paths["summary" if args.summary else "md"]).read_text(encoding="utf-8"))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from scripts.observer import obs_report  # noqa: PLC0415

    root = data_root(args)
    exps = [Experiment(p) for p in sorted(root.iterdir()) if (p / "experiment.json").is_file()]
    md = obs_report.render_comparison([obs_report.build(e) for e in exps])
    (root / "comparison.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_timeline(args: argparse.Namespace) -> int:
    from scripts.observer import obs_report  # noqa: PLC0415

    exp = current_experiment(args)
    for line in obs_report.timeline(
        exp, goal=args.goal[0] if args.goal else "", types=args.type or None, limit=args.limit
    ):
        print(line)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Evidence bundle for a later audit: the experiment directory, a fresh report and a manifest."""
    exp = current_experiment(args)
    write_report(exp)
    out, files = write_bundle(exp, args.out)
    print(json.dumps({"bundle": str(out), "files": files}))
    return 0


def write_bundle(exp: Experiment, out_path: str | None = None) -> tuple[Path, int]:
    import hashlib  # noqa: PLC0415

    out = (
        Path(out_path)
        if out_path
        else exp.root.parent / f"{exp.root.name}-evidence-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    )
    manifest = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(exp.root.rglob("*")):
            if p.is_file() and p.name not in ("observer.lock",):
                data = p.read_bytes()
                manifest[str(p.relative_to(exp.root))] = hashlib.sha256(data).hexdigest()
                z.writestr(str(p.relative_to(exp.root)), data)
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True))
    return out, len(manifest)


# =========================================================================== parser


def build_parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="autonomy_observer", description=__doc__.splitlines()[0])
    sub = top.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, *, sources: bool = False) -> None:
        p.add_argument("--exp", help="experiment name (default: the CURRENT pointer)")
        p.add_argument("--data-dir", help="experiments root (default <main checkout>/.tmp/observer)")
        p.add_argument("--goal", action="append", help="goal id (repeatable; default: every open Goal Record)")
        if sources:
            p.add_argument("--goals-dir")
            p.add_argument("--git-common-dir")
            p.add_argument("--projects-dir", action="append", help="Claude Code projects root (repeatable)")
            p.add_argument("--repo-prefix", action="append", help="project-dir name prefix (repeatable)")
            p.add_argument("--reconcile-log", action="append")
            p.add_argument("--desktop-profile", action="append")
            p.add_argument("--no-github", action="store_true")
            p.add_argument("--interval", type=float, default=None, help="seconds between passes (default 15)")

    p = sub.add_parser("start", help="create a LIVE experiment with a baseline and start the daemon")
    common(p, sources=True)
    p.add_argument("--foreground", action="store_true")
    p.add_argument("--allow-concurrent", action="store_true", help="start even if another observer runs")
    p.add_argument("--start-timeout", type=float, default=START_TIMEOUT_S)
    p.set_defaults(fn=cmd_start)
    p = sub.add_parser("reset", help="end the current experiment (data kept) and start a new one; goals untouched")
    common(p, sources=True)
    p.add_argument("--name", help="name of the new experiment (default: numbered successor)")
    p.add_argument("--foreground", action="store_true")
    p.add_argument("--allow-concurrent", action="store_true")
    p.add_argument("--start-timeout", type=float, default=START_TIMEOUT_S)
    p.add_argument("--wait", type=float, default=60.0)
    p.set_defaults(fn=cmd_reset)
    p = sub.add_parser("resume", help="restart the daemon of an existing LIVE experiment (data is kept)")
    common(p, sources=True)
    p.add_argument("--allow-concurrent", action="store_true")
    p.add_argument("--start-timeout", type=float, default=START_TIMEOUT_S)
    p.set_defaults(fn=cmd_resume)
    p = sub.add_parser("list", help="experiments, which one is CURRENT and which daemon runs")
    common(p)
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("goals", help="goals a start without --goal would monitor")
    common(p, sources=True)
    p.set_defaults(fn=cmd_goals)
    p = sub.add_parser("run", help="run (or resume after a restart) the loop of an existing experiment")
    common(p, sources=True)
    p.add_argument("--max-ticks", type=int, default=0)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("historical", help="one-shot analysis of all existing records (no source is modified)")
    common(p, sources=True)
    p.add_argument("--since", help="ISO time; transcripts older than this are skipped")
    p.set_defaults(fn=cmd_historical)
    p = sub.add_parser("stop", help="stop the daemon, then write the final report and the evidence bundle")
    common(p)
    p.add_argument("--wait", type=float, default=60.0)
    p.add_argument("--no-finalize", action="store_true", help="only stop; no final report or bundle")
    p.add_argument("--out", help="bundle path (default <data-dir>/<exp>-evidence-<stamp>.zip)")
    p.set_defaults(fn=cmd_stop)
    p = sub.add_parser("status")
    common(p)
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("mark", help="record an operator intervention by hand")
    common(p)
    p.add_argument(
        "--kind", required=True, choices=["intervention", "resume", "stop", "answer", "merge", "approval", "note"]
    )
    p.add_argument("--session")
    p.add_argument("--item")
    p.add_argument("--pr")
    p.add_argument("--at", help="ISO time of the intervention (default now)")
    p.add_argument("--note", default="")
    p.add_argument(
        "--distinct", action="store_true", help="a separate act: never merged with a nearby recorded intervention"
    )
    p.set_defaults(fn=cmd_mark, goal=None)
    p = sub.add_parser("classify", help="record an independent audit verdict for one event id")
    common(p)
    p.add_argument("--event", required=True)
    p.add_argument("--verdict", required=True, choices=["necessary", "unnecessary", "undetermined"])
    p.add_argument("--by", required=True)
    p.add_argument("--basis", default="")
    p.set_defaults(fn=cmd_classify)
    p = sub.add_parser("report")
    common(p)
    p.add_argument("--json", action="store_true")
    p.add_argument("--summary", action="store_true", help="print the compact summary instead of the full report")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("compare", help="comparison report of every experiment")
    common(p)
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("timeline")
    common(p)
    p.add_argument("--type", action="append")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(fn=cmd_timeline)
    p = sub.add_parser("export", help="evidence bundle (zip + sha256 manifest)")
    common(p)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_export)
    return top


def main(argv: list[str] | None = None) -> int:
    with contextlib.suppress(AttributeError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    args = build_parser().parse_args(argv)
    if args.cmd == "mark":
        # --goal for mark is a single goal, not the monitored set
        args.goal = (args.goal or [None])[0] if isinstance(args.goal, list) else args.goal
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
