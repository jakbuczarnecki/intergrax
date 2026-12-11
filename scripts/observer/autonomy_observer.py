"""AUTONOMY OBSERVER - command line and daemon loop.

Usage (from the repository root; see scripts/observer/README.md):

    uv run python -m scripts.observer.autonomy_observer start --exp af-ec-01 \
        --goal arch-freeze --goal enterprise-campaign
    uv run python -m scripts.observer.autonomy_observer status
    uv run python -m scripts.observer.autonomy_observer mark --kind intervention --goal enterprise-campaign --note "..."
    uv run python -m scripts.observer.autonomy_observer report
    uv run python -m scripts.observer.autonomy_observer stop

The observer is a deterministic, LLM-free, read-only process: it never runs a mutating git/gh command and
never writes into Goal Records, hooks, agent configuration or the repository tree.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from scripts.observer import obs_sources as src
from scripts.observer.obs_store import (
    SCHEMA,
    Experiment,
    atomic_write_json,
    default_data_root,
    digest,
    make_event,
    redact,
    single_instance,
    utc_iso,
)

DEFAULT_GOALS = ["arch-freeze", "enterprise-campaign"]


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


def _goals(args: argparse.Namespace) -> list[str]:
    return args.goal or DEFAULT_GOALS


def cmd_init(args: argparse.Namespace, *, mode: str) -> Experiment:
    root = data_root(args)
    name = args.exp or f"{mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    exp = Experiment(root / name)
    if exp.exists():
        raise SystemExit(f"experiment {name} already exists (use 'run --exp {name}' to resume it)")
    exp.root.mkdir(parents=True, exist_ok=False)
    env = Env(args)
    atomic_write_json(
        exp.meta_path,
        {
            "id": name,
            "mode": mode,
            "goals": _goals(args),
            "created": utc_iso(),
            "created_t": time.time(),
            "schema": SCHEMA,
            "goals_dir": str(env.goals_dir),
            "reconcile_logs": [str(p) for p in env.reconcile_paths()],
            "transcript_roots": len(env.tx_roots),
            "repo_prefixes": env.prefixes,
            "github": env.github,
            "since": getattr(args, "since", None) or "",
        },
    )
    return exp


def cmd_start(args: argparse.Namespace) -> int:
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
    return spawn_daemon(exp, args)


def spawn_daemon(exp: Experiment, args: argparse.Namespace) -> int:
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
    for g in _goals(args):
        cmd += ["--goal", g]
    for flag in ("goals_dir", "git_common_dir"):
        if getattr(args, flag, None):
            cmd += [f"--{flag.replace('_', '-')}", str(getattr(args, flag))]
    for p in getattr(args, "projects_dir", None) or []:
        cmd += ["--projects-dir", p]
    for p in getattr(args, "reconcile_log", None) or []:
        cmd += ["--reconcile-log", p]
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
    print(json.dumps({"experiment": exp.root.name, "pid": proc.pid, "dir": str(exp.root)}))
    return 0


def run_loop(exp: Experiment, env: Env, goals: list[str], interval: float, max_ticks: int = 0) -> int:
    with single_instance(exp.lock_path) as ok:
        if not ok:
            print("another observer is running for this experiment", file=sys.stderr)
            return 3
        with contextlib.suppress(OSError):
            exp.stop_path.unlink()
        exp.pid_path.write_text(str(os.getpid()), encoding="utf-8")
        _lower_priority()
        obs = Observer(exp, env, goals)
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
                    data={"pid": os.getpid(), "resumed_tick": obs.tick_no},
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
    goals = args.goal or exp.meta.get("goals") or DEFAULT_GOALS
    return run_loop(exp, Env(args), goals, args.interval, args.max_ticks)


def cmd_stop(args: argparse.Namespace) -> int:
    exp = current_experiment(args)
    exp.stop_path.write_text(utc_iso(), encoding="utf-8")
    pid = exp.pid_path.read_text(encoding="utf-8").strip() if exp.pid_path.is_file() else ""
    deadline = time.time() + args.wait
    while exp.pid_path.exists() and time.time() < deadline:
        time.sleep(0.5)
    if exp.pid_path.exists():
        print(json.dumps({"stopped": False, "pid": pid, "hint": "still running; re-run stop or end the pid"}))
        return 1
    print(json.dumps({"stopped": True, "experiment": exp.root.name, "pid": pid}))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    exp = current_experiment(args)
    st = exp.load_state()
    pid = exp.pid_path.read_text(encoding="utf-8").strip() if exp.pid_path.is_file() else ""
    alive = bool(pid) and src._pid_alive(int(pid))
    last = None
    for line in reversed(
        exp.snapshots_path.read_text(encoding="utf-8").splitlines() if exp.snapshots_path.is_file() else []
    ):
        with contextlib.suppress(ValueError):
            last = json.loads(line)
            break
    print(
        json.dumps(
            {
                "experiment": exp.root.name,
                "mode": exp.meta.get("mode"),
                "pid": pid,
                "running": alive,
                "ticks": st.get("tick"),
                "stats": st.get("stats"),
                "last_snapshot": last,
            },
            indent=1,
        )
    )
    return 0


def cmd_mark(args: argparse.Namespace) -> int:
    """Manual operator mark: interventions the observer cannot detect (UI clicks, phone, verbal)."""
    exp = current_experiment(args)
    ts = time.time()
    if args.at:
        from scripts.observer.obs_store import parse_iso  # noqa: PLC0415

        ts = parse_iso(args.at) or ts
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
        goal=args.goal or "",
        session=args.session or "",
        item=args.item or "",
        pr=args.pr or "",
        reason=args.note or "",
        operator="confirmed",
        phase="" if args.kind == "note" else "intervention",
        confidence="fact",
    )
    exp.append_manual(ev)
    print(json.dumps({"marked": ev["id"], "type": kind, "ts": ev["ts"]}))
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


def cmd_report(args: argparse.Namespace) -> int:
    from scripts.observer import obs_report  # noqa: PLC0415

    exp = current_experiment(args)
    rep = obs_report.build(exp, goals=args.goal or None)
    out_dir = exp.root / "reports"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"report-{stamp}.json").write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    md = obs_report.render_markdown(rep)
    (out_dir / f"report-{stamp}.md").write_text(md, encoding="utf-8")
    (out_dir / "latest.md").write_text(md, encoding="utf-8")
    print(json.dumps(rep, indent=1) if args.json else md)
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
    import hashlib  # noqa: PLC0415

    cmd_report(argparse.Namespace(**{**vars(args), "json": False, "goal": None}))
    exp = current_experiment(args)
    out = (
        Path(args.out)
        if args.out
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
    print(json.dumps({"bundle": str(out), "files": len(manifest)}))
    return 0


# =========================================================================== parser


def build_parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="autonomy_observer", description=__doc__.splitlines()[0])
    sub = top.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, *, sources: bool = False) -> None:
        p.add_argument("--exp", help="experiment name (default: the CURRENT pointer)")
        p.add_argument("--data-dir", help="experiments root (default <main checkout>/.tmp/observer)")
        p.add_argument(
            "--goal", action="append", help="goal id (repeatable; default arch-freeze + enterprise-campaign)"
        )
        if sources:
            p.add_argument("--goals-dir")
            p.add_argument("--git-common-dir")
            p.add_argument("--projects-dir", action="append", help="Claude Code projects root (repeatable)")
            p.add_argument("--repo-prefix", action="append", help="project-dir name prefix (repeatable)")
            p.add_argument("--reconcile-log", action="append")
            p.add_argument("--desktop-profile", action="append")
            p.add_argument("--no-github", action="store_true")
            p.add_argument("--interval", type=float, default=15.0, help="seconds between passes")

    p = sub.add_parser("start", help="create a LIVE experiment with a baseline and start the daemon")
    common(p, sources=True)
    p.add_argument("--foreground", action="store_true")
    p.set_defaults(fn=cmd_start)
    p = sub.add_parser("run", help="run (or resume after a restart) the loop of an existing experiment")
    common(p, sources=True)
    p.add_argument("--max-ticks", type=int, default=0)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("historical", help="one-shot analysis of all existing records (no source is modified)")
    common(p, sources=True)
    p.add_argument("--since", help="ISO time; transcripts older than this are skipped")
    p.set_defaults(fn=cmd_historical)
    p = sub.add_parser("stop")
    common(p)
    p.add_argument("--wait", type=float, default=60.0)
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
