# © Artur Czarnecki. All rights reserved.
"""Durable goal record: lease with fencing, allocation table, test evidence (stdlib only, shadow only).

Records live in ``<git common dir>/igx-goals/<goal-id>.json`` (shadow copies in ``igx-goals-shadow``), the
allocation table in ``alloc.json`` beside them. Every write is a temp file plus ``os.replace`` under one exclusive
lock file. The record GRANTS NOTHING: nothing here returns an allow decision; it is read only to deny (fencing,
Operator stop) and to schedule. Nothing in this module is wired into a hook except ``shell_guard_hook``, which
is active in the default mode ``on`` (``off`` and ``shadow`` disable it).

Verbs implemented: ``open`` (creates the record; also acquire / takeover of the lease), ``item``, ``wait``,
``reserve``, ``release``, ``test-claim``, ``test-record``, ``status``, ``stop``, ``resume``, ``import-plan``,
``export-plan`` and ``criterion add|met|supersede``.

CLI: ``python -m scripts.hooks.igx_goal <verb> <goal> [--session S --epoch N] ...``; exit 0 ok, 2 invalid,
3 stale epoch (stand down), 4 Operator stop, 5 refused (lease alive, lock timeout, conflict).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

LEASE_LIMIT = 600.0
OK, INVALID, STALE, STOPPED, REFUSED = 0, 2, 3, 4, 5
# ``delivered``: the executor handed back ``DONE`` (one that ended without a readable hand-back is requeued);
# the orchestrator still verifies, publishes and accepts it (``item --state done``). Only ``done`` satisfies ``after``.
ITEM_STATES = ("ready", "running", "waiting", "delivered", "done", "failed", "blocked")
WAIT_KINDS = ("task", "pr-merged", "checks", "operator", "item", "resources")
CHECK_KINDS = ("command", "evidence", "operator")
TEST_ENV = ("CI", "PYTHONHASHSEED", "PYTEST_ADDOPTS", "IGX_PROFILE")
_ID = re.compile(r"^[A-Za-z0-9._/-]{1,64}$")
_GOAL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # fullmatch: no separator, colon, leading dot, newline
ALLOC_FILE = "alloc.json"
LOCK_FILE = ".lock"
_INTERNAL = {ALLOC_FILE.casefold(), LOCK_FILE.casefold()}  # files beside the records that a goal id must never name
_DEVICES = {"con", "prn", "aux", "nul", *(f"com{n}" for n in range(1, 10)), *(f"lpt{n}" for n in range(1, 10))}
_EFFECT = re.compile(
    r"\bgit\b(?:\s+-\S+(?:\s+\S+)?)*\s+(?:commit|push)\b|\bgh\s+pr\s+create\b"
    r"|\bigx_gov\b.*\b(?:review|publish|merge)\b|\bigx_bounded\b"
)


class GoalError(Exception):
    code = INVALID


class Stale(GoalError):
    code = STALE


class NotFound(GoalError):
    """The record file is truly absent (an unreadable or corrupt one is a plain ``GoalError``)."""


class Stopped(GoalError):
    code = STOPPED


class Refused(GoalError):
    code = REFUSED


# --- files, lock ----------------------------------------------------------------------------------------------


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


# --- session identity -----------------------------------------------------------------------------------------
# One Claude Code session has two ids: the CLI uuid (hook payload ``session_id``, ``CLAUDE_CODE_SESSION_ID``) and,
# inside the desktop app, the host id ``local_<uuid>`` (``CLAUDE_CODE_HOST_SESSION_ID``, the id the merge guard and the
# rules ask for). A goal opened with one and judged by hooks with the other was never reconciled: every ownership
# test compares through ``same_session``.

_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_HOST = re.compile(r"^local_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_ALIASES: dict[str, frozenset[str]] = {}


def _registry_roots() -> list[Path]:
    """Desktop session registries (``<profile>/desktop/claude-code-sessions``): the profile of ``CLAUDE_CONFIG_DIR``
    (``<profiles>/<name>/code``) and the default profile under ``APPDATA``."""
    roots: list[Path] = []
    conf = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if conf:
        roots.append(Path(conf).parent / "desktop" / "claude-code-sessions")
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        roots.append(Path(appdata) / "Claude" / "claude-code-sessions")
    return [r for r in roots if r.is_dir()]


def _registry_alias(session: str) -> str:
    """The other id of ``session`` from the desktop registry record (``sessionId`` <-> ``cliSessionId``), or ``""``."""
    for root in _registry_roots():
        paths = root.glob(f"*/*/{session}.json") if _HOST.match(session) else root.glob("*/*/local_*.json")
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            host, cli = str(data.get("sessionId") or ""), str(data.get("cliSessionId") or "")
            if host == session and _UUID.match(cli):
                return cli
            if cli == session and _HOST.match(host):
                return host
    return ""


def _contradicted(pair: set[str]) -> bool:
    """The desktop registry maps a member of the env ``pair`` to an id outside it: a child started with the parent's
    environment (its own CLI id next to the parent's host id) is not the session the host id names."""
    for member in pair:
        with contextlib.suppress(OSError):
            if (other := _registry_alias(member)) and other not in pair:
                return True
    return False


def session_aliases(session: str) -> frozenset[str]:
    """Every id of the session ``session`` names: itself, its env pair and its desktop registry counterpart."""
    if not session:
        return frozenset()
    pair = {os.environ.get("CLAUDE_CODE_SESSION_ID", "").strip(), os.environ.get("CLAUDE_CODE_HOST_SESSION_ID", "")}
    pair = {p.strip() for p in pair if p and p.strip()}
    key = f"{session}|{'|'.join(sorted(pair))}"  # the answer depends on the env pair as well
    if key in _ALIASES:
        return _ALIASES[key]
    found = {session}
    if session in pair and not _contradicted(pair):
        found |= pair
    if _UUID.match(session) or _HOST.match(session):
        with contextlib.suppress(OSError):
            if other := _registry_alias(session):
                found.add(other)
    _ALIASES[key] = frozenset(found)
    return _ALIASES[key]


def same_session(a: str, b: str) -> bool:
    return bool(a) and bool(b) and (a == b or b in session_aliases(a) or a in session_aliases(b))


def cli_session(session: str) -> str:
    """The CLI uuid of a session (where its transcripts live), or the id itself."""
    return next((s for s in sorted(session_aliases(session)) if _UUID.match(s)), session)


def mode() -> str:
    """``IGX_GOAL_MODE``: ``off`` and ``shadow`` as named; empty or any other value is the default, ``on``."""
    value = os.environ.get("IGX_GOAL_MODE", "").strip().lower()
    return value if value in ("off", "shadow") else "on"


def common_dir(root: Path) -> Path:
    """Git common dir of a checkout without starting a process."""
    git = root / ".git"
    if git.is_file():
        git = (root / git.read_text(encoding="utf-8").split(":", 1)[1].strip()).resolve()
    common = git / "commondir"
    return (git / common.read_text(encoding="utf-8").strip()).resolve() if common.is_file() else git


def goals_dir(shadow: bool = False, cwd: Path | None = None) -> Path:
    env = os.environ.get("IGX_GOAL_DIR")
    if env:
        return Path(env)
    here = (cwd or Path.cwd()).resolve()
    root = next((p for p in (here, *here.parents) if (p / ".git").exists()), here)
    return common_dir(root) / ("igx-goals-shadow" if shadow else "igx-goals")


def _try_lock(fd: int) -> bool:
    """Non-blocking exclusive OS lock on byte 0 of ``fd``; held per open handle."""
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    with contextlib.suppress(OSError):
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def locked(gdir: Path, timeout: float = 20.0) -> Iterator[None]:
    """Mutual exclusion on an OS-held lock of the persistent ``.lock`` file.

    Every acquisition opens its own handle, so threads of one process exclude each other as well as processes.
    The OS drops the lock when the holder exits or dies: no stale-lock stealing, no create/delete race. The file
    itself is never deleted (deleting it would let two holders lock two different inodes).
    """
    gdir.mkdir(parents=True, exist_ok=True)
    fd = os.open(gdir / LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        end = time.monotonic() + timeout
        while not _try_lock(fd):
            if time.monotonic() > end:
                raise Refused("lock timeout")
            time.sleep(0.003)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.005)


def _read_json(path: Path) -> object:
    for attempt in range(40):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.005)
    return None


def goal_path(gdir: Path, goal: str) -> Path:
    """Record path of a goal id; the id is checked BEFORE any path is built and the result must stay in ``gdir``."""
    if (
        not isinstance(goal, str)
        or not _GOAL_ID.fullmatch(goal)
        or set(goal) == {"."}
        or f"{goal}.json".casefold() in _INTERNAL
        or goal.split(".")[0].casefold() in _DEVICES
    ):
        raise GoalError(f"bad goal id {goal!r}")
    path = gdir / f"{goal}.json"
    if path.resolve().parent != gdir.resolve():
        raise GoalError(f"bad goal id {goal!r}")
    return path


def load(gdir: Path, goal: str) -> dict:
    path = goal_path(gdir, goal)
    try:
        data = _read_json(path)
    except FileNotFoundError:
        raise NotFound(f"unknown goal {goal}") from None
    except (OSError, ValueError):
        raise GoalError(f"unreadable goal {goal}") from None
    if not isinstance(data, dict):
        raise GoalError(f"unreadable goal {goal}")
    return data


def save(gdir: Path, rec: dict) -> None:
    _write_json(goal_path(gdir, rec["id"]), rec)


def create(gdir: Path, rec: dict) -> bool:
    """Create the record only when the file is absent (check and create under one lock); False when it exists."""
    path = goal_path(gdir, rec["id"])
    with locked(gdir):
        if path.exists():
            return False
        _write_json(path, rec)
        return True


# --- lease ----------------------------------------------------------------------------------------------------


def new_record(goal: str, order: str, session: str, spec_refs: list[dict], now: float) -> dict:
    return {
        "id": goal,
        "order": order,
        "spec_refs": spec_refs,
        "acceptance": [],
        "items": [],
        "waits": [],
        "tests": [],
        "lease": {"owner": session, "epoch": 1, "heartbeat": now, "wakeup": None, "sessions": [session]},
        "stopped": False,
        "stop": None,
        "refusal": None,
        "status": "active",
        "created": now,
    }


def producers(rec: dict) -> list[dict]:
    """Producers that own an OS process (``pid``); a sub-agent producer has none and never extends a lease."""
    found = [i["producer"] for i in rec["items"] if i["state"] == "running" and i.get("producer")]
    return [p for p in found + [w["producer"] for w in rec["waits"] if w.get("producer")] if p.get("pid")]


def producer_live(rec: dict, prod: dict | None, now: float, alive: Callable[[int], bool] = pid_alive) -> bool:
    """A producer works while its process lives, or (sub-agent, no pid of its own) while its owning session still owns
    the goal; both only until the recorded deadline. A producer without either marker never counts."""
    if not prod or now > prod.get("deadline", 0):
        return False
    if prod.get("pid"):
        return alive(int(prod["pid"]))
    return "agent" in prod and same_session(str(prod.get("session") or ""), rec["lease"]["owner"])


def projects_dirs() -> list[Path]:
    """Transcript roots: ``$CLAUDE_CONFIG_DIR/projects`` (desktop profiles) and ``~/.claude/projects``."""
    conf = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    found = [Path(conf) / "projects"] if conf else []
    found.append(Path.home() / ".claude" / "projects")
    return [p for n, p in enumerate(found) if p.is_dir() and p not in found[:n]]


def _transcript_mtime(session: str) -> float | None:
    names = {cli_session(session), session}
    times = [p.stat().st_mtime for d in projects_dirs() for n in names for p in d.glob(f"*/{n}.jsonl")]
    return max(times) if times else None


def lease_alive(
    rec: dict,
    now: float,
    probe_pid: Callable[[int], bool] = pid_alive,
    transcript_mtime: Callable[[str], float | None] = _transcript_mtime,
    limit: float = LEASE_LIMIT,
) -> bool:
    """Owner is alive while any of four conditions holds (10.2)."""
    lease = rec["lease"]
    if now - lease["heartbeat"] <= limit:
        return True
    seen = transcript_mtime(lease["owner"])
    if seen is not None and now - seen <= limit:
        return True
    if any(probe_pid(int(p["pid"])) and now <= p["deadline"] for p in producers(rec)):
        return True
    wake = lease.get("wakeup")
    return bool(wake) and now < wake["at"] + wake["interval"]


def check_epoch(rec: dict, session: str, epoch: int) -> None:
    lease = rec["lease"]
    if not same_session(lease["owner"], session) or lease["epoch"] != epoch:
        raise Stale(f"stale lease: owner {lease['owner']} epoch {lease['epoch']}; stand down")


def acquire(
    gdir: Path,
    goal: str,
    session: str,
    now: float | None = None,
    expect: int | None = None,
    **probes: object,
) -> dict:
    """Own session: heartbeat. Other session: atomic compare-and-increment takeover when the owner is not alive."""
    now = time.time() if now is None else now
    with locked(gdir):
        rec = load(gdir, goal)
        lease = rec["lease"]
        if expect is not None and lease["epoch"] != expect:
            raise Stale("epoch moved: another session took over")
        if rec["stopped"]:
            raise Stopped("goal stopped by the Operator")
        if not same_session(lease["owner"], session):
            if lease_alive(rec, now, **probes):  # type: ignore[arg-type]
                raise Refused(f"lease held by {lease['owner']} (alive)")
            lease["owner"], lease["epoch"] = session, lease["epoch"] + 1
            lease["sessions"] = [*lease.get("sessions", []), session]
        lease["heartbeat"] = now
        save(gdir, rec)
        return {"goal": goal, "epoch": lease["epoch"], "owner": session}


@contextlib.contextmanager
def txn(gdir: Path, goal: str, session: str, epoch: int, now: float | None = None) -> Iterator[dict]:
    """Fenced read-modify-write of one record; an exception skips the save."""
    with locked(gdir):
        rec = load(gdir, goal)
        check_epoch(rec, session, epoch)
        if rec["stopped"]:
            raise Stopped("goal stopped by the Operator")
        yield rec
        rec["lease"]["heartbeat"] = time.time() if now is None else now
        save(gdir, rec)


def stop(gdir: Path, goal: str, session: str, now: float | None = None) -> dict:
    with locked(gdir):
        rec = load(gdir, goal)
        rec["stopped"], rec["stop"] = True, {"session": session, "at": time.time() if now is None else now}
        save(gdir, rec)
        return rec


def resume(gdir: Path, goal: str) -> dict:
    """The only place that clears the Operator stop."""
    with locked(gdir):
        rec = load(gdir, goal)
        rec["stopped"], rec["stop"] = False, None
        rec["refusal"] = None  # a resumed goal may be refused again
        save(gdir, rec)
        return rec


# --- items, waits, criteria -----------------------------------------------------------------------------------


def check_deps(items: list[dict]) -> str | None:
    ids = {i["id"] for i in items}
    for item in items:
        for dep in item.get("after", []):
            if dep not in ids:
                return f"item {item['id']}: unknown dependency {dep}"
    color: dict[str, int] = {}

    def visit(node: str) -> bool:
        color[node] = 1
        for dep in next(i for i in items if i["id"] == node).get("after", []):
            if color.get(dep) == 1 or (dep not in color and visit(dep)):
                return True
        color[node] = 2
        return False

    return "dependency cycle" if any(i["id"] not in color and visit(i["id"]) for i in items) else None


def set_item(rec: dict, item_id: str, **fields: object) -> dict:
    if not _ID.match(item_id):
        raise GoalError(f"bad item id {item_id!r}")
    state = fields.get("state")
    if state is not None and state not in ITEM_STATES:
        raise GoalError(f"bad item state {state!r}")
    items = [dict(i) for i in rec["items"]]
    cur = next((i for i in items if i["id"] == item_id), None)
    if cur is None:
        cur = {"id": item_id, "after": [], "scope": [], "state": "ready", "attempts": 0}
        items.append(cur)
    agent = (cur.get("producer") or {}).get("agent")
    ran = agent or (cur.get("settled_by") or {}).get("agent") or cur.get("recover")
    if state == "delivered" and ran and cur["state"] != "delivered":
        raise Refused(f"item {item_id} was run by an executor: only its hand-back makes it delivered")
    if state == "done" and ran and cur["state"] not in ("delivered", "done"):
        raise Refused(
            f"item {item_id} was run by an executor and is {cur['state']}: only a delivered item is accepted as done"
        )
    cur.update({k: v for k, v in fields.items() if v is not None})
    if err := check_deps(items):
        raise GoalError(err)
    rec["items"] = items
    return cur


def set_wait(rec: dict, kind: str, arg: str, **fields: object) -> dict:
    if kind not in WAIT_KINDS:
        raise GoalError(f"bad wait kind {kind!r}")
    key = f"{kind} {arg}"
    found = next((w for w in rec["waits"] if w["key"] == key), None)
    created = found is None
    if found is None:  # at most one watcher per wait key
        found = {"key": key, "kind": kind, "arg": arg, "state": "live"}
        rec["waits"].append(found)
    release = fields.pop("release", None)  # True: a reservation wait; False: an explicit success wait
    if release is False:
        found.pop("release", None)  # an explicit dependency always needs the holder's success
    elif release and created:
        found["release"] = True  # never weakens a success wait registered earlier
    found.update({k: v for k, v in fields.items() if v is not None})
    return found


def set_wakeup(rec: dict, wake_id: str, at: float, interval: float) -> None:
    cur = rec["lease"].get("wakeup")
    if cur and cur["id"] != wake_id:
        raise Refused(f"wake-up {cur['id']} already registered for this goal")
    rec["lease"]["wakeup"] = {"id": wake_id, "at": at, "interval": interval}


def add_criterion(
    rec: dict, cid: str, source: str, kind: str, value: str, inputs: list[str], revision: str = ""
) -> None:
    if kind not in CHECK_KINDS:
        raise GoalError(f"bad check kind {kind!r}")
    if any(c["id"] == cid for c in rec["acceptance"]):
        raise GoalError(f"criterion {cid} exists; criteria are append-only")
    rec["acceptance"].append(
        {
            "id": cid,
            "source": source,
            "check": {"kind": kind, "value": value, "inputs": inputs, "revision": revision},
            "state": "open",
            "result": None,
            "superseded": None,
        }
    )


def mark_criterion(
    rec: dict, cid: str, *, met_sha: str = "", ref: str = "", reason: str = "", now: float = 0.0
) -> None:
    """``met`` with a result bound to a SHA, or ``superseded`` by a spec change or an Operator decision."""
    crit = next((c for c in rec["acceptance"] if c["id"] == cid), None)
    if crit is None:
        raise GoalError(f"unknown criterion {cid}")
    if met_sha:
        crit["state"], crit["result"] = "met", {"sha": met_sha, "at": now}
        return
    if ref == "operator":
        pass
    elif ref.startswith("spec:") and "@" in ref:
        path, blob = ref[5:].rsplit("@", 1)
        pins = {p["path"]: p["blob"] for p in rec["spec_refs"]}
        if pins.get(path) in (None, blob):
            raise GoalError("supersede needs a changed specification blob of a pinned path")
    else:
        raise GoalError("supersede needs ref 'operator' or 'spec:<path>@<new blob>'")
    crit["state"], crit["superseded"] = "superseded", {"ref": ref, "reason": reason, "at": now}


def git_rc(*args: str, cwd: Path | None = None) -> int:
    done = subprocess.run(["git", *args], capture_output=True, cwd=cwd, check=False)
    return done.returncode


def evidence_valid(crit: dict, run_git: Callable[..., int] = git_rc, dev: str = "origin/development") -> bool:
    """10.1: exact revision, or ancestor of ``origin/development`` (the merged state, never a stale local branch)
    with an unchanged declared input scope."""
    result, check = crit.get("result"), crit["check"]
    if crit["state"] != "met" or not result:
        return False
    sha = result["sha"]
    if check.get("revision"):
        return sha == check["revision"]
    if not check.get("inputs"):
        return False  # no declared scope: re-check on current development
    return (
        run_git("merge-base", "--is-ancestor", sha, dev) == 0
        and run_git("diff", "--quiet", sha, dev, "--", *check["inputs"]) == 0
    )


def pin_spec(path: str, cwd: Path | None = None) -> dict:
    data = (cwd or Path.cwd()).joinpath(path).read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 - git object id
    done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=cwd, check=False)
    return {"path": path, "commit": done.stdout.strip(), "blob": blob, "kind": "specification"}


# --- specification scope (a goal pinned to a canonical Delivery Specification) ------------------------------------
#
# The scope is what the specification states: one item and one criterion per task block (``#### <ID> <title>`` with
# ``- **Depends:**`` and ``- **Acceptance:**`` lines). Items and criteria are only ever added; a plan step never
# removes one, and a changed specification revision is surfaced (``spec_drift``), never taken over silently.

_TID = r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+"
_RANGE_SEP = r"\s*(?:\.\.|…)\s*"
_TASK = re.compile(rf"^#{{3,6}}\s+({_TID})(?:{_RANGE_SEP}({_TID}|\d+))?\s+(.*\S)\s*$")
_TASK_ID = re.compile(_TID)
_RANGE = re.compile(rf"({_TID}){_RANGE_SEP}({_TID}|\d+)")
_FIELD = re.compile(r"^-\s+\*\*(Depends|Acceptance|Status):\*\*\s*(.*\S)\s*$")
_WITHDRAWN = re.compile(r"\bWITHDRAWN\s*$")
SCOPE_ITEM = "spec-scope"


def scope_id(path: str) -> str:
    """Id of the one scope item of a specification without task blocks (one per specification path)."""
    return f"{SCOPE_ITEM}-{hashlib.sha1(path.encode()).hexdigest()[:8]}"  # noqa: S324


def _expand(first: str, last: str) -> list[str]:
    """``A-03..A-05`` or ``A-03..05``: every id of the numeric-suffix range, padding kept; ``[]`` if unreadable."""
    lo = re.fullmatch(r"(.*-)(\d+)", first)
    hi = re.fullmatch(r"(.*-)(\d+)", last) or (lo and re.fullmatch(r"()(\d+)", last))
    if not lo or not hi or hi.group(1) not in ("", lo.group(1)) or int(hi.group(2)) < int(lo.group(2)):
        return []
    return [f"{lo.group(1)}{n:0{len(lo.group(2))}d}" for n in range(int(lo.group(2)), int(hi.group(2)) + 1)]


_PAREN = re.compile(r"\([^()]*\)")
_BEFORE = re.compile(rf"\b(?:complete\s+)?before\s+({_TID}|[A-Z][A-Z0-9]*)\b")
_STAGE_TOKEN = re.compile(r"([A-Z][A-Z0-9]*)(?:\s+complete)?")
_OWN_WORK = re.compile(r"\bpart of this task\b", re.IGNORECASE)
# ``<goal-slug>/<TASK-ID>``: a task of another goal, enforced against that goal's record (``resolve_external``)
_GOAL_REF = re.compile(rf"(?<![\w./:-])([A-Za-z0-9][A-Za-z0-9._-]*)/({_TID})\b")


def stage_of(tid: str) -> str:
    """Stage of a task id: the parts between the family and the number (``AFS-W3G-06`` -> ``W3G``); ``""`` if none."""
    parts = tid.split("-")
    return "-".join(parts[1:-1]) if len(parts) > 2 else ""


def _dep_ids(text: str, family: set[str] | frozenset[str] = frozenset()) -> dict[str, list[str]]:
    """Raw dependency tokens of a Depends value, nothing dropped (``spec_tasks`` resolves them against the tasks).

    ``after``: task ids, expanded ranges and stage tokens (``W3``, ``W5 complete``); ``before``: what ``before <X>``
    names (a reverse edge); ``soft``: the same after ``soft:`` (ordering only, never blocking); ``ext``:
    ``<goal>/<TASK>`` tokens of the hard part (a task of another goal; never read after ``soft:``); ``bad``: every
    segment the grammar cannot read. Parenthesised text is a qualifier; ``none`` and a segment marked
    ``part of this task`` (work inside the task itself) name nothing. A segment naming a task id of ``family`` may
    carry prose and ids of other families as qualifiers around it; a segment naming only other families' ids is
    unreadable."""
    hard, _, soft_text = text.partition("soft:")
    out: dict[str, list[str]] = {"after": [], "before": [], "soft": [], "ext": [], "bad": []}
    for part, key in ((hard, "after"), (soft_text, "soft")):
        own = _PAREN.sub(lambda m: " part of this task " if _OWN_WORK.search(m.group(0)) else " ", part)
        for raw in re.split(r"[;,]", own):
            seg = " ".join(raw.split()).rstrip(".")
            if not seg or _OWN_WORK.search(seg) or seg.lower() == "none":
                continue
            if refs := _GOAL_REF.findall(seg):
                out["ext"] += [f"{g}/{t}" for g, t in refs] if key == "after" else []
                seg = _GOAL_REF.sub(" ", seg).strip(" .")
                if not seg:
                    continue
            for b in _BEFORE.finditer(seg):
                out["before"].append(b.group(1))
            seg = _BEFORE.sub(" ", seg).strip(" .")
            if not seg or seg.lower() == "none":
                continue
            found: list[str] = []
            ranges = list(_RANGE.finditer(seg))
            for m in ranges:
                ids = _expand(m.group(1), m.group(2))
                found += ids or []
                out["bad"] += [] if ids else [m.group(0)]
            seg_left = _RANGE.sub(" ", seg)
            found += [m.group(0) for m in _TASK_ID.finditer(seg_left)]
            found = [d for d in found if not family or d.split("-")[0] in family]  # other families: qualifiers
            if found:
                out[key] += found
            elif _STAGE_TOKEN.fullmatch(seg):
                out[key].append(_STAGE_TOKEN.fullmatch(seg).group(1))  # a stage token, resolved against the tasks
            elif not ranges:  # an unreadable range is already reported as itself
                out["bad"].append(seg)
    return out


def spec_tasks(text: str) -> list[dict]:
    """Tasks of a specification, read by a small grammar (nothing else is parsed).

    - Heading ``#### <ID> <title>``; ``#### <ID> .. <ID> <title>`` (``..`` or ``…``) is one parametric task standing for
      every id of the numeric-suffix range, the task fields shared by all. A table under it, one row per id (first cell
      the id, last cell its instance prerequisites), adds the row's dependencies to that id.
    - Fields ``- **Depends:**``, ``- **Acceptance:**``, ``- **Status:**`` (one line each). Depends names ids, ranges
      (``A-03..A-05``, ``A-03..05``) and stage tokens (``W3``: every active task of that stage); ``before <X>`` makes
      X depend on the task; ids after ``soft:`` are ``soft`` (ordering only); ``<goal>/<TASK-ID>`` is a task of
      another goal (``ext``, resolved against that goal's record, never here). Grammar: ``_dep_ids``.
    - A task is withdrawn when its heading ends in ``WITHDRAWN`` or its Status starts with it: it is returned (visible)
      with ``withdrawn`` set, is never a dependency and is no scope.
    - Acceptance is only what the field says (empty when unreadable, never the title). A dependency on an id of the
      specification's own family that is unknown, withdrawn, an unknown stage or a segment the grammar cannot read
      is listed in ``unreadable``: reported, never dropped.
    """
    blocks: list[dict] = []
    for line in text.splitlines():
        if m := _TASK.match(line):
            ids = _expand(m.group(1), m.group(2)) if m.group(2) else [m.group(1)]
            title = m.group(3)
            block = {"ids": ids or [m.group(1)], "title": title, "depends": "", "acceptance": "", "rows": {}}
            block |= {"withdrawn": bool(_WITHDRAWN.search(title)), "bad": [] if ids else [m.group(0)]}
            blocks.append(block)
        elif line.startswith("#"):
            blocks.append({})  # any other heading ends the block
        elif blocks and blocks[-1]:
            if f := _FIELD.match(line):
                key = f.group(1).lower()
                if key == "status":
                    blocks[-1]["withdrawn"] |= f.group(2).startswith("WITHDRAWN")
                else:
                    blocks[-1]["depends" if key == "depends" else "acceptance"] = f.group(2)
            elif line.startswith("|") and len(blocks[-1]["ids"]) > 1:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                blocks[-1]["rows"][cells[0]] = cells[-1]
    found = [b for b in blocks if b]
    active = {i for b in found if not b["withdrawn"] for i in b["ids"]}
    family = {i.split("-")[0] for b in found for i in b["ids"]}
    stages: dict[str, list[str]] = {}
    for b in found:
        for i in b["ids"]:
            if i in active and stage_of(i):
                stages.setdefault(stage_of(i), []).append(i)

    def resolve(tokens: list[str], tid: str) -> tuple[list[str], list[str]]:
        good: list[str] = []
        bad: list[str] = []
        for d in tokens:
            if d in active:
                good.append(d)
            elif "-" not in d and d in stages:
                good += stages[d]  # a stage token: every active task of the stage
            else:
                bad.append(d)  # unknown, withdrawn, another family or an unknown stage: reported
        return [d for d in dict.fromkeys(good) if d != tid], [*dict.fromkeys(bad)]

    tasks: list[dict] = []
    for b in found:
        deps = _dep_ids(b["depends"], family)
        for tid in b["ids"]:
            extra = _dep_ids(b["rows"].get(tid, ""), family)
            after, bad_after = resolve([*deps["after"], *extra["after"]], tid)
            before, bad_before = resolve([*deps["before"], *extra["before"]], tid)
            soft, bad_soft = resolve([*deps["soft"], *extra["soft"]], tid)
            task = {"id": tid, "title": b["title"], "acceptance": b["acceptance"], "withdrawn": b["withdrawn"]}
            task |= {"after": after, "before": before, "soft": [d for d in soft if d not in after]}
            task["ext"] = [*dict.fromkeys([*deps["ext"], *extra["ext"]])]
            task["unreadable"] = [*b["bad"], *deps["bad"], *extra["bad"], *bad_after, *bad_before, *bad_soft]
            tasks.append(task)
    by_id = {t["id"]: t for t in tasks if not t["withdrawn"]}
    for t in tasks:  # ``before X``: the reverse edge, X depends on the task
        for x in t["before"] if not t["withdrawn"] else []:
            if x in by_id and t["id"] not in by_id[x]["after"]:
                by_id[x]["after"].append(t["id"])
    return tasks


def _spec_text(path: str, root: Path) -> str:
    """Specification text; an unreadable file yields ``""`` (one scope item, and a pin that reports drift)."""
    try:
        return root.joinpath(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def spec_pins(rec: dict) -> list[dict]:
    return [p for p in rec["spec_refs"] if p.get("kind") == "specification"]


def spec_scope(rec: dict, path: str, root: Path) -> int:
    """Add the items and criteria the specification states; existing ones are never changed. Returns how many.
    Edges are only added here; ``sync_spec`` removes those a new revision no longer states."""
    scope = {"id": scope_id(path), "title": f"full scope of {path}", "after": []}
    scope["acceptance"] = f"every task and criterion of {path} met"
    found = spec_tasks(_spec_text(path, root))
    tasks = [t for t in found if not t["withdrawn"]] if found else [scope | {"unreadable": []}]  # withdrawn: no scope
    have_items, have_crit = {i["id"] for i in rec["items"]}, {c["id"] for c in rec["acceptance"]}
    owned = {i["id"] for i in rec["items"] if i.get("spec_task") and i.get("spec") != path}
    if clash := sorted(owned & {t["id"] for t in tasks}):
        raise GoalError(f"task id {', '.join(clash[:3])} of {path} already belongs to another specification")
    added = [t for t in tasks if t["id"] not in have_items]
    for t in tasks:
        cid = f"{t['id']}:acc"  # no readable acceptance: no criterion (never the title); the drift reports the defect
        if t["acceptance"] and cid not in have_crit:
            add_criterion(rec, cid, f"spec:{path}", "evidence", t["acceptance"], [path])
            for old in (i for i in rec["items"] if i["id"] == t["id"] and cid not in i.get("criteria", [])):
                old["criteria"] = [*old.get("criteria", []), cid]  # the specification now states what was missing
        if t["id"] in have_items:
            continue
        item = {
            "id": t["id"],
            "title": f"{t['id']} {t['title']}",
            "after": [],
            "scope": [],
            "state": "ready",
            "attempts": 0,
        }
        crit = [cid] if t["acceptance"] else []
        rec["items"].append(item | {"spec_task": t["id"], "spec": path, "criteria": crit})  # fmt: skip
    apply_spec_graph(rec, path, tasks)  # dependencies last, so every id exists
    return len(added)


def unmet(item: dict) -> list[str]:
    """Dependencies of an item nothing resolves (plan names, specification tokens, cycle edges): never dispatched."""
    return [*item.get("unmet_after", []), *item.get("spec_unmet", []), *item.get("ext_unmet", [])]


def resolve_external(rec: dict, lookup: Callable[[str, str], dict | None]) -> None:
    """Derive, for every item with ``ext_after`` (``<goal>/<TASK>``), what keeps it from starting; read-only.

    ``lookup(goal, task)`` returns that goal's item (``None``: unknown goal or task). ``ext_open``: refs whose task is
    not ``done`` yet (a plain dependency: the item waits). ``ext_unmet``: refs nothing resolves (unknown goal or task)
    or that would close a cycle across goals; fail closed, like ``spec_unmet``. Both are recomputed on every call,
    never carried."""
    own = {i["id"]: i for i in rec["items"]}

    def get(g: str, t: str) -> dict | None:
        return own.get(t) if g == rec["id"] else lookup(g, t)

    for item in rec["items"]:
        open_: list[str] = []
        bad: list[str] = []
        for ref in [] if item.get("state") == "done" else item.get("ext_after", []):  # a done item waits on nothing
            g, _, t = ref.partition("/")
            other = None if g == rec["id"] else lookup(g, t)
            if other is None:
                bad.append(f"ext-unknown:{ref}")
            elif _reaches((g, t), (rec["id"], item["id"]), get):
                bad.append(f"ext-cycle:{ref}")
            elif other.get("state") != "done":
                open_.append(ref)
        for key, val in (("ext_open", open_), ("ext_unmet", bad)):
            if val:
                item[key] = val
            else:
                item.pop(key, None)


def _reaches(start: tuple[str, str], target: tuple[str, str], get: Callable[[str, str], dict | None]) -> bool:
    """Whether ``start`` (goal, task) waits, through ``after`` and ``ext_after`` edges of any goal, on ``target``."""
    seen: set[tuple[str, str]] = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node == target:
            return True
        if node in seen:
            continue
        seen.add(node)
        item = get(*node)
        if item is not None:
            stack += [(node[0], d) for d in item.get("after", [])]
            stack += [(r.partition("/")[0], r.partition("/")[2]) for r in item.get("ext_after", [])]
    return False


def apply_spec_graph(rec: dict, path: str, tasks: list[dict], prev: list[dict] | None = None) -> dict:
    """Bring the edges of every item of ``path`` to the specification's graph.

    ``prev``: the tasks of the previously pinned revision (read from git by the pinned blob, no second store). An edge
    the previous revision stated and this one does not is removed (``after``, ``ext_after``); an edge the plan added
    (``plan_after``) or any edge the previous revision did not state is independently authorized and kept. Without
    ``prev`` nothing is removed. An edge of unknown origin (stated by neither revision nor the plan) is returned in
    ``ambiguous``, never dropped. ``soft_after`` is the specification's soft order only, so it is set exactly.
    Removals come first, then additions with cycle validation (an edge closing a cycle is ``spec_unmet``, the item is
    not dispatched). ``spec_unmet`` is derived: recomputed here, never carried; ``ext_open``/``ext_unmet`` keep only
    refs still named (``resolve_external`` recomputes them). Progress, history and evidence are untouched."""
    by_id = {i["id"]: i for i in rec["items"] if i.get("spec") == path or i["id"] == scope_id(path)}
    known = {i["id"] for i in rec["items"]}
    before = {t["id"]: t for t in prev or []}
    out: dict[str, list[str]] = {"removed": [], "ambiguous": []}
    for t in tasks:  # removals first, so a reversed edge is no false cycle
        item = by_id.get(t["id"])
        if item is None:
            continue
        own = set(item.get("plan_after", []))
        ext_now = {r for r in t.get("ext", []) if r.partition("/")[0] != rec["id"]}
        if (old := before.get(t["id"])) is not None:
            gone = (set(old.get("after", [])) - set(t.get("after", []))) - own
            gone_ext = set(old.get("ext", [])) - ext_now
            item["after"] = [d for d in item["after"] if d not in gone]
            if "ext_after" in item:
                item["ext_after"] = [r for r in item["ext_after"] if r not in gone_ext]
                for key in ("ext_open", "ext_unmet"):
                    if key in item:
                        item[key] = [r for r in item[key] if r.partition(":")[2 if ":" in r else 0] not in gone_ext]
                for key in ("ext_after", "ext_open", "ext_unmet"):
                    if key in item and not item[key]:
                        item.pop(key)
            out["removed"] += [f"{t['id']}<-{d}" for d in sorted(gone & set(known)) + sorted(gone_ext)]
        stated = set(t.get("after", [])) | set((old or {}).get("after", []))
        stray = [d for d in item["after"] if d not in stated and d not in own]  # unknown origin: reported, kept
        out["ambiguous"] += [f"{t['id']}<-{d}" for d in stray]
    for t in tasks:
        item = by_id.get(t["id"])
        if item is None:
            continue
        bad = list(t.get("unreadable", []))
        if ext := [r for r in t.get("ext", []) if r.partition("/")[0] != rec["id"]]:
            item["ext_after"] = [*dict.fromkeys([*item.get("ext_after", []), *ext])]
        bad += [f"ext-self:{r}" for r in t.get("ext", []) if r.partition("/")[0] == rec["id"]]
        for dep in t.get("after", []):
            if dep not in known:
                bad.append(dep)  # a task the record lacks (withdrawn here, never imported): reported
            elif dep not in item["after"]:
                item["after"].append(dep)
                if check_deps(rec["items"]):
                    item["after"].pop()
                    bad.append(f"cycle:{dep}")
        if soft := [d for d in t.get("soft", []) if d in known]:
            item["soft_after"] = soft
        else:
            item.pop("soft_after", None)  # the last soft edge removed
        if bad:
            item["spec_unmet"] = [*dict.fromkeys(bad)]
        else:
            item.pop("spec_unmet", None)
    return out


def sync_spec_graph(rec: dict, root: Path) -> None:
    """``apply_spec_graph`` for every pinned specification whose file still matches its pin (a changed revision is
    taken over only by ``spec-sync``)."""
    for pin in spec_pins(rec):
        try:
            data = root.joinpath(pin["path"]).read_bytes()
        except OSError:
            continue
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == pin["blob"]:  # noqa: S324
            found = spec_tasks(data.decode("utf-8", errors="replace"))
            apply_spec_graph(rec, pin["path"], [t for t in found if not t["withdrawn"]])


def spec_covers(title: str, rec: dict) -> list[str]:
    """Spec task ids a plan step names in its title (one step may cover several tasks; no 1:1 rule)."""
    ids = {i["id"] for i in rec["items"] if i.get("spec_task")}
    found = [m.group(0) for m in _TASK_ID.finditer(title)]
    return [t for n, t in enumerate(found) if t in ids and t not in found[:n]]


def plan_named(rec: dict, root: Path) -> list[str]:
    """Specification paths the goal's plan file names now (none for a goal without a readable plan)."""
    src = rec.get("source_plan")
    try:
        text = (root / str(src)).read_text(encoding="utf-8", errors="replace") if src else ""  # absolute stays absolute
    except OSError:
        return []
    return [path for path, _ in plan_specs(text.splitlines())]


def check_spec_drift(rec: dict, root: Path) -> dict | None:
    """Derive the drift from scratch (nothing stored is read) and keep it in ``rec['spec_drift']`` for the hooks.

    From the accepted pins, the files now, the plan now and the recorded unmet dependencies: ``revision`` (a pinned
    file differs, or is missing), ``path`` (the plan names a specification the goal could not take), ``dependency``
    (an item waits on a name nothing resolves). It blocks closing; the cause, not a flag, is what recovers it.
    """
    drift = None
    sync_spec_graph(rec, root)  # a record from an older parser gains its missing edges (same revision: nothing removed)
    for pin in spec_pins(rec):
        try:
            data = root.joinpath(pin["path"]).read_bytes()
            now_blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324
        except OSError:
            now_blob = "missing"
        if now_blob != pin["blob"]:
            drift = {"why": "revision", "path": pin["path"], "pinned": pin["blob"], "current": now_blob}
            break
    pinned = {p["path"] for p in spec_pins(rec)}
    if not drift and (loose := [p for p in plan_named(rec, root) if p not in pinned]):
        drift = {"why": "path", "path": loose[0]}
    if unmet_ids := [i["id"] for i in rec["items"] if unmet(i)]:
        drift = drift or {"why": "dependency", "path": min(pinned, default=""), "items": unmet_ids}
    if blank := [i for i in rec["items"] if i.get("spec_task") and not i.get("criteria")]:  # no readable acceptance
        drift = drift or {"why": "defect", "path": blank[0]["spec"], "items": [i["id"] for i in blank]}
    if drift:
        rec["spec_drift"] = drift
    else:
        rec.pop("spec_drift", None)
    return drift


def _pinned_tasks(root: Path, blob: str) -> list[dict] | None:
    """Active tasks of a pinned revision, read from git by its blob id; ``None`` when git no longer has it."""
    done = subprocess.run(["git", "cat-file", "blob", blob], capture_output=True, cwd=root, check=False)
    if done.returncode:
        return None
    return [t for t in spec_tasks(done.stdout.decode("utf-8", errors="replace")) if not t["withdrawn"]]


def _current_criterion(rec: dict, tid: str) -> dict | None:
    """The newest criterion of a spec task (``<ID>:acc``, ``<ID>:acc.<n>``), whatever its state."""
    found = [c for c in rec["acceptance"] if c["id"] == f"{tid}:acc" or c["id"].startswith(f"{tid}:acc.")]
    return found[-1] if found else None


def sync_spec(rec: dict, root: Path, now: float, adopt: str = "") -> dict:
    """Explicit acceptance of a specification change (the only way a changed revision is taken over).

    New tasks become items and criteria. A task whose acceptance text changed gets a new criterion, the old one is
    superseded against the new blob, and its item is reopened. A task gone from the specification stays open until
    the Operator supersedes it. The dependency graph is synced against the previously pinned revision
    (``apply_spec_graph``): edges it stated and the new one does not are removed, new ones added; ``removed`` and
    ``ambiguous`` (edges of unknown origin, kept) are returned. ``adopt`` limits the sync to that one path (pinned
    first when new). Every pin is synced on its own: an unreadable one is reported and the others still are.
    """
    changed: list[str] = []
    unreadable: list[str] = []
    graph: dict[str, list[str]] = {"removed": [], "ambiguous": []}
    for path in [adopt] if adopt else [p["path"] for p in spec_pins(rec)]:
        try:
            fresh = pin_spec(path, root)
        except OSError:
            if adopt:
                raise GoalError(f"specification unreadable: {adopt}") from None
            unreadable.append(path)
            continue
        pin = next((p for p in spec_pins(rec) if p["path"] == path), None)
        if pin is None:
            spec_scope(rec, path, root)  # refuses (before any change) a task id another specification already owns
            rec["spec_refs"].append(fresh)
            continue
        tasks = [t for t in spec_tasks(_spec_text(path, root)) if not t["withdrawn"]]
        prev = tasks if fresh["blob"] == pin["blob"] else _pinned_tasks(root, pin["blob"])
        if fresh["blob"] != pin["blob"]:
            for t in tasks:
                old = _current_criterion(rec, t["id"])  # the NEWEST criterion of the task, not the first one
                text = t["acceptance"]
                if old is None or not text or old["check"]["value"] == text:
                    continue  # a task new to the record is added by ``spec_scope`` below
                if old["state"] != "superseded":
                    ref = f"spec:{pin['path']}@{fresh['blob']}"
                    mark_criterion(rec, old["id"], ref=ref, reason="acceptance changed", now=now)
                n = sum(c["id"].startswith(f"{t['id']}:acc") for c in rec["acceptance"])
                new_id = f"{t['id']}:acc.{n}"
                add_criterion(rec, new_id, f"spec:{pin['path']}", "evidence", text, [pin["path"]])
                for item in rec["items"]:
                    if item.get("spec_task") == t["id"]:
                        item["criteria"] = [*item.get("criteria", []), new_id]
                        item["state"] = "ready" if item["state"] in ("done", "delivered") else item["state"]
                changed.append(t["id"])
            pin.update(commit=fresh["commit"], blob=fresh["blob"])
        spec_scope(rec, path, root)  # new tasks and criteria; the graph sync against the previous revision below
        found = apply_spec_graph(rec, path, tasks, prev)
        for key in graph:
            graph[key] += found[key]
    check_spec_drift(rec, root)
    return {"reopened": changed, "unreadable": unreadable, **graph}


# --- allocation -----------------------------------------------------------------------------------------------


def measure_free(path: Path) -> tuple[int, int]:
    """Measured free (RAM MB, disk MB); RAM 0 when it cannot be measured (admission then refuses)."""
    disk = shutil.disk_usage(path).free // 2**20
    ram = 0
    if sys.platform == "win32":
        import ctypes

        class Mem(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("p", ctypes.c_ulong)] + [
                (f"q{i}", ctypes.c_ulonglong) for i in range(7)
            ]

        mem = Mem()
        mem.l = ctypes.sizeof(Mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            ram = mem.q1 // 2**20  # ullAvailPhys
    else:
        with contextlib.suppress(OSError, ValueError, IndexError):
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    ram = int(line.split()[1]) // 1024
    return ram, disk


def _norm(scope: list[str]) -> list[str]:
    return [s.replace("\\", "/").strip("/") or "." for s in scope]


def scopes_overlap(a: list[str], b: list[str]) -> bool:
    for x in _norm(a):
        for y in _norm(b):
            if x == "." or y == "." or x == y or x.startswith(y + "/") or y.startswith(x + "/"):
                return True
    return False


def _alloc(gdir: Path) -> dict:
    try:
        data = _read_json(gdir / ALLOC_FILE)
    except (OSError, ValueError):
        data = None
    return data if isinstance(data, dict) else {"seq": 0, "reservations": []}


def reserve(
    gdir: Path,
    goal: str,
    item: str,
    session: str,
    epoch: int,
    *,
    ram_mb: int,
    disk_mb: int,
    scope: list[str],
    free: tuple[int, int],
    pid: int | None = None,
    started: bool = False,
    now: float | None = None,
) -> dict:
    """Atomic reservation: older overlapping reservation wins (later item waits), else headroom check (10.3).

    ``started`` marks the reservation materialized with the producer ``pid`` inside the same fenced transaction, so
    no Operator stop or takeover can fall between the reservation and its materialization.
    """
    now = time.time() if now is None else now
    with txn(gdir, goal, session, epoch, now) as rec:
        table = _alloc(gdir)
        rid = f"{goal}/{item}"
        mine = next((r for r in table["reservations"] if r["id"] == rid), None)
        if mine:
            if started:
                mine.update(materialized=True, pid=pid)
                _write_json(gdir / ALLOC_FILE, table)
            return {"admitted": True, "reservation": mine}
        older = next((r for r in table["reservations"] if scopes_overlap(r["scope"], scope)), None)
        if older:  # the later item needs the scope back, not the holder's success: a ``release`` wait
            set_wait(rec, "item", older["id"], item=item, release=True)
            return {"admitted": False, "wait": f"item {older['id']}"}
        pending = [r for r in table["reservations"] if not r["materialized"]]
        if (
            free[0] - sum(r["ram_mb"] for r in pending) < ram_mb
            or free[1] - sum(r["disk_mb"] for r in pending) < disk_mb
        ):
            return {"admitted": False, "wait": "resources"}
        table["seq"] += 1
        mine = {
            "id": rid, "goal": goal, "item": item, "session": session, "seq": table["seq"], "at": now,
            "ram_mb": ram_mb, "disk_mb": disk_mb, "scope": scope, "materialized": started,
            "deadline": now + RESERVE_TTL,
            "pid": pid or 0,  # no producer yet: never this short-lived process
        }  # fmt: skip
        table["reservations"].append(mine)
        _write_json(gdir / ALLOC_FILE, table)
        return {"admitted": True, "reservation": mine}


def release(
    gdir: Path,
    rid: str | None = None,
    dead: Callable[[int], bool] | None = None,
    fence: tuple[str, str, int] | None = None,
) -> list[str]:
    """Drop reservation ``rid`` (item ended) and/or every reservation whose known holder pid is dead.

    ``fence`` = (goal, session, epoch) checks the caller's lease inside the same lock; an explicit ``rid`` may then
    only name a reservation of that same goal (``Refused`` otherwise). A reservation without a known producer pid
    (not started yet) is never dropped as dead; one whose producer is alive is never dropped by ``dead``.
    """
    with locked(gdir):
        if fence is not None:
            rec = load(gdir, fence[0])
            check_epoch(rec, fence[1], fence[2])
            if rec["stopped"]:
                raise Stopped("goal stopped by the Operator")
        if fence is not None and rid is not None:
            table = _alloc(gdir)
            other = next((r for r in table["reservations"] if r["id"] == rid and r.get("goal") != fence[0]), None)
            if other:
                raise Refused(f"reservation {rid} belongs to goal {other.get('goal')}, not {fence[0]}")
        return release_held(gdir, rid, dead)


def release_held(gdir: Path, rid: str | None = None, dead: Callable[[int], bool] | None = None) -> list[str]:
    """Drop reservation ``rid`` and/or every one whose known holder pid is dead. The CALLER HOLDS the lock."""
    table = _alloc(gdir)
    gone = [
        r["id"]
        for r in table["reservations"]
        if r["id"] == rid or (dead is not None and int(r["pid"] or 0) > 0 and not dead(int(r["pid"])))
    ]
    table["reservations"] = [r for r in table["reservations"] if r["id"] not in gone]
    _write_json(gdir / ALLOC_FILE, table)
    return gone


RESERVE_TTL = 900.0  # an unfinished start (no running producer) holds its reservation this long, never longer


def reservation_stale(r: dict, rec: dict | None, now: float, alive: Callable[[int], bool] = pid_alive) -> str:
    """Why reservation ``r`` protects nothing any more (``""`` while it does). ``rec`` is its goal record or None."""
    if rec is None:
        return "goal-missing"
    item = next((i for i in rec["items"] if i["id"] == r.get("item")), None)
    state = item["state"] if item else ""
    if state in ("delivered", "done", "failed", "blocked"):
        return "item-ended"  # executor finished (or gave up): nothing runs under this reservation
    pid = int(r.get("pid") or 0)
    if state == "running" and item is not None:
        if producer_live(rec, item.get("producer"), now, alive):
            return ""
        return "dead-producer"  # crashed, sub-agent gone with its session, or deadline passed
    if pid > 0 and not alive(pid):
        return "dead-pid"
    if r.get("materialized") and pid > 0:
        return ""  # a live process holds it, whatever the item says
    if now > r.get("deadline", r.get("at", 0) + RESERVE_TTL):
        return "expired"  # a start that never produced a pid (failed start), or that never began
    return ""


def reclaim_held(
    gdir: Path, now: float, own: dict | None = None, alive: Callable[[int], bool] = pid_alive
) -> list[dict]:
    """Drop every stale reservation of every goal and re-own the live ones of ``own`` to its current owner.

    The CALLER HOLDS the lock. ``own`` is the in-memory record of the goal being judged (its unsaved state counts).
    A reservation held by a session that no longer owns its goal (takeover) is kept only while its producer
    lives, and then belongs to the new owner: one holder per reservation, never a second allocation.
    A reservation of ANOTHER goal whose owner is alive is dropped only on a hard fact (dead pid, ended item, missing
    goal), never because a deadline passed: only its own session observes its executors.
    """
    table = _alloc(gdir)
    cache: dict[str, dict | None] = {}
    kept: list[dict] = []
    dropped: list[dict] = []
    changed = False
    for r in table["reservations"]:
        gid = str(r.get("goal") or "")
        if own is not None and gid == own["id"]:
            rec: dict | None = own
        else:
            if gid not in cache:
                try:
                    cache[gid] = load(gdir, gid)
                except GoalError:
                    cache[gid] = None
            rec = cache[gid]
        why = reservation_stale(r, rec, now, alive)
        soft = why in ("expired", "dead-producer") and not int(r.get("pid") or 0)
        if soft and rec is not None and rec is not own and lease_alive(rec, now, alive):
            why = ""  # a deadline alone: the live owner of that goal settles its own executors, nobody else does
        if why:
            dropped.append({"id": r["id"], "why": why})
            continue
        if rec is not None and not same_session(str(r.get("session") or ""), rec["lease"]["owner"]):
            r["session"], changed = rec["lease"]["owner"], True
        kept.append(r)
    if dropped or changed:
        table["reservations"] = kept
        _write_json(gdir / ALLOC_FILE, table)
    return dropped


def materialize(gdir: Path, rid: str, pid: int | None = None, fence: tuple[str, str, int] | None = None) -> None:
    with locked(gdir):
        if fence is not None and not rid.startswith(f"{fence[0]}/"):
            raise Refused(f"reservation {rid} belongs to another goal")
        if fence is not None:
            rec = load(gdir, fence[0])
            check_epoch(rec, fence[1], fence[2])
            if rec["stopped"]:
                raise Stopped("goal stopped by the Operator")
        table = _alloc(gdir)
        for r in table["reservations"]:
            if r["id"] == rid:
                r["materialized"] = True
                if pid:
                    r["pid"] = pid  # the producer that now runs, never the short-lived CLI process
        _write_json(gdir / ALLOC_FILE, table)


# --- test evidence --------------------------------------------------------------------------------------------


def _git_out(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, cwd=root, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


def fingerprint(root: Path, options: str | None) -> dict:
    """``options`` None = not stated (unknown, never reusable); an empty string is the known value "no options"."""
    lock = root / "uv.lock"
    return {
        "commit": _git_out(root, "rev-parse", "HEAD"),
        "tree": _git_out(root, "rev-parse", "HEAD^{tree}"),
        "clean": _git_out(root, "status", "--porcelain") == "",
        "interpreter": sys.version.split()[0],
        "platform": sys.platform,
        "lock": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else "",
        "env": {name: os.environ.get(name, "") for name in TEST_ENV},
        "options": None if options is None else " ".join(options.split()),
    }


def junit_id(nodeid: str) -> str:
    """pytest node id to the junit ``classname::name`` form."""
    parts = nodeid.split("::")
    mod = re.sub(r"\.py$", "", parts[0]).replace("/", ".")
    return f"{'.'.join([mod, *parts[1:-1]])}::{parts[-1]}" if len(parts) > 1 else nodeid


def parse_junit(path: Path) -> dict[str, str]:
    from xml.etree import ElementTree  # noqa: PLC0415, S405 - local report file

    cases = {}
    for case in ElementTree.parse(path).getroot().iter("testcase"):  # noqa: S314
        kinds = {child.tag for child in case}
        outcome = (
            "failed"
            if "failure" in kinds
            else "error"
            if "error" in kinds
            else "skipped"
            if "skipped" in kinds
            else "passed"
        )
        cases[f"{case.get('classname', '')}::{case.get('name', '')}"] = outcome
    return cases


_FILTER_OPTS = re.compile(r"(?:^|\s)(?:-k|-m|--deselect|--ignore|--lf|--last-failed|--sw|--stepwise)(?=[\s=]|$|\S)")


def _path_norm(path: str) -> str:
    return re.sub(r"/+", "/", path.replace("\\", "/")).strip().removeprefix("./").rstrip("/")


def _dotted(path: str) -> str:
    return re.sub(r"\.py$", "", _path_norm(path)).replace("/", ".")


def _under(case: str, path: str) -> bool:
    prefix = _dotted(path)
    return case.startswith(prefix) and case[len(prefix) : len(prefix) + 1] in (".", ":")


def test_record(rec: dict, fp: dict, cases: dict[str, str], selectors: list[str] | None = None) -> None:
    rec["tests"].append({"fp": fp, "cases": cases, "selectors": [_path_norm(x) for x in selectors or []]})


def _selector_proven(old: dict, run: dict, target: str) -> bool:
    """10.4: a run proves a file / directory selector when it selected that path or a parent of it, was not filtered
    (no ``-k`` / ``-m`` / deselection), executed at least one case under it and every case under it passed."""
    path = _path_norm(target)
    if _FILTER_OPTS.search(" " + str(old.get("options", ""))):
        return False
    if not any("::" not in s and (s == path or path.startswith(s + "/")) for s in run.get("selectors", []) if s):
        return False
    outcomes = [o for c, o in run["cases"].items() if _under(c, path)]
    return bool(outcomes) and all(o == "passed" for o in outcomes)


def test_claim(rec: dict, fp: dict, targets: list[str], mandatory: bool = False) -> dict:
    """``reuse`` / ``partial`` (with the unproven targets) / ``run``; unknown field or ``mandatory`` is ``run``.

    Node ids are proven by an equivalent clean run that passed that case; file / directory selectors by
    ``_selector_proven``. Anything else stays unproven.
    """
    if (
        mandatory
        or not targets
        or not fp.get("clean")
        or fp.get("options") is None
        or any(v in ("", None) for k, v in fp.items() if k not in ("env", "options"))
    ):
        return {"answer": "run", "unproven": targets}
    proven: set[str] = set()
    paths: set[str] = set()
    for run in rec["tests"]:
        old = run["fp"]
        if not (
            old.get("clean")
            and all(old.get(k) == fp.get(k) for k in fp)
            and old.get("options") is not None
            and all(v not in ("", None) for k, v in old.items() if k not in ("env", "options"))
        ):
            continue
        proven |= {c for c, outcome in run["cases"].items() if outcome == "passed"}
        paths |= {_path_norm(t) for t in targets if "::" not in t and _selector_proven(old, run, t)}
    unproven = [t for t in targets if (_path_norm(t) not in paths if "::" not in t else junit_id(t) not in proven)]
    return {
        "answer": "reuse" if not unproven else "partial" if len(unproven) < len(targets) else "run",
        "unproven": unproven,
    }


# --- plan import / export -------------------------------------------------------------------------------------

_STEP = re.compile(r"^\s*[-*]\s+\[( |x|X|!)\]\s+(.*\S)\s*$")
_WAITING = re.compile(r"\s+-\s+waiting:", re.IGNORECASE)


def step_key(title: str, mark: str, known: Iterable[str] = ()) -> tuple[str, str]:
    """Key and ``waiting:`` text of one plan line (``mark`` is ``" "``, ``x`` or ``!``).

    The mark and a trailing ``- waiting: ...`` suffix (the last ``waiting:`` marker only) are stripped; the rest is the
    full title and is never split on `` - `` blindly. Only for a ``!`` line whose full title is not already a known
    key: when a prefix ending before a `` - `` is a known plan-step key, the line is that step with a reason suffix
    (the longest such prefix wins). Otherwise the full title is the key. Without known keys (first import) the full
    title is the key. Returns ``(key, wait text)``.
    """
    marks = list(_WAITING.finditer(title))
    base, wait = (title[: marks[-1].start()], title[marks[-1].end() :].strip()) if marks else (title, "")
    full = " ".join(base.rstrip(" -:").split()).lower()
    have = set(known)
    if mark == "!" and full not in have:
        cuts = [m.start() for m in re.finditer(r" - ", full)]
        return next((full[:c] for c in reversed(cuts) if full[:c] in have), full), wait
    return full, wait


_WAIT_PREFIX = re.compile(r"^\s*(task|pr-merged|checks|operator)\b", re.IGNORECASE)
_PR_REF = re.compile(r"(?:\bPR\s*#?|#)(\d+)(?:\s*@\s*([0-9a-f]{7,40})\b)?", re.IGNORECASE)
_SHA_REF = re.compile(r"\b[0-9a-f]{40}\b")
_CI_REF = re.compile(r"\bci:[a-z0-9_]+@[0-9a-f]{40}\b")


def wait_kind(text: str) -> str:
    """Wait kind of the text after ``waiting:``.

    An explicit kind is the first word (``operator <decision>``, ``pr-merged <n>``, ``checks <sha>``, ``task <name>``).
    ``operator`` comes ONLY from that word: "decision" or "approval" elsewhere in the text never makes an Operator
    wait (``decision table refresh`` is a task). Otherwise CI/checks and a PR merge are recognised; any other text is
    a task."""
    if m := _WAIT_PREFIX.match(text):
        return m.group(1).lower()
    low = text.lower()
    if re.search(r"\b(ci|checks?)\b", low):
        return "checks"
    if re.search(r"\bmerged?\b", low):
        return "pr-merged"
    return "task"


def wait_ref(text: str) -> str:
    """What a wait names, for the probes: ``pr:<n>`` or ``pr:<n>@<sha>`` (``PR 1603``, ``#1603@abc1234``),
    ``sha:<sha>`` (a full commit id), ``ci:<profile>@<sha>`` (a dispatched heavy CI run), else ``""`` (nothing a
    probe can verify: such a technical wait is never recorded live and never satisfied, K12). One contract with
    ``wait_kind``: an ``operator`` wait gets none (a decision is never answered by a merge or a CI result it mentions;
    ``operator PR <n> @ <sha>`` is matched on its exact head by ``wait_target``), while
    "Operator", "decision" or "approval" in a technical wait never take its probe away."""
    if wait_kind(text) == "operator":
        return ""
    if m := _CI_REF.search(text):
        return m.group(0)
    if m := _PR_REF.search(text):
        return f"pr:{m.group(1)}" + (f"@{m.group(2).lower()}" if m.group(2) else "")
    if m := _SHA_REF.search(text):
        return f"sha:{m.group(0)}"
    return ""


# the refs the probe of each technical wait kind reads (``ref_verdict``): ``checks`` the CI of a PR, a commit or a
# dispatched run; a merge or a task a merged PR or a finished dispatched run. Other kinds have their own source.
_PR, _RUN = r"pr:\d+(?:@[0-9a-f]{7,40})?", r"ci:[a-z0-9_]+@[0-9a-f]{40}"
PROBE_REFS = {
    "checks": re.compile(rf"{_PR}|sha:[0-9a-f]{{40}}|{_RUN}"),
    "pr-merged": re.compile(rf"{_PR}|{_RUN}"),
    "task": re.compile(rf"{_PR}|{_RUN}"),
}


def ref_verifiable(kind: str, ref: str) -> bool:
    """A probe can answer a wait of ``kind`` on ``ref``: always for the kinds a ref does not decide (``operator``: the
    Operator; ``item``, ``resources``: their own probes), for a technical kind only on a ref its probe reads."""
    return kind not in PROBE_REFS or PROBE_REFS[kind].fullmatch(ref) is not None


def probe_ref(kind: str, arg: str, text: str = "") -> str:
    """The ref a technical wait names in its text or argument (``pr:<n>`` for ``pr-merged <n>``); ``""``: none."""
    ref = wait_ref(f"{text} {arg}")
    return ref or (f"pr:{arg}" if kind == "pr-merged" and arg.isdigit() else "")


_SPECLINE = re.compile(r"^\s*Specification(-Revision)?:\s*`?([^`\s]+)`?\s*$")
SPEC_MARK = " <!-- igx-spec -->"
_AFTER = re.compile(r"^\s*<!--\s*igx-after:\s*(.*?)\s*-->\s*$")
_IDMARK = re.compile(r"^\s*<!--\s*igx-id:\s*(\S+)\s*-->\s*$")


def plan_specs(lines: list[str]) -> list[tuple[str, str]]:
    """``Specification: <path>`` lines of a plan, each with its optional ``Specification-Revision:``."""
    found: list[list[str]] = []
    for line in lines:  # the whole file: a named specification is never ignored because of where it stands
        if m := _SPECLINE.match(line):
            if m.group(1) and found:
                found[-1][1] = m.group(2)
            elif not m.group(1):
                found.append([m.group(2), ""])
    return [(p, r) for p, r in found]


def import_plan(goal: str, plan: Path, session: str, root: Path, now: float, known: Iterable[str] = ()) -> dict:
    """Plan file to a record: ``[x]`` done, ``[ ]`` ready, ``[!]`` blocked (``waiting:`` becomes a wait).

    ``known`` holds the plan-step keys already in the record (see ``step_key``)."""
    known = set(known)
    data = plan.read_bytes()
    stopped = {}
    with contextlib.suppress(OSError, ValueError):
        stopped = json.loads((root / ".tmp/session/autonomy/stopped-plans.json").read_text(encoding="utf-8"))
    rec = new_record(
        goal,
        plan.read_text(encoding="utf-8").splitlines()[0] if data else "",
        session,
        [{"path": str(plan), "commit": "", "blob": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}],  # noqa: S324
        now,
    )
    rec["source_plan"] = str(plan.resolve())  # always absolute: a relative path means a different file elsewhere
    rec["stopped"] = str(plan.resolve()) in stopped
    lines = data.decode("utf-8", errors="replace").splitlines()
    for path, revision in plan_specs(lines):  # the canonical specification the plan names: pinned, scope derived
        try:
            pin = pin_spec(path, root)
        except OSError:  # a missing specification is a pin that can never match: the goal cannot close over it
            pin = {"path": path, "commit": "", "blob": "", "kind": "specification"}
        try:
            spec_scope(rec, path, root)
        except GoalError:  # a task id owned by an earlier specification: no scope, no pin; the drift names the path
            continue
        if revision:  # the plan was exported at another revision: that is the pin, the file then differs from it
            pin["blob"] = revision
        rec["spec_refs"].append(pin)
    seen: dict[str, int] = {}
    wanted: dict[str, list[str]] = {}
    marks: dict[int, str] = {}  # step line number -> the item id an exported plan carries for it
    prev: int | None = None
    for n, line in enumerate(lines):
        if SPEC_MARK in line:
            prev = None
        elif _STEP.match(line):
            prev = n
        elif (mk := _IDMARK.match(line)) and prev is not None and _ID.match(mk.group(1)):
            marks[prev] = mk.group(1)
    used = {i["id"] for i in rec["items"]}
    last = ""  # item the next ``igx-after`` line belongs to
    for n, line in enumerate(lines):
        if SPEC_MARK in line:
            sm = _STEP.match(line.replace(SPEC_MARK, ""))
            first = sm.group(2).split()[0] if sm else ""
            last = first if first in used else ""
            continue
        m = _STEP.match(line)
        if not m:
            if (a := _AFTER.match(line)) and last:
                wanted[last] = [t.strip() for t in a.group(1).split("|") if t.strip()]
            continue
        mark, title = m.group(1).lower(), m.group(2)
        key, wait_text = step_key(title, mark, known)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key} #{seen[key]}"  # a duplicate step gets an occurrence suffix
        sid = "p" + hashlib.sha1(key.encode()).hexdigest()[:10]  # noqa: S324
        if (explicit := marks.get(n)) and explicit not in used:  # an exported item keeps the id it had
            sid = explicit
        last = sid
        used.add(sid)
        item = {"id": sid, "title": title}
        item |= {"after": [], "scope": [], "attempts": 0, "plan_key": key}
        if sid != "p" + hashlib.sha1(key.encode()).hexdigest()[:10]:  # noqa: S324
            item["explicit_id"] = True
        item["state"] = "done" if mark == "x" else "blocked" if mark == "!" else "ready"
        wait = bool(wait_text) and mark == "!"
        item["plan_wait"] = wait_text if wait else ""
        if wait:
            kind, ref = wait_kind(wait_text), wait_ref(wait_text)  # what the probes verify (R4)
            if ref_verifiable(kind, ref):
                item["state"], item["wait"] = "waiting", f"{kind} {item['id']}"
                set_wait(rec, kind, item["id"], item=item["id"], text=item["plan_wait"], ref=ref or None, release=False)
            else:  # nothing could ever answer it (K12): no wait, a block the bounded re-diagnosis takes (K1-K3)
                item["reason"] = "dead-wait"
        item["plan_state"] = "waiting" if wait else item["state"]  # what the plan says, whatever the engine made of it
        if covers := spec_covers(title, rec):
            item["covers"] = covers
        rec["items"].append(item)
    keys = {i["plan_key"]: i["id"] for i in rec["items"] if "plan_key" in i}
    ids = {i["id"] for i in rec["items"]}

    def resolve(name: str) -> str:  # ``id:<id>`` names an item by id, anything else a step key (or a plain id)
        return name[3:] if name.startswith("id:") and name[3:] in ids else keys.get(name, name)

    for item in rec["items"]:  # a plan carries dependencies by step key, item id or task id
        if item["id"] not in wanted:
            continue
        raw = wanted[item["id"]]
        named = [resolve(t) for t in raw]
        base = list(item["after"])  # what the specification already gives a spec item
        planned = [d for d in dict.fromkeys(named) if d in ids and d != item["id"]]
        good = [d for d in planned if d not in base]
        lost = [t for t, d in zip(raw, named, strict=True) if d not in ids]  # unresolved: unmet, never discarded
        item["after"] = [*base, *good]
        if check_deps(rec["items"]):  # a cycle: nothing is accepted, nothing is lost
            item["after"], lost = base, [*lost, *good]
            good = []
        if lost:
            item["unmet_after"] = [*dict.fromkeys(lost)]
        if (kept := [d for d in planned if d in item["after"]]) and item.get("spec_task"):
            item["plan_after"] = kept  # every edge the plan names on a spec item: kept when the spec drops it
    check_spec_drift(rec, root)
    return rec


def repo_root(start: Path) -> Path:
    """Nearest parent holding ``.git`` (the checkout), else ``start``."""
    here = start.resolve()
    return next((p for p in (here, *here.parents) if (p / ".git").exists()), here)


def clear_stopped_plan(root: Path, source_plan: str) -> None:
    """Drop the plan from the legacy ``stopped-plans.json`` so a later merge does not stop the record again.

    A relative ``source_plan`` (older record) is relative to the checkout ``root``, as everywhere else."""
    path = root / ".tmp/session/autonomy/stopped-plans.json"
    plan = Path(source_plan)
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.pop(str((plan if plan.is_absolute() else root / plan).resolve()), None) is not None:
            path.write_text(json.dumps(data), encoding="utf-8")


def export_plan(rec: dict, out: Path, root: Path) -> None:
    """Record back to a plan file and the active / stopped plan pointers (rollback path)."""
    mark = {"done": "x", "blocked": "!", "failed": "!", "waiting": "!"}
    # a plan names a dependency by step key, or ``id:<id>`` for an item without one (stable: no title guessing)
    names = {i["id"]: i.get("plan_key") or f"id:{i['id']}" for i in rec["items"]}
    names |= {i["id"]: f"id:{i['id']}" for i in rec["items"] if "|" in i.get("plan_key", "")}  # ``|`` separates names
    lines = [f"# {rec['id']}"]
    for pin in spec_pins(rec):  # the canonical specification and its pinned revision travel with the plan
        lines += [f"Specification: {pin['path']}", f"Specification-Revision: {pin['blob']}"]
    lines.append("")
    for i in rec["items"]:
        spec = bool(i.get("spec_task"))  # shown for the legacy view only; the specification derives it again
        title = i.get("title", i["id"])
        lines.append(f"- [{mark.get(i['state'], ' ')}] {title}" + (SPEC_MARK if spec else ""))
        if not spec:
            key = step_key(title, mark.get(i["state"], " "))[0]
            if i["id"] != "p" + hashlib.sha1(i.get("plan_key", key).encode()).hexdigest()[:10]:  # noqa: S324
                lines.append(f"  <!-- igx-id: {i['id']} -->")  # the importer keeps this id (a CLI item, a legacy id)
        after = [*i.get("after", []), *i.get("unmet_after", [])]  # an unmet dependency is still a dependency
        if after:
            lines.append(f"  <!-- igx-after: {' | '.join(names.get(d, d) for d in after)} -->")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    auto = root / ".tmp" / "session" / "autonomy"
    auto.mkdir(parents=True, exist_ok=True)
    if rec["stopped"]:
        path = auto / "stopped-plans.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        data[str(out.resolve())] = {
            "session": (rec["stop"] or {}).get("session", ""),
            "open": sum(i["state"] != "done" for i in rec["items"]),
        }
        path.write_text(json.dumps(data), encoding="utf-8")
    elif rec["status"] == "active":
        (auto / "active-plan").write_text(str(out) + "\n", encoding="utf-8")


# --- shell guard (not wired in this package) ------------------------------------------------------------------


def shell_guard_hook(data: dict) -> str | None:
    """Renew the caller's heartbeat; deny reason when its lease was superseded and the command has outside effect.

    Inactive when ``IGX_GOAL_MODE`` is ``off`` or ``shadow``; never raises; never returns an allow.
    """
    try:
        if mode() != "on":
            return None
        session = str(data.get("session_id") or "")
        command = str((data.get("tool_input") or {}).get("command") or "")
        if not session:
            return None
        gdir = goals_dir(cwd=Path(str(data.get("cwd") or Path.cwd())))
        now = time.time()
        reason = None
        for path in gdir.glob("*.json"):
            rec = _read_json(path)
            lease = rec["lease"] if isinstance(rec, dict) and "lease" in rec else None
            if not lease or not any(same_session(session, s) for s in lease.get("sessions", [])):
                continue
            if same_session(lease["owner"], session):
                if now - lease["heartbeat"] > 30:
                    with locked(gdir, timeout=1.0):
                        fresh = load(gdir, rec["id"])
                        if same_session(fresh["lease"]["owner"], session):
                            fresh["lease"]["heartbeat"] = now
                            save(gdir, fresh)
            elif _EFFECT.search(command):
                reason = (
                    f"igx goal {rec['id']}: lease taken over by {lease['owner']} (epoch {lease['epoch']}); stand down"
                )
        return reason
    except Exception:  # noqa: BLE001 - a guard helper must never break a shell call
        return None


# --- CLI ------------------------------------------------------------------------------------------------------


PID_MAX = 2**31 - 1  # above this no platform pid exists; a larger value would only overflow the probe


def _pid(value: str | None, *, required: bool) -> int:
    """Producer pid: a positive integer; omitted is 0 (not started) unless ``required``."""
    if value is None:
        if required:
            raise GoalError("reserve --started needs --pid (the producer's pid, not this CLI process)")
        return 0
    try:
        pid = int(value)
    except ValueError:
        raise GoalError(f"bad pid {value!r}") from None
    if not 0 < pid <= PID_MAX:
        raise GoalError(f"bad pid {value!r}: must be a positive integer up to {PID_MAX}")
    return pid


def _csv(value: str | None) -> list[str]:
    return [v for v in (value or "").split(",") if v]


def _build_parser():  # noqa: ANN202
    import argparse  # noqa: PLC0415

    top = argparse.ArgumentParser(prog="igx_goal")
    top.add_argument("--shadow", action="store_true")
    sub = top.add_subparsers(dest="verb", required=True)
    for verb in (
        "open item wait wake reserve release test-claim test-record status stop resume import-plan export-plan"
        " criterion spec-sync"
    ).split():
        p = sub.add_parser(verb)
        p.add_argument("goal", nargs="?", default="")
        p.add_argument("--session", default=os.environ.get("CLAUDE_CODE_SESSION_ID", ""))
        p.add_argument("--epoch", type=int, default=-1)
        for opt in (
            "order spec id after scope state executor branch pr head input title kind arg item pid limit wakeup"
            " interval job"
            " ram-mb disk-mb free-ram-mb free-disk-mb junit options targets plan out root source check value inputs"
            " revision met ref reason failure digest wait producer-pid producer-agent deadline rid"
        ).split():
            p.add_argument(f"--{opt}")
        for flag in ("add", "supersede", "mandatory", "dead", "resolve", "started"):
            p.add_argument(f"--{flag}", action="store_true")
    return top


def _run(a) -> dict:  # noqa: ANN001, C901, PLR0911, PLR0912
    gdir = goals_dir(a.shadow)
    now = time.time()
    root = Path(a.root) if a.root else Path.cwd()
    verb, goal, fence = a.verb, a.goal, (a.session, a.epoch)
    if goal or verb in ("open", "import-plan"):
        goal_path(gdir, goal)  # an invalid id is an error before any other step, never "goal does not exist"
    started_pid = _pid(a.pid, required=a.started) if verb == "reserve" else 0
    if verb == "open":
        try:
            return acquire(gdir, goal, a.session)
        except NotFound:
            rec = new_record(goal, a.order or "", a.session, [pin_spec(s, root) for s in _csv(a.spec)], now)
            for pin in rec["spec_refs"]:
                spec_scope(rec, pin["path"], root)  # the specification's tasks and criteria are the goal's scope
            if create(gdir, rec):
                return {"goal": goal, "epoch": 1}
            return acquire(gdir, goal, a.session)  # another process created it first: the normal existing outcome
    if verb == "stop":
        stop(gdir, goal, a.session)
        return {"stopped": goal}
    if verb == "resume":
        rec = resume(gdir, goal)
        if rec.get("source_plan") and not a.shadow:  # the shadow store never touches the real stopped-plans file
            clear_stopped_plan(repo_root(root), rec["source_plan"])  # the legacy stop file would stop it again
        return {"resumed": goal}
    if verb == "import-plan":
        plan = Path(a.plan)
        plan = plan if plan.is_absolute() else repo_root(root) / plan  # relative: against the checkout root
        rec = import_plan(goal, plan, a.session, root, now)
        if not create(gdir, rec):  # one exclusive path, shadow or not: an existing record is never replaced
            raise Refused(f"goal {goal} exists; import-plan never replaces a record")
        return {"goal": goal, "items": len(rec["items"]), "epoch": 1}
    if verb == "export-plan":
        export_plan(load(gdir, goal), Path(a.out), root)
        return {"exported": a.out}
    if verb == "status":
        rec = load(gdir, goal)
        try:
            from scripts.hooks.igx_reconcile import status_view  # noqa: PLC0415
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from igx_reconcile import status_view  # noqa: PLC0415
        view = status_view(rec, gdir, a.session, repo_root(root))  # read-only reconcile: never the stored digest
        return {
            **view,
            "epoch": rec["lease"]["epoch"],
            "owner": rec["lease"]["owner"],
            "stopped": rec["stopped"],
        }
    if verb == "test-claim":
        fp = fingerprint(root, a.options)
        return test_claim(load(gdir, goal), fp, _csv(a.targets), bool(a.mandatory))
    if verb == "release":
        if not goal:
            raise GoalError("release needs the goal id, --session and --epoch (fenced like every mutating verb)")
        return {"released": release(gdir, a.rid, pid_alive if a.dead else None, (goal, *fence))}
    if verb == "reserve":
        free = (int(a.free_ram_mb), int(a.free_disk_mb)) if a.free_ram_mb else measure_free(root)
        return reserve(
            gdir,
            goal,
            a.item,
            *fence,
            ram_mb=int(a.ram_mb or 0),
            disk_mb=int(a.disk_mb or 0),
            scope=_csv(a.scope),
            free=free,
            pid=started_pid,  # 0 = producer not started yet: never taken for a dead holder
            started=bool(a.started),
        )
    with txn(gdir, goal, *fence) as rec:
        if verb == "item":
            fields = {
                "after": _csv(a.after) if a.after is not None else None, "scope": _csv(a.scope) if a.scope else None,
                "state": a.state, "executor": a.executor, "branch": a.branch, "pr": a.pr, "head": a.head,
                "input": a.input, "title": a.title, "failure": a.failure, "last_digest": a.digest, "wait": a.wait,
            }  # fmt: skip
            if a.ram_mb:
                fields["ram_mb"] = int(a.ram_mb)
            if a.disk_mb:
                fields["disk_mb"] = int(a.disk_mb)
            if a.producer_pid:
                fields["producer"] = {"pid": int(a.producer_pid), "deadline": float(a.deadline or now + 3600)}
            elif a.producer_agent:  # an in-process sub-agent: no pid of its own; ``pending`` = id not known yet
                fields["producer"] = {
                    "agent": a.producer_agent,
                    "session": a.session,
                    "deadline": float(a.deadline or now + 3600),
                    "since": now,  # an executor the host never shows after the launch grace is requeued
                }
            if unknown := [d for d in fields["after"] or [] if d not in {i["id"] for i in rec["items"]}]:
                raise GoalError(f"unknown dependency {', '.join(unknown)}: an edge needs an existing item id")
            return set_item(rec, a.id, **fields)
        if verb == "wake":  # the session records the ONE scheduled wake-up of the goal (``none``: no scheduler tool)
            if not a.job:
                raise GoalError("wake needs --job <scheduler job id>, or --job none")
            set_wakeup(rec, a.job, now, float(a.interval or 900))
            return rec["lease"]
        if verb == "wait":
            if a.wakeup:
                set_wakeup(rec, a.wakeup, now, float(a.interval or 900))
            if a.kind:
                prod = (
                    {"pid": int(a.producer_pid), "deadline": float(a.deadline or now + 3600)}
                    if a.producer_pid
                    else None
                )
                if not (a.resolve or prod or ref_verifiable(a.kind, probe_ref(a.kind, a.arg or ""))):
                    raise GoalError(  # K12: an active wait nothing could ever answer is never recorded
                        f"a {a.kind} wait needs a PR, commit or CI run (PR <n> or #<n>, sha:<40 hex>,"
                        " ci:<profile>@<sha>) or a producer (--producer-pid)"
                    )
                return set_wait(
                    rec,
                    a.kind,
                    a.arg or "",
                    item=a.item,
                    producer=prod,
                    state="satisfied" if a.resolve else None,
                    release=False,
                )
            return rec["lease"]
        if verb == "criterion":
            if a.add:
                add_criterion(
                    rec, a.id, a.source or "", a.check or "evidence", a.value or "", _csv(a.inputs), a.revision or ""
                )
            else:
                mark_criterion(rec, a.id, met_sha=a.met or "", ref=a.ref or "", reason=a.reason or "", now=now)
            return {"criterion": a.id}
        if verb == "spec-sync":  # explicit acceptance of a changed specification revision (or one more specification)
            return sync_spec(rec, root, now, a.spec or "")
        if verb == "test-record":
            test_record(rec, fingerprint(root, a.options), parse_junit(Path(a.junit)), _csv(a.targets))
            return {"recorded": len(rec["tests"])}
    raise GoalError(f"unknown verb {verb}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        out = _run(args)
    except GoalError as exc:
        sys.stderr.write(f"igx_goal: {exc}\n")
        return exc.code
    sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")
    return OK


if __name__ == "__main__":
    sys.exit(main())
