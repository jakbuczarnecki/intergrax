"""Run one long command with a wall-clock limit and one unambiguous end state.

This is a command wrapper, not a scheduler: the host (``run_in_background: true``) owns the waiting and the
completion notification. The wrapper adds what a bare command lacks:

* a time limit: at the limit the whole process tree is ended and the state is ``timeout`` (exit 124);
* a progress check: a tree that uses no processor time and writes no output for ``--stall`` seconds (default 1200,
  ``0`` = off) is ended the same way with a ``stalled`` note; a command that works is never ended before its limit,
  and while it works the record carries ``progress_at``;
* an end state on disk, ``<dir>/<name>.task.json``: ``success`` | ``error`` | ``timeout`` | ``cancelled``;
  a record left ``running`` by a wrapper that no longer lives is reported (and rewritten) as ``cancelled``;
* no duplicates: ``run`` refuses a name that is still running (exit 3) and a name that already has a result
  unless ``--rerun`` (exit 4), so a restart never repeats live work and never overwrites a finished result;
* no orphans: on Windows the tree runs in a job object that the system ends when the wrapper dies; on POSIX it
  runs in its own session and is ended by group at the limit or on ``cancel``.

Usage::

    python scripts/hooks/igx_bounded.py run --name <task> --limit <seconds> [--stall <seconds>] [--dir <dir>]
        [--rerun] [--goal <id> --epoch <n>] -- <command...>
    python scripts/hooks/igx_bounded.py status [--dir <dir>] [--json]   (json: pid and alive per task)
    python scripts/hooks/igx_bounded.py cancel --name <task> [--dir <dir>]

Default ``<dir>``: ``.tmp/session/tasks`` of the checkout that holds the current directory. Output of the command
goes to ``<dir>/<name>.log``. ``run`` exits with the command's code (124 timeout, 125 could not start).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

TASK_DIR = Path(".tmp") / "session" / "tasks"
SESSION_ENV = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_HOST_SESSION_ID")  # what --drop-session-env removes
SUFFIX = ".task.json"
EXIT_TIMEOUT = 124
EXIT_NOT_STARTED = 125
EXIT_RUNNING = 3
EXIT_HAS_RESULT = 4
MAX_LIMIT_S = 86400
DEFAULT_STALL_S = 1200.0  # no processor time and no output for this long: the command waits for nothing that comes
SAMPLE_S = 30.0
BEAT_S = 60.0
IDLE_CPU_S = 0.05  # processor seconds that count as work: a polling wait accumulates them, a dead wait never does
FINAL = ("success", "error", "timeout", "cancelled")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_WINDOWS = os.name == "nt"


def find_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


def task_dir(value: str | None) -> Path:
    return Path(value).resolve() if value else find_root(Path.cwd().resolve()) / TASK_DIR


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write(path: Path, record: dict) -> None:
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")  # per writer: wrapper and cancel never share it
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    for attempt in range(20):  # Windows refuses the replace while a reader holds the record open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _started_at(pid: int) -> float | None:
    """Start time of a live process, ``None`` when no such process lives (guards against a reused pid)."""
    if pid <= 0:
        return None
    if not _WINDOWS:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        except PermissionError:
            pass
        try:
            return Path(f"/proc/{pid}").stat().st_ctime
        except OSError:
            return 0.0
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(wintypes.HANDLE(handle), ctypes.byref(code)) or code.value != 259:
            return None
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(wintypes.HANDLE(handle), *[ctypes.byref(item) for item in times]):
            return 0.0
        ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        return ticks / 1e7 - 11644473600
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


def _alive(record: dict) -> bool:
    """Whether the wrapper that wrote ``record`` still lives (same pid and same start time)."""
    started = _started_at(int(record.get("pid") or 0))
    if started is None:
        return False
    known = record.get("pid_started")
    return known is None or started == 0.0 or abs(float(known) - started) < 2.0


def _job_for(process: subprocess.Popen) -> object | None:
    """Windows: put the child in a kill-on-close job, so its tree ends when this wrapper ends for any reason."""
    if not _WINDOWS:
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
    kernel.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(process._handle)))  # noqa: SLF001
    return job


def _cpu_seconds(job: object | None, process: subprocess.Popen) -> float | None:
    """Processor time the whole command tree has used so far; ``None`` when this host cannot tell."""
    if _WINDOWS:
        if not job:
            return None
        import ctypes
        from ctypes import wintypes

        info = (ctypes.c_int64 * 6)()  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION: user and kernel time come first
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.QueryInformationJobObject(wintypes.HANDLE(job), 1, ctypes.byref(info), ctypes.sizeof(info), None):
            return None
        return (info[0] + info[1]) / 1e7
    total, found = 0.0, False
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(fields) > 13 and fields[3] == str(process.pid):  # the session the command was started in
            total, found = total + int(fields[11]) + int(fields[12]), True
    return total / os.sysconf("SC_CLK_TCK") if found else None


def _wait(
    process: subprocess.Popen,
    limit: float,
    stall: float,
    sample: Callable[[], tuple[float, int] | None],
    beat: Callable[[], None],
    clock: Callable[[], float] = time.monotonic,
    interval: float = SAMPLE_S,
) -> tuple[int | None, str]:
    """Wait for the command: ``(exit code, "")``, or ``(None, "limit" | "stalled")`` when it must be ended.

    The limit bounds a command that works; it says nothing about one that stopped. Progress is what the tree itself
    shows: processor time used, or output written. A command that shows neither for ``stall`` seconds is not a long
    test, it is waiting for something that will not come. Any work, however long or slow (a wait that polls counts),
    keeps it running until the limit;
    where the host gives no processor figure nothing is ever judged stalled.
    """
    began = last = clock()
    seen = sample()
    while True:
        left = limit - (clock() - began)
        if left <= 0:
            return None, "limit"
        try:
            return process.wait(timeout=min(interval, left)), ""
        except subprocess.TimeoutExpired:
            pass
        now, current = clock(), sample()
        if current is None or seen is None:
            seen, last = current, now
        elif current[1] != seen[1] or current[0] - seen[0] >= IDLE_CPU_S:
            seen, last = current, now
            beat()
        elif stall and now - last >= stall:
            return None, "stalled"


def _same_process(pid: int, known: object) -> bool:
    """Whether ``pid`` is live and started when the record says: never act on a pid the system gave to another."""
    started = _started_at(pid)
    if started is None or started == 0.0 or not isinstance(known, (int, float)):
        return False
    return abs(float(known) - started) < 2.0


def _end_tree(pid: int) -> None:
    if pid <= 0:
        return
    if _WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, check=False)
        return
    import signal

    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def reconcile(path: Path) -> dict | None:
    """The record at ``path``; one left ``running`` by a dead wrapper becomes ``cancelled`` (and its tree is ended)."""
    record = _read(path)
    if record is None:
        return None
    if record.get("state") == "running" and not _alive(record):
        child = int(record.get("child_pid") or 0)
        if _same_process(child, record.get("child_started")):  # the command itself, not a later owner of its pid
            _end_tree(child)
        record.update(state="cancelled", exit_code=None, ended=_now(), note="wrapper ended before the command did")
        _write(path, record)
    return record


def records(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
    found = (reconcile(path) for path in sorted(directory.glob(f"*{SUFFIX}")))
    return [record for record in found if record is not None]


def snapshot(directory: Path) -> list[dict]:
    """The records as written, without reconciling (for a reader that must not change state)."""
    if not directory.is_dir():
        return []
    return [record for record in map(_read, sorted(directory.glob(f"*{SUFFIX}"))) if record is not None]


def run(
    name: str,
    limit: float,
    command: list[str],
    directory: Path,
    rerun: bool,
    goal: str | None = None,
    epoch: int | None = None,
    stall: float = DEFAULT_STALL_S,
    drop_session_env: bool = False,
) -> int:
    if not _NAME.match(name) or not 0 < limit <= MAX_LIMIT_S or not command:
        sys.stderr.write(
            f"igx_bounded: need --name [A-Za-z0-9_.-], 0 < --limit <= {MAX_LIMIT_S} and a command after `--`\n"
        )
        return 2
    if _names_vcs(command):
        sys.stderr.write(
            "igx_bounded: a command that names git or gh is not run here; run it directly, where the Bash guard "
            "judges it\n"
        )
        return 2
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / f"{name}.lock"
    try:  # one starter per name: two `run` calls issued together must not both pass the checks below
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        try:
            fresh = time.time() - lock.stat().st_mtime < 30
        except FileNotFoundError:
            fresh = True  # released this instant: the other starter owns the name
        if fresh:
            sys.stderr.write(f"igx_bounded: `{name}` is being started by another call; not started twice\n")
            return EXIT_RUNNING
        lock.touch()  # left by a starter that died between its checks and its first record
    released = False

    def release() -> None:
        nonlocal released
        if not released:  # once: after a long run the lock may belong to a later starter
            released = True
            lock.unlink(missing_ok=True)

    try:
        return _run_locked(name, limit, command, directory, rerun, release, goal, epoch, stall, drop_session_env)
    finally:
        release()


def _run_locked(
    name: str,
    limit: float,
    command: list[str],
    directory: Path,
    rerun: bool,
    release: Callable[[], None],
    goal: str | None = None,
    epoch: int | None = None,
    stall: float = DEFAULT_STALL_S,
    drop_session_env: bool = False,
) -> int:
    path = directory / f"{name}{SUFFIX}"
    previous = reconcile(path) if path.is_file() else None
    if previous is not None and previous.get("state") == "running":
        sys.stderr.write(f"igx_bounded: `{name}` is already running (pid {previous.get('pid')}); not started twice\n")
        return EXIT_RUNNING
    if previous is not None and not rerun:
        same = previous.get("command") == command and previous.get("cwd") == str(Path.cwd())
        advice = (
            "use that result only if nothing it covers changed since, else pass --rerun"
            if same
            else "that was a DIFFERENT command or directory: it is not a result of this one; pick a new name or --rerun"
        )
        sys.stderr.write(
            f"igx_bounded: `{name}` already ended: {previous.get('state')} (exit {previous.get('exit_code')}) "
            f"at {previous.get('ended')}, command {previous.get('command')}; {advice}\n"
        )
        return EXIT_HAS_RESULT
    if previous is not None:
        _write(directory / f"{name}.prev.json", previous)
    record = {
        "name": name,
        "command": command,
        "cwd": str(Path.cwd()),
        "limit_s": limit,
        "state": "running",
        "exit_code": None,
        "pid": os.getpid(),
        "pid_started": _started_at(os.getpid()),
        "child_pid": None,
        "started": _now(),
        "ended": None,
        "log": str(directory / f"{name}.log"),
        "session": os.environ.get("CLAUDE_CODE_SESSION_ID", "").strip(),  # whose background work it is
    }
    if goal is not None:  # the owner of this task: a later module can tell whose producer it is
        record.update(goal=goal, epoch=epoch)
    _write(path, record)
    release()  # the running record now refuses a second start
    began = time.monotonic()
    with (directory / f"{name}.log").open("wb") as log:
        try:
            process = subprocess.Popen(  # noqa: S603 - the caller's own command, argv form, no shell
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=not _WINDOWS,
                env={k: v for k, v in os.environ.items() if k not in SESSION_ENV} if drop_session_env else None,
            )
        except OSError as exc:
            record.update(state="error", exit_code=EXIT_NOT_STARTED, ended=_now(), note=f"not started: {exc}")
            _write(path, record)
            sys.stderr.write(f"igx_bounded: `{name}` not started: {exc}\n")
            return EXIT_NOT_STARTED
        job = _job_for(process)
        record.update(child_pid=process.pid, child_started=_started_at(process.pid))
        if (_read(path) or {}).get("state") == "cancelled":  # cancelled between the start record and this one
            _stop(process)
        else:
            _write(path, record)
        log_path = directory / f"{name}.log"

        def sample() -> tuple[float, int] | None:
            cpu = _cpu_seconds(job, process)
            try:
                return None if cpu is None else (cpu, log_path.stat().st_size)
            except OSError:
                return None

        def beat() -> None:  # the record's own age is the sign of life any reader may use; `cancel` keeps the last word
            if time.time() - beaten[0] >= BEAT_S and (_read(path) or {}).get("state") == "running":
                beaten[0] = time.time()
                record["progress_at"] = _now()
                _write(path, record)

        beaten = [time.time()]
        try:
            code, why = _wait(process, limit, stall, sample, beat, interval=SAMPLE_S)
            if code is None:
                _stop(process)
                code, state = EXIT_TIMEOUT, "timeout"
                if why == "stalled":
                    record["note"] = f"stalled: no processor time and no output for {int(stall)} s"
            else:
                state = "success" if code == 0 else "error"
        except KeyboardInterrupt:
            _stop(process)
            code, state = 130, "cancelled"
        _ = job  # held until the wrapper ends: the system then ends whatever the command left behind
    current = _read(path) or record
    if current.get("state") == "cancelled":  # `cancel` ended the tree and already wrote the end state
        state, code = "cancelled", current.get("exit_code")
    record.update(state=state, exit_code=code, ended=_now(), seconds=round(time.monotonic() - began, 1))
    _write(path, record)
    sys.stdout.write(f"igx_bounded: {name}: {state} (exit {code}) in {record['seconds']} s; log {record['log']}\n")
    return code if isinstance(code, int) else 1


_VCS = {"git", "git.exe", "gh", "gh.exe"}


def _names_vcs(command: list[str]) -> bool:
    """Whether any word of the command is ``git`` or ``gh``, bare or by path, also inside a quoted shell string.

    Publication and repository commands are judged by the Bash guard on the command line the agent writes; the
    wrapper must not become a second way to run them.
    """
    for argument in [*command, *(re.sub(r"['\"^`]", "", item) for item in command)]:  # also `g''it`, `g^it`
        for word in re.split(r"[\s;&|()'\"`]+", argument):
            if re.split(r"[\\/]", word)[-1].casefold() in _VCS:
                return True
    return False


def _stop(process: subprocess.Popen) -> None:
    """End the command and its tree; never wait without a limit for it to go."""
    _end_tree(process.pid)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def line_for(record: dict) -> str:
    state = record.get("state")
    tail = (
        f"pid {record.get('pid')}, limit {record.get('limit_s')} s"
        if state == "running"
        else f"exit {record.get('exit_code')}, ended {record.get('ended')}"
    )
    return f"{record.get('name')}: {state} ({tail})"


def status(directory: Path, as_json: bool) -> int:
    found = records(directory)
    if as_json:
        shown = [{**r, "alive": r.get("state") == "running" and _alive(r)} for r in found]
        sys.stdout.write(json.dumps(shown, indent=1) + "\n")
    elif not found:
        sys.stdout.write(f"igx_bounded: no task records in {directory}\n")
    else:
        sys.stdout.write("\n".join(line_for(record) for record in found) + "\n")
    return 0


def cancel(name: str, directory: Path) -> int:
    if not _NAME.match(name):
        sys.stderr.write("igx_bounded: need --name [A-Za-z0-9_.-]\n")
        return 2
    path = directory / f"{name}{SUFFIX}"
    record = reconcile(path) if path.is_file() else None
    if record is None:
        sys.stderr.write(f"igx_bounded: no task `{name}` in {directory}\n")
        return 2
    if record.get("state") == "running":
        record.update(state="cancelled", exit_code=None, ended=_now(), note="cancelled on request")
        _write(path, record)
        child = int(record.get("child_pid") or 0)
        if _same_process(child, record.get("child_started")):
            _end_tree(child)
    sys.stdout.write(line_for(record) + "\n")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="igx_bounded.py", description="Run one long command with a limit and an end state."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    run_parser = sub.add_parser("run", allow_abbrev=False)
    run_parser.add_argument("--name", required=True)
    run_parser.add_argument("--limit", required=True, type=float)
    run_parser.add_argument("--stall", type=float, default=DEFAULT_STALL_S)  # 0: never end it before the limit
    run_parser.add_argument("--dir")
    run_parser.add_argument("--rerun", action="store_true")
    run_parser.add_argument("--goal")
    run_parser.add_argument("--epoch", type=int)
    run_parser.add_argument("--drop-session-env", action="store_true")  # a child session must not inherit our ids
    run_parser.add_argument("command", nargs=argparse.REMAINDER)
    status_parser = sub.add_parser("status")
    status_parser.add_argument("--dir")
    status_parser.add_argument("--json", action="store_true")
    cancel_parser = sub.add_parser("cancel")
    cancel_parser.add_argument("--name", required=True)
    cancel_parser.add_argument("--dir")
    args = parser.parse_args(argv)
    directory = task_dir(args.dir)
    if args.action == "run":
        if args.command[:1] != ["--"]:  # the guard judges what follows `--`: no other way to pass a command
            sys.stderr.write("igx_bounded: put `--` before the command: run --name <n> --limit <s> -- <command>\n")
            return 2
        command = args.command[1:]
        stall = max(0.0, args.stall)
        return run(
            args.name, args.limit, command, directory, args.rerun, args.goal, args.epoch, stall, args.drop_session_env
        )
    if args.action == "status":
        return status(directory, args.json)
    return cancel(args.name, directory)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
