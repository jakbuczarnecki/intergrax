# © Artur Czarnecki. All rights reserved.

"""Machine-wide admission control for new pytest runs.

Enforces the test budget of ``agent-env/rules/intergrax-core.md``: at most 10 concurrent pytest runs per machine,
and a new run starts only with at least 3 GiB of free RAM. The root ``conftest.py`` calls
:func:`apply_pytest_admission` from ``pytest_configure``; nothing else runs it.

Mechanism: one slot directory shared by all checkouts and worktrees holds files ``slot-0`` .. ``slot-9``. A run
claims one atomically (``os.open`` with ``O_CREAT | O_EXCL``) and writes its pid, process creation time, start
timestamp, cwd and a random token. A slot whose pid is dead, or whose pid was reused (creation time differs), is
stale: a starter takes the directory's reclaim lock (an OS file lock released automatically when its holder exits
or crashes), re-verifies the slot is still stale and only then deletes it. The slot is released by
``config.add_cleanup`` (runs at unconfigure) and by ``atexit``; a crash leaves a stale slot that the next
starter reclaims. Other processes are never signalled or touched.

Scope: the slot directory is per user (``%LOCALAPPDATA%`` on Windows; the temp directory, which follows ``TMPDIR``,
elsewhere), so the limit is machine-wide on a single-user machine, which is the supported setup. Slots that cannot be
created because of ``PermissionError`` are skipped; when every slot is skipped the refusal says
"slot dir not writable" instead of reporting active runs.

When a run is not admitted it waits with backoff up to a bound, then pytest stops with a usage error (exit 4).

Environment:

- ``IGX_PYTEST_ADMISSION=off`` disables the check; it is also disabled when ``CI`` is set (GitHub runners).
- ``IGX_OPERATOR_HEAVY_TESTS=1`` is the Operator mode switch: without it (and without ``CI``) a run that is broad by
  construction (no test path, the repository root, a whole tier, or more than one ``tests/<tier>/<area>`` directory
  in one run) is refused (:func:`heavy_run_reason`); test files, node ids, one area directory and narrower directories
  are never affected. This is the one check
  every launcher passes (bare ``pytest``, ``python -m pytest``, gate scripts, IDE). ``IGX_TEST_CHECKPOINT`` is set only
  by ``igx_gov prepush`` and the push gate for their own runs (the agreed checkpoint).
- ``IGX_PYTEST_ADMISSION_SLOT`` is set by the admitted run for its children; a nested pytest started by a test
  inherits the admission and skips the check (otherwise a full machine would deadlock).
- ``IGX_PYTEST_ADMISSION_WAIT_S`` bounds the wait in seconds (default 300; ``0`` fails immediately).
  The wait is always finite: an unparsable, non-finite or negative value means the default; the cap is 3600.
- ``IGX_PYTEST_ADMISSION_DIR`` overrides the slot directory (default ``%LOCALAPPDATA%/intergrax/pytest-admission``
  on Windows, ``<tempdir>/intergrax-pytest-admission`` elsewhere).
"""

from __future__ import annotations

import atexit
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from testing_support.checkpoint import checkpoint_active

MAX_CONCURRENT_RUNS = 10
MIN_FREE_RAM_BYTES = 3 * 1024**3
DEFAULT_MAX_WAIT_S = 300.0
MAX_WAIT_CAP_S = 3600.0
SLOT_ENV = "IGX_PYTEST_ADMISSION_SLOT"
SWITCH_ENV = "IGX_PYTEST_ADMISSION"
WAIT_ENV = "IGX_PYTEST_ADMISSION_WAIT_S"
DIR_ENV = "IGX_PYTEST_ADMISSION_DIR"
HEAVY_ENV = "IGX_OPERATOR_HEAVY_TESTS"
CHECKPOINT_ENV = "IGX_TEST_CHECKPOINT"
TIER_ROOTS = frozenset({"intergrax", "agents", "applications", "scripts", "testing_support"})
# A slot file whose content cannot be parsed is treated as being written for this long before it counts as stale.
_UNPARSEABLE_GRACE_S = 30.0


class PytestAdmissionRefused(RuntimeError):
    """The run was not admitted within the bounded wait."""


@dataclass(frozen=True)
class Admission:
    slot: int
    path: Path
    token: str


# --- process identity -------------------------------------------------------------------------------------------

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    _kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    _kernel32.GetProcessTimes.restype = wintypes.BOOL

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    _kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
    _kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259
    _ERROR_ACCESS_DENIED = 5

    def _process_state(pid: int) -> tuple[bool, int | None]:
        """Return (alive, creation time) using a query-only handle."""
        handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            # Access denied means the process exists but belongs to another user: alive, identity unknown.
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED, None
        try:
            code = wintypes.DWORD()
            if _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != _STILL_ACTIVE:
                return False, None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not _kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return True, None
            return True, (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        finally:
            _kernel32.CloseHandle(handle)

    def free_memory_bytes() -> int | None:
        """Available physical memory in bytes, or ``None`` when unknown."""
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullAvailPhys)

else:
    import fcntl

    def _posix_create_time(pid: int) -> int | None:
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
        except OSError:
            return None
        fields = raw.rsplit(")", 1)[-1].split()
        # Fields after the command name start at field 3 (state); starttime is field 22.
        return int(fields[19]) if len(fields) > 19 and fields[19].isdigit() else None

    def _process_state(pid: int) -> tuple[bool, int | None]:
        try:
            os.kill(pid, 0)  # signal 0: existence check only, nothing is delivered
        except ProcessLookupError:
            return False, None
        except PermissionError:
            return True, _posix_create_time(pid)
        except OSError:
            return False, None
        return True, _posix_create_time(pid)

    def free_memory_bytes() -> int | None:
        """Available physical memory in bytes, or ``None`` when unknown."""
        try:
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError, AttributeError):
            return None


def process_create_time(pid: int) -> int | None:
    """Creation time of ``pid`` in an OS-specific unit, or ``None`` when unknown or dead."""
    return _process_state(pid)[1]


def _owner_is_live(record: Mapping[str, object]) -> bool:
    pid = record.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    alive, create_time = _process_state(pid)
    if not alive:
        return False
    recorded = record.get("create_time")
    if isinstance(recorded, int) and create_time is not None and recorded != create_time:
        return False  # pid reused by another process
    return True


# --- slots ------------------------------------------------------------------------------------------------------


def default_slot_dir(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    override = env.get(DIR_ENV, "").strip()
    if override:
        return Path(override)
    local = env.get("LOCALAPPDATA", "").strip()
    if sys.platform == "win32" and local:
        return Path(local) / "intergrax" / "pytest-admission"
    return Path(tempfile.gettempdir()) / "intergrax-pytest-admission"


def _read_record(path: Path) -> tuple[bytes, dict[str, object] | None]:
    raw = path.read_bytes()
    try:
        record = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return raw, None
    return raw, record if isinstance(record, dict) else None


def _is_stale(path: Path, record: dict[str, object] | None) -> bool:
    if record is None:
        try:
            return time.time() - path.stat().st_mtime > _UNPARSEABLE_GRACE_S
        except OSError:
            return False
    return not _owner_is_live(record)


_LOCK_ATTEMPTS = 40
_LOCK_RETRY_S = 0.05


@contextmanager
def _reclaim_lock(slot_dir: Path) -> Iterator[bool]:
    """Hold the directory-wide reclaim lock; yields ``False`` when it stays busy for about two seconds.

    The lock is an OS byte-range lock (``msvcrt.locking`` / ``fcntl.flock``) on ``reclaim.lock``, so the OS drops it
    when its holder exits or crashes: it can never go stale. The lock file itself is never deleted.
    """
    try:
        handle = open(slot_dir / "reclaim.lock", "a+b")  # noqa: SIM115 - closed in finally
    except OSError:
        yield False
        return
    locked = False
    try:
        for attempt in range(_LOCK_ATTEMPTS):
            try:
                handle.seek(0)
                if sys.platform == "win32":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if attempt + 1 < _LOCK_ATTEMPTS:
                    time.sleep(_LOCK_RETRY_S)
        yield locked
    finally:
        if locked:
            try:
                handle.seek(0)
                if sys.platform == "win32":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def _reclaim_if_stale(path: Path) -> None:
    """Delete ``path`` only when it is stale, judged and deleted under the reclaim lock.

    Only reclaimers holding the lock delete a foreign slot file, and the owner of a stale slot is gone, so the file
    cannot be replaced between the verdict and the unlink: a fresh claim is never removed.
    """
    try:
        _, record = _read_record(path)
    except OSError:
        return
    if not _is_stale(path, record):
        return
    with _reclaim_lock(path.parent) as locked:
        if not locked:
            return  # another starter is reclaiming; the bounded wait retries
        try:
            _, record = _read_record(path)
        except OSError:
            return  # already reclaimed
        if _is_stale(path, record):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # Windows: briefly open by a reader; the next attempt retries


def _create_exclusive(path: Path) -> int:
    return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)


def _try_claim(slot_dir: Path, max_slots: int) -> tuple[Admission | None, int]:
    """Return the claimed slot (or ``None``) and how many slots were skipped on ``PermissionError``."""
    try:
        slot_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        return None, max_slots
    denied = 0
    for index in range(max_slots):
        path = slot_dir / f"slot-{index}"
        if path.exists():
            _reclaim_if_stale(path)
        try:
            fd = _create_exclusive(path)
        except FileExistsError:
            continue
        except PermissionError:
            denied += 1  # not writable, or (Windows) pending deletion by another starter
            continue
        token = os.urandom(8).hex()
        record = {
            "pid": os.getpid(),
            "create_time": process_create_time(os.getpid()),
            "started_at": time.time(),
            "cwd": os.getcwd(),
            "token": token,
        }
        with os.fdopen(fd, "wb") as handle:
            handle.write(json.dumps(record).encode("utf-8"))
        return Admission(slot=index, path=path, token=token), denied
    return None, denied


def acquire_admission(
    *,
    slot_dir: Path,
    max_slots: int = MAX_CONCURRENT_RUNS,
    min_free_bytes: int = MIN_FREE_RAM_BYTES,
    max_wait_s: float = DEFAULT_MAX_WAIT_S,
    free_memory_reader: Callable[[], int | None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Admission:
    """Claim a slot, waiting with backoff up to ``max_wait_s``; raise :class:`PytestAdmissionRefused` after."""
    reader = free_memory_bytes if free_memory_reader is None else free_memory_reader
    deadline = clock() + max(0.0, max_wait_s)
    delay = 0.5
    while True:
        free = reader()
        if free is not None and free < min_free_bytes:
            reason = f"free RAM {free / 1024**3:.1f} GiB is below {min_free_bytes / 1024**3:.1f} GiB"
        else:
            admission, denied = _try_claim(slot_dir, max_slots)
            if admission is not None:
                return admission
            if denied == max_slots:
                reason = f"slot dir not writable ({slot_dir})"
            elif denied:
                reason = f"no free slot: {max_slots - denied} active, {denied} not writable ({slot_dir})"
            else:
                reason = f"{max_slots}/{max_slots} pytest runs already active ({slot_dir})"
        remaining = deadline - clock()
        if remaining <= 0:
            raise PytestAdmissionRefused(reason)
        sleep(min(delay, remaining))
        delay = min(delay * 2, 10.0)


def release_admission(admission: Admission) -> None:
    """Delete the slot if it is still ours (idempotent; never removes another run's slot)."""
    try:
        _, record = _read_record(admission.path)
    except OSError:
        return
    if record is not None and record.get("token") == admission.token:
        try:
            admission.path.unlink()
        except OSError:
            pass


# --- pytest hook ------------------------------------------------------------------------------------------------


def admission_skip_reason(env: Mapping[str, str] | None = None) -> str | None:
    env = os.environ if env is None else env
    if env.get(SLOT_ENV):
        return "nested"
    if env.get("CI"):
        return "ci"
    if env.get(SWITCH_ENV, "").strip().lower() == "off":
        return "off"
    return None


def _max_wait_from_env() -> float:
    try:
        value = float(os.environ.get(WAIT_ENV, "").strip())
    except ValueError:
        return DEFAULT_MAX_WAIT_S
    if not math.isfinite(value) or value < 0:
        return DEFAULT_MAX_WAIT_S
    return min(value, MAX_WAIT_CAP_S)


def heavy_run_reason(
    args: Sequence[str],
    markexpr: str,
    root: Path,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    *,
    collect_only: bool = False,
) -> str | None:
    """Why a run is broad by construction (progressive testing), else ``None``.

    ``args`` are the explicit test targets; ``markexpr`` is kept for callers: a marker never narrows a selection.
    Broad: no target at all (the whole tree, also with only ``-k`` / ``-m``), the repository root, ``tests``,
    ``tests/<tier>``, a product tier root, or more than one area directory (``tests/<tier>/<area>``) in one run.
    Allowed: test files, node ids, one area directory per run (the slot and memory admission still apply), narrower
    directories, ``--collect-only`` (any target), ``CI``, Operator mode
    (``IGX_OPERATOR_HEAVY_TESTS=1``) and an agreed checkpoint (``IGX_TEST_CHECKPOINT``, set by ``igx_gov prepush``
    and the push gate for their own runs).
    """
    del markexpr
    env = os.environ if env is None else env
    if checkpoint_active(env) or collect_only:
        return None  # collect-only executes no test
    named = []
    pyargs = "--pyargs" in args  # then a dotted name is a module (a package directory or a module file), not a path
    for arg in args:
        if arg.startswith("-"):
            continue
        spec = arg.split("::", 1)[0]
        candidates = [spec]
        if pyargs and "/" not in spec and "\\" not in spec and not spec.endswith(".py"):
            dotted = spec.replace(".", "/")
            candidates = [dotted, dotted + ".py"]
        path = next((p for p in ((cwd / c).resolve() for c in candidates) if p.exists()), None)
        if path is None and pyargs:
            path = next((p for p in ((root / c).resolve() for c in candidates) if p.exists()), None)
        if path is not None:
            named.append(path)
        elif "/" in arg or "\\" in arg or ".py" in arg or "::" in arg or (pyargs and re.fullmatch(r"[\w.]+", spec)):
            return f"a test path that does not exist: {arg}"
        # anything else is a filter or marker word, not a target
    if not named:
        return "a run without a test path (the whole test tree)"
    base = root.resolve()
    areas: set[tuple[str, ...]] = set()
    for path in named:
        if not path.is_dir():
            continue
        try:
            rel = path.relative_to(base).parts
        except ValueError:
            continue
        if _broad_directory(rel):
            return f"a whole-layer run of {'/'.join(rel) or 'the repository root'}"
        if len(rel) == 3 and rel[0] == "tests":
            areas.add(rel)
    if len(areas) > 1:
        return f"a multi-area run ({', '.join(sorted('/'.join(a) for a in areas))}): one area directory per run"
    return None


def _read_or(read: Callable[[], object], default: object) -> object:
    """``read()``, or ``default`` when it raises ``AttributeError`` (a stand-in without that attribute)."""
    try:
        return read()
    except AttributeError:
        return default


def _refuse_heavy_run(config: pytest.Config) -> None:
    rootpath = _read_or(lambda: config.rootpath, None)
    params: Any = _read_or(lambda: config.invocation_params, None)
    option: Any = _read_or(lambda: config.option, None)
    explicit = _read_or(lambda: option.file_or_dir, None)  # positionals only (option values are not targets)
    args: Any = explicit if explicit is not None else _read_or(lambda: config.args, None)
    if args is None or rootpath is None or params is None:
        return  # not a real pytest config (unit tests of the hook use stand-ins)
    reason = heavy_run_reason(
        [*(["--pyargs"] if _read_or(lambda: option.pyargs, False) is True else []), *(str(a) for a in args)],
        str(_read_or(lambda: option.markexpr, "") or ""),
        Path(str(rootpath)),
        Path(str(params.dir)),
        collect_only=bool(_read_or(lambda: option.collectonly, False)),
    )
    if reason is not None:
        raise pytest.UsageError(
            f"pytest refused {reason}: broad runs are Operator mode or a justified checkpoint (CI runs them). Run the "
            f"targeted test files that follow from the diff (`uv run python -m scripts.governance.igx_gov tests` "
            f"lists candidates), once per package, or run `igx_gov prepush` as the checkpoint. Operator mode: set "
            f"{HEAVY_ENV}=1 in the process environment (agent-env/rules/intergrax-core.md, Test budget)."
        )


def _broad_directory(rel: tuple[str, ...]) -> bool:
    """A directory that is a whole layer by construction: the repository root, ``tests``, ``tests/<tier>`` or a product
    tier root. ``tests/<tier>/<area>`` is one area (allowed alone, see ``heavy_run_reason``)."""
    if not rel:
        return True
    if rel[0] == "tests":
        return len(rel) <= 2
    return rel[0] in TIER_ROOTS and len(rel) <= 1


def apply_pytest_admission(config: pytest.Config) -> None:
    """Gate a new top-level pytest run; called once from the root ``pytest_configure``."""
    if hasattr(config, "workerinput"):
        return
    _refuse_heavy_run(config)
    if admission_skip_reason() is not None:
        return
    slot_dir = default_slot_dir()
    try:
        admission = acquire_admission(
            slot_dir=slot_dir, max_wait_s=_max_wait_from_env(), free_memory_reader=free_memory_bytes
        )
    except PytestAdmissionRefused as exc:
        raise pytest.UsageError(
            f"pytest admission refused: {exc}. Machine budget: max {MAX_CONCURRENT_RUNS} concurrent runs and "
            f">= {MIN_FREE_RAM_BYTES // 1024**3} GiB free RAM (agent-env/rules/intergrax-core.md). Retry later; "
            f"{WAIT_ENV} sets the wait, {SWITCH_ENV}=off disables the check."
        ) from exc
    os.environ[SLOT_ENV] = f"slot-{admission.slot}"
    released = False

    def _release() -> None:
        nonlocal released
        if released:
            return
        released = True
        release_admission(admission)
        if os.environ.get(SLOT_ENV) == f"slot-{admission.slot}":
            del os.environ[SLOT_ENV]

    config.add_cleanup(_release)
    atexit.register(_release)
