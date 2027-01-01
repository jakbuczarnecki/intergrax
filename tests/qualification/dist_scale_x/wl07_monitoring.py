# © Artur Czarnecki. All rights reserved.

"""WL-7 soak signals measured with the standard library only (no psutil)."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable
from typing import Any


class _WinCounters:
    """Lazily built PROCESS_MEMORY_COUNTERS (Windows only)."""

    @staticmethod
    def build():  # type: ignore[no-untyped-def]
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ]

        return _Counters


_STILL_ACTIVE = 259


def _win_working_set(pid: int | None) -> float | None:
    import ctypes
    from ctypes import wintypes

    counters_type = _WinCounters.build()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(counters_type),
        wintypes.DWORD,
    ]
    handle = kernel32.GetCurrentProcess() if pid is None else kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) or exit_code.value != _STILL_ACTIVE:
            return None  # an exited process (its handle may still be open) is not a measurement of 0
        counters = counters_type()
        counters.cb = ctypes.sizeof(counters)
        if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return float(counters.WorkingSetSize) or None
    finally:
        if pid is not None:
            kernel32.CloseHandle(handle)


def rss_bytes(pid: int | None = None) -> float | None:
    """Resident set size of this process (or of ``pid``); None when it cannot be measured."""
    if sys.platform == "win32":
        return _win_working_set(pid)
    try:
        with open(f"/proc/{'self' if pid is None else pid}/statm", encoding="ascii") as handle:
            pages = int(handle.read().split()[1])
    except OSError:
        return None
    return float(pages * os.sysconf("SC_PAGE_SIZE")) if pages > 0 else None  # a zombie reports 0 pages


_ERROR_NO_MORE_FILES = 18

ProcessTable = dict[int, tuple[int, int | None]]  # pid -> (parent pid, start time; None when unknown)


def select_descendants(table: ProcessTable, root_pid: int) -> list[int] | None:
    """Transitive children of ``root_pid`` from a table; None when a candidate cannot be verified.

    A pid can be reused: an entry whose parent pid names a process that started *after* it is a stale
    link, not a child, and is ignored. A candidate whose start time (or its parent's) is unknown cannot be
    verified and makes the whole result None rather than a possibly wrong sum.
    """
    found: list[int] = []
    frontier = [root_pid]
    while frontier:
        parent = frontier.pop()
        parent_entry = table.get(parent)
        for pid, (ppid, start) in table.items():
            if ppid != parent or pid in found or pid == root_pid:
                continue
            parent_start = parent_entry[1] if parent_entry else None
            if start is None or parent_start is None:
                return None
            if start < parent_start:
                continue  # created before its alleged parent: the parent pid was reused
            found.append(pid)
            frontier.append(pid)
    return found


def descendant_pids(root_pid: int) -> list[int] | None:
    """Every transitive child of ``root_pid`` (None when the process table is incomplete or unverifiable).

    On Windows the venv ``python.exe`` can be a launcher that starts the real interpreter as a child,
    so ``Popen.pid`` is not the worker; the whole tree is measured instead.
    """
    table = _process_table()
    if table is None:
        return None
    return select_descendants(table, root_pid)


def collect_snapshot_entries(
    first: Callable[[], Any],
    following: Callable[[], Any],
    last_error: Callable[[], int],
) -> list[Any] | None:
    """Walk a first/next enumeration; None unless it ended with the documented end-of-list error."""
    entries: list[Any] = []
    ok = first()
    while ok:
        entries.append(ok)
        ok = following()
    return entries if last_error() == _ERROR_NO_MORE_FILES else None


def _read_text(path: str) -> str:
    with open(path, encoding="ascii", errors="replace") as handle:
        return handle.read()


def read_proc_table(proc_root: str = "/proc", read: Callable[[str], str] = _read_text) -> ProcessTable | None:
    """Process table from a /proc tree; a vanished process is skipped, any other failure gives None."""
    table: ProcessTable = {}
    try:
        names = os.listdir(proc_root)
    except OSError:
        return None
    for name in names:
        if not name.isdigit():
            continue
        try:
            fields = read(f"{proc_root}/{name}/stat").rsplit(")", 1)[1].split()
            table[int(name)] = (int(fields[1]), int(fields[19]))
        except (FileNotFoundError, ProcessLookupError):
            continue  # exited between the listing and the read (ESRCH on /proc): not a partial table
        except (OSError, ValueError, IndexError):
            return None  # not readable or not parseable: the enumeration is partial
    return table


_ERROR_INVALID_PARAMETER = 87  # OpenProcess for a pid that no longer exists


def open_failure_means_exited(error_code: int) -> bool:
    """True only for "no such process"; access denied (5) and the rest leave the start time unknown."""
    return error_code == _ERROR_INVALID_PARAMETER


def _process_table() -> ProcessTable | None:
    if sys.platform != "win32":
        return read_proc_table()
    import ctypes
    from ctypes import wintypes

    class _Entry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Entry)]
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Entry)]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        return None
    try:
        entry = _Entry()
        entry.dwSize = ctypes.sizeof(entry)

        def _first() -> tuple[int, int] | None:
            if not kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
                return None
            return int(entry.th32ProcessID), int(entry.th32ParentProcessID)

        def _next() -> tuple[int, int] | None:
            if not kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                return None
            return int(entry.th32ProcessID), int(entry.th32ParentProcessID)

        pairs = collect_snapshot_entries(_first, _next, ctypes.get_last_error)
    finally:
        kernel32.CloseHandle(snapshot)
    if pairs is None:
        return None
    table: ProcessTable = {}
    for pid, ppid in pairs:
        handle = kernel32.OpenProcess(0x1000, False, pid)
        start: int | None = None
        if not handle and open_failure_means_exited(ctypes.get_last_error()):
            continue  # the process ended between the snapshot and the open: not a partial table
        if handle:
            try:
                created, exited, kernel_t, user_t = (wintypes.FILETIME() for _ in range(4))
                if kernel32.GetProcessTimes(
                    handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel_t), ctypes.byref(user_t)
                ):
                    start = (created.dwHighDateTime << 32) | created.dwLowDateTime
            finally:
                kernel32.CloseHandle(handle)
        table[pid] = (ppid, start)
    return table


def process_tree_rss_bytes(root_pid: int | None = None) -> float | None:
    """RSS of ``root_pid`` (default: this process) plus every descendant; None when any is unmeasurable."""
    root = os.getpid() if root_pid is None else root_pid
    children = descendant_pids(root)
    if children is None:
        return None
    return combined_rss_bytes([root, *children])


def combined_rss_bytes(pids: Iterable[int]) -> float | None:
    """Sum of the RSS of every pid; None when any one of them cannot be measured (never a partial sum)."""
    total = 0.0
    for pid in pids:
        value = rss_bytes(pid)
        if value is None:
            return None
        total += value
    return total


def process_handles() -> int | None:
    """Open handles (Windows) or file descriptors (Linux); None when unavailable."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        count = wintypes.DWORD()
        if not kernel32.GetProcessHandleCount(kernel32.GetCurrentProcess(), ctypes.byref(count)):
            return None
        return int(count.value)
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


def _proc_thread_count(pid: int, read: Callable[[str], str] = _read_text) -> int | None:
    try:
        status = read(f"/proc/{pid}/status")
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith("Threads:"):
            return int(line.split()[1])
    return None


def _win_thread_counts() -> dict[int, int] | None:
    import ctypes
    from ctypes import wintypes

    class _Entry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Entry)]
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Entry)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        return None
    counts: dict[int, int] = {}
    try:
        entry = _Entry()
        entry.dwSize = ctypes.sizeof(entry)
        more = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            counts[int(entry.th32ProcessID)] = int(entry.cntThreads)
            more = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    return counts


def process_tree_thread_count(root_pid: int | None = None) -> int | None:
    """Threads of ``root_pid`` (default: this process) and its descendants; None when any is unknown."""
    root = os.getpid() if root_pid is None else root_pid
    children = descendant_pids(root)
    if children is None:
        return None
    pids = [root, *children]
    if sys.platform == "win32":
        counts = _win_thread_counts()
        if counts is None or root not in counts:
            return None
        return sum(counts.get(pid, 0) for pid in pids)
    values = [_proc_thread_count(pid) for pid in pids]
    if any(value is None for value in values):
        return None
    return sum(values)


def p95(samples: list[float]) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    return ordered[int(round(0.95 * (len(ordered) - 1)))]


class LatencyWindows:
    """p95 per sampling window over every operation, plus the overall p95."""

    def __init__(self, *, window_seconds: float, started_at: float) -> None:
        self._window_seconds = window_seconds
        self._window_end = started_at + window_seconds
        self._current: list[float] = []
        self._all: list[float] = []
        self._windows: list[float] = []
        self._counts: list[int] = []

    def add(self, *, now: float, latency_ms: float) -> None:
        if now >= self._window_end:
            self.close()
            self._window_end += self._window_seconds
            while now >= self._window_end:
                self._counts.append(0)  # a whole window without one operation is a thin window, not a missing one
                self._window_end += self._window_seconds
        self._current.append(latency_ms)
        self._all.append(latency_ms)

    def close(self) -> None:
        value = p95(self._current)
        if value is not None:
            self._windows.append(value)
        self._counts.append(len(self._current))
        self._current = []

    @property
    def sample_count(self) -> int:
        return len(self._all)

    @property
    def window_sample_counts(self) -> tuple[int, ...]:
        return tuple(self._counts)

    @property
    def window_p95_ms(self) -> tuple[float, ...]:
        return tuple(self._windows)

    def overall_p95_ms(self) -> float | None:
        return p95(self._all)


def slope_per_sample(samples: list[float]) -> float | None:
    if len(samples) < 2:
        return None
    return (samples[-1] - samples[0]) / (len(samples) - 1)
