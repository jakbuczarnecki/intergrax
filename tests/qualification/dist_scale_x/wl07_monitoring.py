# © Artur Czarnecki. All rights reserved.

"""WL-7 soak signals measured with the standard library only (no psutil)."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable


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


def descendant_pids(root_pid: int) -> list[int] | None:
    """Every transitive child of ``root_pid`` (None when the process table cannot be read).

    On Windows the venv ``python.exe`` can be a launcher that starts the real interpreter as a child,
    so ``Popen.pid`` is not the worker; the whole tree is measured instead.
    """
    table = _parent_table()
    if table is None:
        return None
    found: list[int] = []
    frontier = [root_pid]
    while frontier:
        parent = frontier.pop()
        for pid, ppid in table.items():
            if ppid == parent and pid not in found and pid != root_pid:
                found.append(pid)
                frontier.append(pid)
    return found


def _parent_table() -> dict[int, int] | None:
    if sys.platform == "win32":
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
        try:
            entry = _Entry()
            entry.dwSize = ctypes.sizeof(entry)
            table: dict[int, int] = {}
            ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while ok:
                table[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
            return table
        finally:
            kernel32.CloseHandle(snapshot)
    table = {}
    try:
        for name in os.listdir("/proc"):
            if name.isdigit():
                try:
                    with open(f"/proc/{name}/stat", encoding="ascii", errors="replace") as handle:
                        table[int(name)] = int(handle.read().rsplit(")", 1)[1].split()[1])
                except (OSError, ValueError, IndexError):
                    continue
    except OSError:
        return None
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
            while now >= self._window_end:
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
