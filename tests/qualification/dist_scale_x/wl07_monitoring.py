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


def _win_working_set(pid: int | None) -> float | None:
    import ctypes
    from ctypes import wintypes

    counters_type = _WinCounters.build()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(counters_type),
        wintypes.DWORD,
    ]
    handle = kernel32.GetCurrentProcess() if pid is None else kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        counters = counters_type()
        counters.cb = ctypes.sizeof(counters)
        if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return float(counters.WorkingSetSize)
    finally:
        if pid is not None:
            kernel32.CloseHandle(handle)


def rss_bytes(pid: int | None = None) -> float | None:
    """Resident set size of this process (or of ``pid``); None when it cannot be measured."""
    if sys.platform == "win32":
        return _win_working_set(pid)
    try:
        with open(f"/proc/{'self' if pid is None else pid}/statm", encoding="ascii") as handle:
            return float(int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE"))
    except OSError:
        return None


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
        self._current = []

    @property
    def sample_count(self) -> int:
        return len(self._all)

    @property
    def window_p95_ms(self) -> tuple[float, ...]:
        return tuple(self._windows)

    def overall_p95_ms(self) -> float | None:
        return p95(self._all)


def slope_per_sample(samples: list[float]) -> float | None:
    if len(samples) < 2:
        return None
    return (samples[-1] - samples[0]) / (len(samples) - 1)
