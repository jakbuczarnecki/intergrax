# © Artur Czarnecki. All rights reserved.

"""Memory and handles of this process on Windows. ``None`` where nothing can be read."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProcessUse:
    working_set_bytes: int
    handles: int
    host_memory_bytes: int


if sys.platform == "win32":
    from ctypes import wintypes

    class _MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class _MemoryStatus(ctypes.Structure):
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

    def read_process_use() -> ProcessUse | None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MemoryCounters), wintypes.DWORD]
        kernel.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatus)]
        process = kernel.GetCurrentProcess()
        counters = _MemoryCounters(cb=ctypes.sizeof(_MemoryCounters))
        handles = wintypes.DWORD()
        status = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
        read = (
            kernel.K32GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
            and kernel.GetProcessHandleCount(process, ctypes.byref(handles))
            and kernel.GlobalMemoryStatusEx(ctypes.byref(status))
        )
        if not read:
            return None
        return ProcessUse(counters.WorkingSetSize, handles.value, status.ullTotalPhys)

else:

    def read_process_use() -> ProcessUse | None:
        return None
