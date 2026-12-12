# © Artur Czarnecki. All rights reserved.

"""Session identity for the independence checks of the guarded merge (reviewer != implementer != merger).

The desktop host id ``sessionId`` and the transcript ids of one desktop session record are one session. Fixed roots
under the account home only, never an environment variable.
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path


class ToolError(RuntimeError):
    """A git, gh or OS call failed or a session record cannot be trusted; the guard cannot decide."""


def account_home() -> Path:
    """The home directory of the account that runs this process, asked from the OS.

    Never from an environment variable: ``Path.home()`` follows ``USERPROFILE`` on Windows and ``HOME`` elsewhere.
    """
    if sys.platform != "win32":
        import os
        import pwd

        try:
            return Path(pwd.getpwuid(os.getuid()).pw_dir)
        except KeyError as exc:
            raise ToolError("the OS has no home directory for the current account") from exc
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    userenv = ctypes.WinDLL("userenv", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    userenv.GetUserProfileDirectoryW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
        raise ToolError(f"cannot open the process token (Windows error {ctypes.get_last_error()})")
    try:
        size = wintypes.DWORD(32768)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not userenv.GetUserProfileDirectoryW(token, buffer, ctypes.byref(size)):
            raise ToolError(f"cannot read the user profile directory (Windows error {ctypes.get_last_error()})")
        return Path(buffer.value)
    finally:
        kernel32.CloseHandle(token)


DESKTOP_RECORD_GLOBS = (
    "AppData/Roaming/Claude/claude-code-sessions/*/*/local_*.json",
    "AppData/Local/ClaudeDesktopProfiles/*/desktop/claude-code-sessions/*/*/local_*.json",
)


@cache
def _record_aliases(path: Path, mtime_ns: int, size: int) -> frozenset[str]:
    """The ids one desktop session record names; ``mtime_ns`` and ``size`` only key the cache."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("not a JSON object")
    host, cli, prior = record.get("sessionId"), record.get("cliSessionId"), record.get("priorCliSessionIds")
    if not isinstance(host, str) or not host:
        raise ValueError("no sessionId")
    transcripts = [cli, *(prior if isinstance(prior, list) else [])]
    group = {f"{prefix}_{t}" for t in transcripts if isinstance(t, str) and t for prefix in ("local", "cli")}
    return frozenset({host, *group})


def _desktop_records(home: Path | None) -> tuple[list[frozenset[str]], set[str]]:
    """Alias groups of the desktop session records and the file stems of the unreadable ones.

    Fixed roots under the account home only, never an environment variable.
    """
    user = home or account_home()
    groups: list[frozenset[str]] = []
    unreadable: set[str] = set()
    for pattern in DESKTOP_RECORD_GLOBS:
        for path in user.glob(pattern):
            try:
                stat = path.stat()
                groups.append(_record_aliases(path, stat.st_mtime_ns, stat.st_size))
            except (OSError, ValueError, RecursionError) as exc:
                print(f"[WARN] unreadable session record {ascii(str(path))}: {type(exc).__name__}", file=sys.stderr)
                unreadable.add(path.stem)
    return groups, unreadable


def _expand(session: str, groups: list[frozenset[str]]) -> set[str]:
    aliases = {session}
    while True:
        grown = aliases.union(*(g for g in groups if g & aliases))
        if grown == aliases:
            return aliases
        aliases = grown


def same_session(left: set[str], right: set[str], home: Path | None = None) -> bool:
    """True when some id of ``left`` names the same session as some id of ``right`` (T-IGX-321-A).

    The desktop host id ``sessionId`` and the transcript ids ``cliSessionId``/``priorCliSessionIds`` (as ``local_``/
    ``cli_``) are one session; without a record the ids are compared as strings. ``ToolError`` instead of "different"
    (T-IGX-380-A) when an unreadable record (a record without ``sessionId`` counts) is named after a compared id or an
    alias of one, or when both sides hold a ``local_``/``cli_`` id that no readable record names: the unreadable
    record may name both.
    """
    groups, unreadable = _desktop_records(home)
    expanded = {i: _expand(i, groups) for i in left | right}
    if broken := sorted(unreadable & set().union(*expanded.values())):
        raise ToolError(f"unreadable desktop session record of a compared session: {broken}")
    if any(expanded[i] & right for i in left):
        return True
    named: set[str] = set().union(*groups)
    unnamed = [{i for i in side - named if i.startswith(("local_", "cli_"))} for side in (left, right)]
    if unreadable and all(unnamed):
        raise ToolError(f"unreadable desktop session records may name both compared sessions: {sorted(unreadable)}")
    return False
