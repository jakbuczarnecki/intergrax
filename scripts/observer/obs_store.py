"""Experiment storage of the AUTONOMY OBSERVER.

Everything the observer writes lives in one experiment directory outside version control
(default ``<main checkout>/.tmp/observer/<experiment>/``):

* ``experiment.json``  - identity, mode, baseline (written once, then only ``stopped_at``)
* ``events.jsonl``     - append-only event log, one JSON object per line, written by the daemon only
* ``manual.jsonl``     - operator marks and audit classifications, written by the ``mark``/``classify`` CLI only
* ``tokens.jsonl``     - one row per observed model call (last usage per message id wins in reports)
* ``snapshots.jsonl``  - periodic state snapshots (counts, slots, resources, observer overhead)
* ``state.json``       - source cursors; replaced atomically after every tick
* ``observer.pid`` / ``observer.lock`` / ``STOP`` - process control

Each file has exactly one writer process, so concurrent writes never interleave. Event ids are
deterministic digests of the source record, so a restart that re-reads a source from an older cursor
never duplicates an event: ids already present in the log are skipped.

Source files are opened read-only with ``FILE_SHARE_DELETE`` on Windows, so an ``os.replace`` of a Goal
Record by ``igx_goal`` never fails because the observer is reading it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = "igx-observer-event/1"

CONFIDENCE = ("fact", "inferred", "missing")
OPERATOR = ("confirmed", "suspected", "none", "unknown")

_SECRET_PATTERNS = [
    re.compile(r"(?i)\b(gh[pousr]_[A-Za-z0-9]{20,})"),
    re.compile(r"(?i)\b(github_pat_[A-Za-z0-9_]{20,})"),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,})"),
    re.compile(r"(?i)\b(xox[abposr]-[A-Za-z0-9\-]{10,})"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"(?i)((?:api[_-]?key|token|secret|password|passwd|authorization|bearer)\s*[:=]\s*)((?:bearer|basic|token)\s+\S+|\S+)"
    ),
    re.compile(r"(?i)(bearer\s+)([A-Za-z0-9._\-~+/=]{8,})"),
    # JSON-quoted keys: "api_key": "value"
    re.compile(r"(?i)(\"(?:api[_-]?key|[a-z_]*token|secret|password|passwd|authorization)\"\s*:\s*)(\"[^\"]*\")"),
]


def scrub(value: Any, limit: int = 400) -> Any:
    """redact() for every string inside a structured value (before/after/data, state snapshots)."""
    if isinstance(value, str):
        return redact(value, limit) if value else value
    if isinstance(value, dict):
        return {k: scrub(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, limit) for v in value]
    return value


def redact(text: str, limit: int = 240) -> str:
    """Short, secret-free excerpt: secrets masked, whitespace collapsed, length capped."""
    out = " ".join(str(text).split())
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 2:
            out = pat.sub(lambda m: m.group(1) + "<redacted>", out)
        else:
            out = pat.sub("<redacted>", out)
    if len(out) > limit:
        out = out[: limit - 1] + "…"
    return out


def utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_iso(value: str) -> float | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def digest(*parts: object) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode("utf-8", "replace"))
        h.update(b"\x1f")
    return h.hexdigest()[:20]


# --------------------------------------------------------------------------- read-only source access


def read_shared(path: Path) -> bytes | None:
    """Whole file, read without ever blocking a writer's rename/replace (None if missing/locked)."""
    if sys.platform == "win32":
        return _read_shared_win(path, 0, -1)
    try:
        return path.read_bytes()
    except OSError:
        return None


def read_shared_from(path: Path, offset: int, max_bytes: int) -> bytes | None:
    """Up to ``max_bytes`` from ``offset`` (shared read; None if missing/locked)."""
    if sys.platform == "win32":
        return _read_shared_win(path, offset, max_bytes)
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            return fh.read(max_bytes)
    except OSError:
        return None


def _read_shared_win(path: Path, offset: int, max_bytes: int) -> bytes | None:
    import ctypes  # noqa: PLC0415
    import msvcrt  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel32.CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    generic_read, share_all, open_existing, normal = 0x80000000, 0x7, 3, 0x80
    handle = create(str(path), generic_read, share_all, None, open_existing, normal, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        return None
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | (os.O_BINARY if sys.platform == "win32" else 0))
    except OSError:
        kernel32.CloseHandle(handle)
        return None
    with os.fdopen(fd, "rb") as fh:
        if offset:
            fh.seek(offset)
        return fh.read() if max_bytes < 0 else fh.read(max_bytes)


def read_json(path: Path) -> Any:
    raw = read_shared(path)
    if raw is None:
        return None
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return None  # partial or concurrent write: retried on the next tick


def complete_lines(chunk: bytes) -> tuple[list[bytes], int]:
    """Complete lines of ``chunk`` and the number of bytes they span (a trailing partial line waits)."""
    end = chunk.rfind(b"\n")
    if end < 0:
        return [], 0
    return chunk[: end + 1].splitlines(), end + 1


# --------------------------------------------------------------------------- experiment store


def default_data_root() -> Path:
    """``<main checkout>/.tmp/observer`` (resolved from the git common dir, also inside a worktree)."""
    here = Path.cwd()
    for cand in (here, *here.parents):
        git = cand / ".git"
        if git.is_dir():
            return cand / ".tmp" / "observer"
        if git.is_file():
            text = git.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"gitdir:\s*(.+)", text)
            if m:
                gd = Path(m.group(1).strip())
                common = gd.parent.parent if gd.parent.name == "worktrees" else gd
                return common.parent / ".tmp" / "observer"
    return here / ".tmp" / "observer"


def atomic_write_json(path: Path, data: object) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.01)


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Records of a JSONL file; malformed or partial lines are skipped."""
    raw = read_shared(path)
    if not raw:
        return
    for line in raw.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            yield rec


class Experiment:
    """One experiment directory. Writers: the daemon (events/tokens/snapshots/state) or the CLI (manual)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.meta_path = root / "experiment.json"
        self.events_path = root / "events.jsonl"
        self.manual_path = root / "manual.jsonl"
        self.tokens_path = root / "tokens.jsonl"
        self.snapshots_path = root / "snapshots.jsonl"
        self.state_path = root / "state.json"
        self.pid_path = root / "observer.pid"
        self.lock_path = root / "observer.lock"
        self.stop_path = root / "STOP"
        self._seen: set[str] | None = None
        self._seen_tokens: set[str] | None = None

    # -- identity
    @property
    def meta(self) -> dict:
        data = read_json(self.meta_path)
        return data if isinstance(data, dict) else {}

    @property
    def exp_id(self) -> str:
        return str(self.meta.get("id") or self.root.name)

    def exists(self) -> bool:
        return self.meta_path.is_file()

    # -- state
    def load_state(self) -> dict:
        data = read_json(self.state_path)
        return data if isinstance(data, dict) else {}

    def save_state(self, state: dict) -> None:
        atomic_write_json(self.state_path, state)

    # -- events
    def seen_ids(self) -> set[str]:
        if self._seen is None:
            self._seen = {str(r.get("id")) for r in iter_jsonl(self.events_path)}
        return self._seen

    def append_events(self, events: list[dict]) -> int:
        seen = self.seen_ids()
        fresh = []
        for ev in events:
            if ev["id"] in seen:
                continue
            seen.add(ev["id"])
            fresh.append(ev)
        if fresh:
            lead = ""
            with contextlib.suppress(OSError), self.events_path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                if fh.tell():
                    fh.seek(-1, os.SEEK_END)
                    lead = "" if fh.read(1) == b"\n" else "\n"  # never glue onto a torn last line
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(lead)
                fh.write("".join(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n" for e in fresh))
        return len(fresh)

    def append_tokens(self, rows: list[dict]) -> int:
        if self._seen_tokens is None:
            self._seen_tokens = {str(r.get("k")) for r in iter_jsonl(self.tokens_path)}
        fresh = [r for r in rows if r["k"] not in self._seen_tokens]
        self._seen_tokens.update(r["k"] for r in fresh)
        if fresh:
            with self.tokens_path.open("a", encoding="utf-8") as fh:
                fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in fresh))
        return len(fresh)

    def append_snapshot(self, snap: dict) -> None:
        snap = scrub(snap)
        with self.snapshots_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap, sort_keys=True) + "\n")

    def append_manual(self, rec: dict) -> None:
        with self.manual_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")

    def events(self) -> list[dict]:
        evs = list(iter_jsonl(self.events_path))
        evs.extend(r for r in iter_jsonl(self.manual_path) if r.get("schema") == SCHEMA)
        evs.sort(key=lambda e: (e.get("ts") or "", e.get("seq", 0), e.get("id") or ""))
        return evs

    def classifications(self) -> list[dict]:
        return [r for r in iter_jsonl(self.manual_path) if r.get("kind") == "classification"]


def make_event(
    exp: str,
    *,
    key: str,
    type: str,  # noqa: A002
    source: str,
    ts: float,
    goal: str = "",
    session: str = "",
    item: str = "",
    before: Any = None,
    after: Any = None,
    cause: list[str] | None = None,
    pr: str = "",
    sha: str = "",
    reason: str = "",
    ref: str = "",
    confidence: str = "fact",
    operator: str = "none",
    phase: str = "",
    data: dict | None = None,
) -> dict:
    """The common event format (see README, "Event format")."""
    ev = {
        "schema": SCHEMA,
        "id": digest(exp, key),
        "ts": utc_iso(ts),
        "t": round(ts, 3),
        "exp": exp,
        "goal": goal,
        "session": session,
        "item": item,
        "type": type,
        "source": source,
        "before": scrub(before),
        "after": scrub(after),
        "cause": cause or [],
        "pr": str(pr or ""),
        "sha": sha or "",
        "reason": redact(reason, 400) if reason else "",
        "ref": ref,
        "confidence": confidence if confidence in CONFIDENCE else "inferred",
        "operator": operator if operator in OPERATOR else "unknown",
        "phase": phase,
        "data": scrub(data or {}),
    }
    return ev


@contextlib.contextmanager
def single_instance(lock_path: Path) -> Iterator[bool]:
    """Non-blocking exclusive OS lock; yields False when another observer holds it."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    acquired = False
    try:
        if sys.platform == "win32":
            import msvcrt  # noqa: PLC0415

            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                acquired = True
            except OSError:
                acquired = False
        else:
            import fcntl  # noqa: PLC0415

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError:
                acquired = False
        yield acquired
    finally:
        if acquired and sys.platform == "win32":
            import msvcrt  # noqa: PLC0415

            with contextlib.suppress(OSError):
                os.lseek(fd, 0, 0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        os.close(fd)
