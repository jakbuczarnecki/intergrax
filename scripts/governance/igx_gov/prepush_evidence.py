# © Artur Czarnecki. All rights reserved.

"""Machine-local pytest evidence for ``igx_gov prepush``: reuse an identical passing run instead of repeating it.

Records live under ``<git-common-dir>/igx-test-evidence/`` (never committed) and are written only by the prepush
pytest launcher from its own JUnit output. The fingerprint and the JUnit parser are the ones of
``scripts.hooks.igx_goal`` (no second model). A record is reused only when every fingerprint field and the exact
selectors match, the worktree was clean, at least one case ran and every case passed. Anything unknown, corrupt or
unreadable means: run.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path

from scripts.hooks import igx_goal

STORE_NAME = "igx-test-evidence"
MAX_RECORDS = 24  # oldest beyond this are pruned
SCHEMA = 1
MODE_ENV = "IGX_PREPUSH_EVIDENCE"  # set by prepush for the smoke profile only: "reuse" or "record"
NO_REUSE_ENV = "IGX_PREPUSH_NO_REUSE"


def store_dir(root: Path) -> Path:
    return igx_goal.common_dir(root) / STORE_NAME


def reuse_refusal(env: Mapping[str, str], no_reuse: bool) -> str | None:
    """Why this run may not reuse evidence (``None`` = reuse allowed). CI always runs fresh."""
    if env.get("CI"):
        return "CI always runs fresh"
    if no_reuse:
        return "--no-reuse"
    return None


def run_options(profile: str, pytest_args: list[str]) -> str:
    return f"profile={profile} " + " ".join(pytest_args)


def _valid(rec: object) -> bool:
    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
        return False
    fp, cases, selectors = rec.get("fp"), rec.get("cases"), rec.get("selectors")
    return (
        isinstance(rec.get("id"), str)
        and isinstance(fp, dict)
        and isinstance(cases, dict)
        and isinstance(selectors, list)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in cases.items())
    )


def load_records(store: Path) -> list[dict]:
    """Valid records, newest first. A corrupt file is skipped (never reused); an unreadable store gives none."""
    try:
        files = sorted(store.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    out: list[dict] = []
    for path in files:
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if _valid(rec):
            out.append(rec)
    return out


def _complete(fp: dict) -> bool:
    return (
        bool(fp.get("clean"))
        and fp.get("options") is not None
        and all(v not in ("", None) for k, v in fp.items() if k not in ("env", "options"))
    )


def decide(store: Path, fp: dict, selectors: list[str], extra_args: list[str]) -> tuple[str, dict | None]:
    """``("reuse", record)`` or ``("run", None)``.

    ``extra_args`` are the caller's own pytest arguments: a filter among them (-k/-m/--deselect/...) never proves
    anything. The launcher's fixed ``-m`` marker is part of the options string and so of the exact identity.
    """
    wanted = sorted(igx_goal._path_norm(s) for s in selectors)  # noqa: SLF001
    if not _complete(fp) or not wanted or igx_goal._FILTER_OPTS.search(" " + " ".join(extra_args)):  # noqa: SLF001
        return "run", None
    for rec in load_records(store):
        old = rec["fp"]
        if (
            _complete(old)
            and all(old.get(k) == fp.get(k) for k in set(old) | set(fp))
            and sorted(rec["selectors"]) == wanted
            and rec["cases"]
            and all(o == "passed" for o in rec["cases"].values())
        ):
            return "reuse", rec
    return "run", None


def record(store: Path, fp: dict, selectors: list[str], junit: Path) -> str | None:
    """Store a fully passing run from its own JUnit file; returns the record id, else ``None`` (nothing stored)."""
    try:
        cases = igx_goal.parse_junit(junit)
    except Exception:  # noqa: BLE001 - unreadable report: no evidence
        return None
    if not cases or not _complete(fp) or any(o != "passed" for o in cases.values()):
        return None
    rid = hashlib.sha256(json.dumps([fp, time.time_ns()], sort_keys=True).encode()).hexdigest()[:12]
    rec = {
        "schema": SCHEMA,
        "id": rid,
        "fp": fp,
        "selectors": sorted(igx_goal._path_norm(s) for s in selectors),  # noqa: SLF001
        "cases": cases,
    }
    try:
        store.mkdir(parents=True, exist_ok=True)
        tmp = store / f"{rid}.tmp"
        tmp.write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
        os.replace(tmp, store / f"{rid}.json")
        prune(store)
    except OSError:
        return None
    return rid


def prune(store: Path, cap: int | None = None) -> None:
    try:
        files = sorted(store.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in files[MAX_RECORDS if cap is None else cap :]:
            path.unlink(missing_ok=True)
    except OSError:
        return
