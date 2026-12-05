# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Held-path freeze guard (T-IGX-052-I, MEP-AF2 Appendix V6.3, FRZ-FRZ-10).

Compares the held paths of a checked commit with those of ``G2``, using committed trees only. All
data that may change after ``G2`` lives in the freeze record under ``docs/``. The guard writes no
file, never refreshes the pin and checks the form and existence of authority references only.

Exit codes: 0 allowed or inactive; 1 held change without a valid exception; 2 error (also a denied
record history); 3 rehearsal without a held change.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

_QUALIFICATION = "docs/project/maintainers/qualification"
RECORD_PATH = f"{_QUALIFICATION}/arch_freeze_program/held_path_freeze.v1.json"
LADDER_PATH = f"{_QUALIFICATION}/ARCH_FREEZE_SHA_LADDER.md"
SCHEMA_PATH = Path(__file__).with_name("held_path_freeze.v1.schema.json")

EXIT_ALLOWED = 0
EXIT_DENIED = 1
EXIT_ERROR = 2
EXIT_REHEARSAL_UNCHANGED = 3

_FILE_MODES = ("100644", "100755")
_PLAIN_MODE = "100644"
_DELETED = "deleted"
_REFERENCES = ("adr", "review", "approval", "recertification")
_FULL_SHA = re.compile(r"[0-9a-f]{40}")
_DECISIONS_DIRECTORY = "operator_decisions"


class GuardError(Exception):
    """The check cannot be carried out, or the freeze record is not acceptable."""


@dataclass(frozen=True)
class HeldSet:
    prefixes: tuple[str, ...]
    files: tuple[str, ...]

    def contains(self, path: str) -> bool:
        return path in self.files or path.startswith(self.prefixes)


@dataclass(frozen=True)
class Verdict:
    exit_code: int
    lines: tuple[str, ...]


@dataclass(frozen=True)
class _Entry:
    mode: str
    object_id: str


class _Git:
    def __init__(self, root: Path) -> None:
        self._root = root
        # Inherited GIT_* variables could redirect the repository; replace refs could rewrite history.
        self._env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        self._env["GIT_NO_REPLACE_OBJECTS"] = "1"

    def call(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(["git", "-C", str(self._root), *args], capture_output=True, env=self._env, check=False)

    def output(self, *args: str) -> bytes:
        done = self.call(*args)
        if done.returncode != 0:
            detail = done.stderr.decode("utf-8", "replace").strip()
            raise GuardError(f"git {args[0]} failed: {detail}")
        return done.stdout

    def commit(self, revision: str, label: str) -> str:
        done = self.call("rev-parse", "--verify", "--quiet", "--end-of-options", f"{revision}^{{commit}}")
        if done.returncode != 0:
            raise GuardError(f"{label} is not a known commit: {revision!r}")
        return done.stdout.decode("ascii").strip()

    def require_ancestor(self, revision: str, head: str, label: str) -> str:
        commit = self.commit(revision, label)
        done = self.call("merge-base", "--is-ancestor", commit, head)
        if done.returncode == 1:
            raise GuardError(f"{label} {revision} is not an ancestor of the checked head")
        if done.returncode != 0:
            raise GuardError(f"{label}: git merge-base failed")
        return commit

    def tree(self, commit: str, *paths: str) -> dict[str, _Entry]:
        raw = self.output("ls-tree", "-r", "-z", "--full-tree", commit, "--", *paths)
        entries: dict[str, _Entry] = {}
        for item in raw.split(b"\0"):
            if item:
                meta, _, name = item.partition(b"\t")
                mode, _, object_id = meta.decode("ascii").split(" ")
                entries[name.decode("utf-8", "surrogateescape")] = _Entry(mode, object_id)
        return entries

    def blob(self, object_id: str) -> str:
        return self.output("cat-file", "blob", object_id).decode("utf-8")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def _parse_json(text: str, label: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_unique_keys)
    except ValueError as error:
        raise GuardError(f"{label} is not valid JSON: {error}") from error


def _validate_record(record: Any) -> dict[str, Any]:
    try:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
    except Exception as error:
        raise GuardError(f"record schema is missing or malformed: {error}") from error
    problems = sorted(Draft202012Validator(schema).iter_errors(record), key=lambda item: list(map(str, item.path)))
    if problems:
        where = "/".join(map(str, problems[0].path)) or "<record>"
        raise GuardError(f"freeze record is malformed at {where}: {problems[0].message}")
    seen: set[str] = set()
    for exception in record["exceptions"]:
        if exception["id"] in seen:
            raise GuardError(f"freeze record is malformed: duplicate exception id {exception['id']}")
        seen.add(exception["id"])
        paths = [item["path"] for item in exception["paths"]]
        if len(set(paths)) != len(paths):
            raise GuardError(f"freeze record is malformed: {exception['id']} lists a path twice")
    return record


def _committed_record(git: _Git, head: str) -> dict[str, Any]:
    entry = git.tree(head, RECORD_PATH).get(RECORD_PATH)
    if entry is None or entry.mode not in _FILE_MODES:
        raise GuardError(f"freeze record is missing at the checked head: {RECORD_PATH}")
    return _validate_record(_parse_json(git.blob(entry.object_id), "freeze record"))


def _record_at(git: _Git, commit: str) -> dict[str, Any] | None:
    entry = git.tree(commit, RECORD_PATH).get(RECORD_PATH)
    if entry is None:
        return None
    record = _parse_json(git.blob(entry.object_id), f"freeze record at {commit}")
    if not isinstance(record, dict) or not isinstance(record.get("history"), list):
        raise GuardError(f"freeze record at {commit} is malformed")
    return record


def _check_tampering(git: _Git, head: str) -> None:
    """Deny a deactivation, a rewritten history and a re-pin without a new entry (form only)."""
    raw = git.output("rev-list", "--full-history", "--parents", head, "--", RECORD_PATH)
    cache: dict[str, dict[str, Any] | None] = {}

    def at(commit: str) -> dict[str, Any] | None:
        if commit not in cache:
            cache[commit] = _record_at(git, commit)
        return cache[commit]

    for line in raw.decode("ascii").splitlines():
        commit, *parents = line.split()
        current = at(commit)
        for parent in parents:
            previous = at(parent)
            if previous is None or previous.get("status") != "ACTIVE":
                continue
            if current is None or current.get("status") != "ACTIVE":
                raise GuardError(f"record tamper: the active freeze record is deactivated in {commit}")
            kept = len(previous["history"])
            if current["history"][:kept] != previous["history"]:
                raise GuardError(f"record tamper: an activation history entry is removed or changed in {commit}")
            if current.get("g2_sha") != previous.get("g2_sha") and len(current["history"]) == kept:
                raise GuardError(f"record tamper: g2_sha changes without a new history entry in {commit}")


def _check_history_entries(git: _Git, head: str, record: dict[str, Any]) -> None:
    if record["status"] != "ACTIVE":
        return
    if not record["history"]:
        raise GuardError("an active freeze record needs an activation history entry")
    paths = [entry["operator_decision"] for entry in record["history"]]
    present = git.tree(head, *(f":(literal){path}" for path in paths))
    for path in paths:
        entry = present.get(path)
        if _DECISIONS_DIRECTORY not in path.split("/")[:-1] or entry is None or entry.mode not in _FILE_MODES:
            raise GuardError(f"operator_decision does not name a file under {_DECISIONS_DIRECTORY}/: {path}")


def _check_ladder(git: _Git, head: str, g2: str) -> None:
    entry = git.tree(head, LADDER_PATH).get(LADDER_PATH)
    if entry is None:
        raise GuardError(f"SHA ladder is missing at the checked head: {LADDER_PATH}")
    rows = [[cell.strip() for cell in line.split("|")] for line in git.blob(entry.object_id).splitlines()]
    values = [row[2].strip("`* ") for row in rows if len(row) > 3 and row[1] == "G2"]
    if values != [g2]:
        raise GuardError(f"SHA ladder G2 row does not equal the record g2_sha: ladder {values}, record {g2}")


def _is_covered(
    path: str,
    base: _Entry | None,
    now: _Entry | None,
    governing: dict[str, Any] | None,
    head_tree: dict[str, _Entry],
) -> bool:
    if governing is None:
        return False
    for name in _REFERENCES:
        reference = head_tree.get(governing[name])
        if reference is None or reference.mode not in _FILE_MODES:
            return False
    if now is not None and now.mode != (base.mode if base is not None else _PLAIN_MODE):
        return False
    expected = next(item["result"] for item in governing["paths"] if item["path"] == path)
    return expected == (now.object_id if now is not None else _DELETED)


def _evaluate(repo_root: Path, revision: str, held: HeldSet, rehearsal: Path | None) -> Verdict:
    if not held.prefixes and not held.files:
        raise GuardError("the held-path set is empty")
    git = _Git(repo_root)
    if git.output("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise GuardError("the repository history is shallow")
    head = git.commit(revision, "head")
    if rehearsal is None:
        record = _committed_record(git, head)
        _check_tampering(git, head)
        _check_history_entries(git, head, record)
    else:
        record = _validate_record(_parse_json(rehearsal.read_text(encoding="utf-8"), "rehearsal record"))

    if record["status"] == "INACTIVE":
        if rehearsal is not None:
            raise GuardError("a rehearsal needs an ACTIVE record")
        return Verdict(EXIT_ALLOWED, ("INACTIVE: the held-path freeze is not active; nothing is compared",))

    g2 = record["g2_sha"]
    base_commit = git.require_ancestor(g2, head, "g2_sha")
    if rehearsal is None:
        _check_ladder(git, head, g2)

    exceptions: list[dict[str, Any]] = []
    if record["phase"] == "POST_FREEZE":
        exceptions = record["exceptions"]
        for exception in exceptions:
            git.require_ancestor(exception["base_sha"], head, f"{exception['id']} base_sha")
    # The last record that lists a path governs it.
    governing = {item["path"]: exception for exception in exceptions for item in exception["paths"]}

    head_tree = git.tree(head)
    base = {path: entry for path, entry in git.tree(base_commit).items() if held.contains(path)}
    current = {path: entry for path, entry in head_tree.items() if held.contains(path)}
    if not base and not current:
        raise GuardError("the held-path set matches no file at g2_sha or at the checked head")
    changed = sorted(path for path in base.keys() | current.keys() if base.get(path) != current.get(path))

    lines: list[str] = []
    denied = 0
    for path in changed:
        exception = governing.get(path)
        if _is_covered(path, base.get(path), current.get(path), exception, head_tree):
            lines.append(f"COVERED {exception['id']}: {path}")
        else:
            denied += 1
            lines.append(f"DENIED: {path}")
    lines.append(
        f"{record['phase']}: {len(changed)} held path(s) changed since {g2}, {denied} without a valid exception"
    )

    if rehearsal is not None:
        code = EXIT_DENIED if changed else EXIT_REHEARSAL_UNCHANGED
        return Verdict(code, ("REHEARSAL: ladder and history checks skipped; this result allows nothing", *lines))
    return Verdict(EXIT_DENIED if denied else EXIT_ALLOWED, tuple(lines))


def check_held_path_freeze(repo_root: Path, head: str, held: HeldSet, rehearsal_record: Path | None = None) -> Verdict:
    """Check ``head`` of the repository at ``repo_root`` against the freeze record. Writes nothing."""
    try:
        return _evaluate(repo_root, head, held, rehearsal_record)
    except (GuardError, OSError, UnicodeError) as error:
        return Verdict(EXIT_ERROR, (f"ERROR: {error}",))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Held-path freeze guard.")
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--head", required=True)
    parser.add_argument("--rehearsal-record", type=Path)
    args = parser.parse_args(argv)
    try:
        from scripts.governance.held_paths import HELD_FILES, HELD_PREFIXES
    except ImportError as error:
        print(f"ERROR: the held-path set is missing: {error}")
        return EXIT_ERROR
    verdict = check_held_path_freeze(
        args.repo_root, args.head, HeldSet(HELD_PREFIXES, HELD_FILES), args.rehearsal_record
    )
    for line in verdict.lines:
        print(line.encode("utf-8", "backslashreplace").decode("ascii", "backslashreplace"))
    return verdict.exit_code


if __name__ == "__main__":
    sys.exit(main())
