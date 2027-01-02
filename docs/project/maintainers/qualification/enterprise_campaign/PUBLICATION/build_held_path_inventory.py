# © Artur Czarnecki. All rights reserved.
"""Build the held-path inventory and the draft exception records of the EC publication package.

Read-only on the repository: it runs ``git`` queries and writes two JSON files next to itself.
The drafts are not wired to the held-path guard and allow nothing.

Usage (repository root)::

    python <this file> --head <sha>          write the two files
    python <this file> --head <sha> --check  exit 1 when the committed files differ
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[5]
sys.path.insert(0, str(REPO_ROOT))

from scripts.governance.held_paths import is_held  # noqa: E402

FREEZE_RECORD = "docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json"
INPUT_NAME = "CLASSIFICATION_INPUT.json"
INVENTORY_NAME = "HELD_PATH_INVENTORY.json"
EXCEPTIONS_NAME = "HELD_PATH_EXCEPTIONS_DRAFT.json"
STATUS_NAMES = {"A": "added", "M": "modified", "D": "deleted", "T": "modified"}


class InventoryError(Exception):
    """The inventory cannot be built from the given revision and classification."""


def _git(*args: str) -> str:
    completed = subprocess.run(
        ["git", "-c", "core.quotepath=off", *args],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise InventoryError(f"git {' '.join(args)}: {completed.stderr.strip()}")
    return completed.stdout


def _held_changes(base: str, head: str) -> dict[str, dict[str, str]]:
    raw = _git("diff", "--raw", "--no-renames", "--no-abbrev", "-z", base, head)
    fields = raw.split("\0")
    changes: dict[str, dict[str, str]] = {}
    for meta, path in zip(fields[0::2], fields[1::2]):
        if not is_held(path):
            continue
        old_mode, new_mode, _old_blob, new_blob, letter = meta.lstrip(":").split(" ")
        deleted = letter == "D"
        changes[path] = {
            "status": STATUS_NAMES[letter],
            "result": "deleted" if deleted else new_blob,
            "mode": "deleted" if deleted else new_mode,
            "base_mode": "absent" if letter == "A" else old_mode,
        }
    return changes


def _commits_by_path(base: str, development: str, head: str) -> dict[str, list[str]]:
    log = _git(
        "log",
        "--diff-merges=dense-combined",
        "--no-renames",
        "--name-only",
        "--format=@%H",
        head,
        f"^{base}",
        f"^{development}",
    )
    commits: dict[str, list[str]] = {}
    current = ""
    for line in log.splitlines():
        if line.startswith("@"):
            current = line[1:]
        elif line:
            commits.setdefault(line, []).append(current)
    return commits


def _classification(entry: Any, groups: dict[str, Any], path: str) -> dict[str, str]:
    group = entry["group"]
    if group not in groups or entry["class"] != groups[group]["change_class"]:
        raise InventoryError(f"{path}: group or class does not match the group table")
    if entry["class"] not in {"A", "B", "C"} or not entry["reason"].strip():
        raise InventoryError(f"{path}: class must be A, B or C with a reason")
    return {"group": group, "class": entry["class"], "reason": entry["reason"]}


def build(head_rev: str) -> dict[str, Any]:
    """Return the content of both generated files, keyed by file name."""
    head = _git("rev-parse", "--verify", f"{head_rev}^{{commit}}").strip()
    freeze = json.loads(_git("show", f"{head}:{FREEZE_RECORD}"))
    base = freeze["g2_sha"]
    source = json.loads((PACKAGE_DIR / INPUT_NAME).read_text(encoding="utf-8"))
    development = source["development_sha"]
    groups, classified = source["groups"], source["paths"]

    changes = _held_changes(base, head)
    unclassified = sorted(set(changes) - set(classified))
    stale = sorted(set(classified) - set(changes))
    if unclassified or stale:
        raise InventoryError(f"unclassified: {unclassified}; classified but unchanged: {stale}")

    merge_base = _git("merge-base", head, development).strip()
    on_development = sorted(_held_changes(base, development))
    commits = _commits_by_path(base, development, head)

    entries = []
    for path in sorted(changes):
        if not commits.get(path):
            raise InventoryError(f"{path}: no EC commit found")
        entries.append(
            {
                "path": path,
                **changes[path],
                **_classification(classified[path], groups, path),
                "ec_commits": commits[path],
            }
        )

    inventory = {
        "draft": True,
        "g2_sha": base,
        "head_sha": head,
        "development_sha": development,
        "merge_base_sha": merge_base,
        "freeze_phase_at_head": freeze["phase"],
        "held_paths_different_on_development": on_development,
        "counts": {
            "total": len(entries),
            "by_class": _count(entries, "class"),
            "by_group": _count(entries, "group"),
            "by_status": _count(entries, "status"),
            "mode_changes": sum(1 for e in entries if e["base_mode"] not in ("absent", e["mode"])),
        },
        "entries": entries,
    }
    records = []
    # HPX-0001 is taken on development (Adaptive Harness); records are append-only.
    for number, group in enumerate(sorted(groups), start=2):
        members = [e for e in entries if e["group"] == group]
        if not members:
            raise InventoryError(f"{group}: group without a changed path")
        records.append(
            {
                "id": f"HPX-{number:04d}",
                "paths": [{"path": e["path"], "result": e["result"]} for e in members],
                "change_class": groups[group]["change_class"],
                "base_sha": base,
            }
        )
    return {INVENTORY_NAME: inventory, EXCEPTIONS_NAME: {"exceptions": records}}


def _count(entries: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry[key]] = counts.get(entry[key], 0) + 1
    return dict(sorted(counts.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EC held-path publication inventory (draft).")
    parser.add_argument("--head", required=True, help="revision to inventory")
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    args = parser.parse_args(argv)
    try:
        documents = build(args.head)
    except (InventoryError, KeyError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    stale = []
    for name, document in documents.items():
        text = json.dumps(document, indent=2) + "\n"
        target = PACKAGE_DIR / name
        if not args.check:
            target.write_text(text, encoding="utf-8", newline="\n")
        elif not target.is_file() or target.read_text(encoding="utf-8") != text:
            stale.append(name)
    if stale:
        print(f"STALE: {stale}")
        return 1
    print(json.dumps(documents[INVENTORY_NAME]["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
