# © Artur Czarnecki. All rights reserved.
"""Merge the token-economy profile into a local ``.claude/settings.local.json`` (T-IGX-103-A).

For Claude Desktop sessions, which cannot take launcher flags. Additive and reversible:

* a timestamped backup is written next to the file before any change;
* existing keys, permissions and hooks are never overwritten or removed: env keys already set are
  kept, and a hook command is appended only when the same command is not already present;
* ``--rollback`` restores the newest backup; ``--check`` reports what would change and writes
  nothing.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROFILE = Path(__file__).resolve().parent / "profiles" / "token-economy.settings.json"
BACKUP_SUFFIX = ".token-economy-backup-"
ABSENT_MARKER = "-absent"  # backup name when no file existed; rollback then removes the file


def merge(local: dict[str, Any], profile: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return the merged settings and a list of the additions made."""
    merged = json.loads(json.dumps(local))
    added: list[str] = []
    env = merged.setdefault("env", {})
    for key, value in profile.get("env", {}).items():
        if key not in env:
            env[key] = value
            added.append(f"env.{key}")
    hooks = merged.setdefault("hooks", {})
    for event, groups in profile.get("hooks", {}).items():
        present = {h.get("command") for g in hooks.get(event, []) for h in g.get("hooks", []) if isinstance(h, dict)}
        for group in groups:
            fresh = [h for h in group.get("hooks", []) if h.get("command") not in present]
            if fresh:
                hooks.setdefault(event, []).append({**group, "hooks": fresh})
                added.append(f"hooks.{event}")
    if not env:
        merged.pop("env")
    if not hooks:
        merged.pop("hooks")
    return merged, added


def backups(target: Path) -> list[Path]:
    return sorted(target.parent.glob(target.name + BACKUP_SUFFIX + "*"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="path to .claude/settings.local.json")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args(argv)
    target: Path = args.target
    if args.rollback:
        found = backups(target)
        if not found:
            print("no backup found", file=sys.stderr)
            return 1
        newest = found[-1]
        if newest.name.endswith(ABSENT_MARKER):
            target.unlink(missing_ok=True)
            newest.unlink()
            print("removed (no file before the first apply)")
            return 0
        shutil.copy2(newest, target)
        print(f"restored {newest.name}")
        return 0
    local = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    merged, added = merge(local, profile)
    print("additions: " + (", ".join(added) if added else "none"))
    if args.check or not added:
        return 0
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        shutil.copy2(target, target.with_name(target.name + BACKUP_SUFFIX + stamp))
    else:
        marker = target.with_name(target.name + BACKUP_SUFFIX + stamp + ABSENT_MARKER)
        marker.write_text("{}\n", encoding="utf-8")
    target.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
