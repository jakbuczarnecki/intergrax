#!/usr/bin/env python3
"""Canonical git worktree paths for Intergrax agents (see agent-env/skills/igx-worktree)."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

_SLUG_RE = re.compile(r"^[a-z0-9-]{1,24}$")


def git_toplevel(start: Path) -> Path | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    line = out.stdout.strip()
    return Path(line) if line else None


def wt_base(main_root: Path) -> Path:
    return main_root.parent / "_wt" / main_root.name


def worktree_destination(main_root: Path, slug: str) -> Path:
    if not _SLUG_RE.fullmatch(slug):
        raise ValueError(f"Invalid worktree slug {slug!r}; use lowercase [a-z0-9-], max 24 chars.")
    return wt_base(main_root) / slug


def validate_worktree_destination(path: Path, main_root: Path) -> str | None:
    """Return a denial reason when *path* is not an allowed worktree location."""
    try:
        resolved = path.expanduser().resolve()
    except OSError as exc:
        return f"Worktree path not resolved: {exc}"
    main = main_root.resolve()
    try:
        resolved.relative_to(main)
        return (
            "Git worktree must not live inside the repository checkout "
            f"({main}). Session logs belong under .tmp/session/<task>/ only. "
            f"Use {wt_base(main)}/<slug> per /igx-worktree."
        )
    except ValueError:
        pass
    expected_base = wt_base(main).resolve()
    try:
        resolved.relative_to(expected_base)
    except ValueError:
        return (
            f"Git worktree must be under {expected_base}/<slug>. "
            "Run: uv run python scripts/cursor/igx_worktree_layout.py suggest-add --slug <slug> ..."
        )
    return None


_WORKTREE_ADD = re.compile(
    r"""\b(?i:git(?:\.exe|\.cmd)?)(?:\s+-[^\s]+(?:\s+(?:"[^"]*"|'[^']*'|[^\s]+))?)*\s+"""
    r"""worktree\s+add\b""",
)

_PATH_AFTER_ADD = re.compile(
    r"""([A-Za-z]:[\\/][^\s;&|"'`]+|/[^\s;&|"'`]+)""",
)


def paths_in_worktree_add_commands(cmd: str) -> list[str]:
    """Extract destination paths from ``git worktree add`` segments."""
    paths: list[str] = []
    for segment in re.split(r"[;&|\n]", cmd):
        if not _WORKTREE_ADD.search(segment):
            continue
        after = segment[_WORKTREE_ADD.search(segment).end() :]  # type: ignore[union-attr]
        tokens = re.findall(r"""[^\s]+""", after)
        skip_next = False
        for tok in tokens:
            if skip_next:
                skip_next = False
                continue
            low = tok.lower().strip("\"'")
            if low in {"-b", "--detach", "-f", "--force", "--lock", "--orphan"}:
                if low == "-b":
                    skip_next = True
                continue
            if low.startswith("-"):
                continue
            cleaned = tok.strip("\"'")
            if _PATH_AFTER_ADD.fullmatch(cleaned) or ":" in cleaned or cleaned.startswith(("/", ".", "\\")):
                paths.append(cleaned)
                break
    return paths


def worktree_add_denial(cmd: str, cwd: Path) -> str | None:
    paths = paths_in_worktree_add_commands(cmd)
    if not paths:
        return None
    root = git_toplevel(cwd)
    if root is None:
        return "Cannot resolve repository root for worktree guard; run from the main checkout."
    for raw in paths:
        reason = validate_worktree_destination(Path(raw), root)
        if reason:
            return reason
    return None


def cmd_resolve_path(args: argparse.Namespace) -> int:
    root = git_toplevel(Path.cwd())
    if root is None:
        print("ERROR: not inside a git repository", file=sys.stderr)
        return 1
    print(worktree_destination(root, args.slug))
    return 0


def cmd_suggest_add(args: argparse.Namespace) -> int:
    root = git_toplevel(Path.cwd())
    if root is None:
        print("ERROR: not inside a git repository", file=sys.stderr)
        return 1
    dest = worktree_destination(root, args.slug)
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts = ["git", "-C", str(root), "worktree", "add"]
    if args.detach:
        parts.append("--detach")
    if args.branch:
        parts.extend(["-b", args.branch])
    parts.extend([str(dest), args.ref])
    print(" ".join(parts))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Intergrax canonical worktree layout")
    sub = parser.add_subparsers(dest="command", required=True)
    p_res = sub.add_parser("resolve-path", help="Print absolute worktree path for slug")
    p_res.add_argument("--slug", required=True)
    p_res.set_defaults(func=cmd_resolve_path)
    p_add = sub.add_parser("suggest-add", help="Print guarded git worktree add command")
    p_add.add_argument("--slug", required=True)
    p_add.add_argument("--ref", required=True, help="Branch name or commit SHA")
    p_add.add_argument("--detach", action="store_true")
    p_add.add_argument("--branch", help="With -b: new branch name")
    p_add.set_defaults(func=cmd_suggest_add)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
