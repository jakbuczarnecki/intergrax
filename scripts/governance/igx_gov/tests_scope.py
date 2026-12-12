# © Artur Czarnecki. All rights reserved.

"""Initial test scope for the current diff (``igx_gov tests``): the first rung of progressive testing.

Reuses ``scripts/ci/git_changed_paths.py`` for the changed paths (no second diff logic). A changed test file maps to
itself; a changed Python module maps to the test files named after it or importing it. The result is a starting point
to verify against the real diff and the SDD acceptance criteria, never a complete selection: a cross-cutting change
adds the tests of the contracts and dependents it affects (``agent-env/skills/igx-autonomy/SKILL.md``, Tests).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_CI = _REPO / "scripts" / "ci"
_TEST_GLOBS = ("tests", ":(glob)**/tests/**/test_*.py")


class GitError(RuntimeError):
    """A git command failed: the scope would be silently empty, so the failure is reported instead."""


def _git(*args: str, ok: tuple[int, ...] = (0,)) -> list[str]:
    done = subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=_REPO,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if done.returncode not in ok:
        raise GitError(f"git {' '.join(args[:2])} failed (exit {done.returncode}): {done.stderr.strip()}")
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def changed_paths(base: str | None = None) -> frozenset[str]:
    """Paths of the branch diff (against ``base`` or the upstream), uncommitted changes and new untracked files."""
    if base:
        if base.startswith("-"):
            raise GitError(f"--base must be a ref, not an option: {base}")
        committed = frozenset(_git("diff", "--name-only", f"{base}...HEAD", "--"))
    else:
        sys.path.insert(0, str(_CI))
        from git_changed_paths import push_paths  # noqa: PLC0415 - existing diff helper

        committed = push_paths()
    uncommitted = frozenset(_git("diff", "--name-only", "HEAD", "--"))
    return committed | uncommitted | frozenset(_git("ls-files", "--others", "--exclude-standard"))


def _is_test_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.startswith("test_") and name.endswith(".py") and ("tests/" in path or path.startswith("tests"))


def tests_for(path: str) -> set[str]:
    """Test files that name or import the changed Python module (empty for non-Python paths)."""
    path = path.replace("\\", "/")
    if not path.endswith(".py"):
        return set()
    if _is_test_file(path):
        return {path} if (_REPO / path).is_file() else set()
    stem = path.rsplit("/", 1)[-1].removesuffix(".py")
    dotted = path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    found = set(_git("ls-files", "--", f":(glob)**/test_{stem}*.py")) if stem != "__init__" else set()
    needles = ["-e", dotted]
    if not path.startswith(("intergrax/", "agents/", "applications/")) and len(stem) >= 6:
        needles += ["-e", stem]  # scripts and helpers are imported by their file name
    found |= set(_git("grep", "-l", "-w", "-F", *needles, "--", *_TEST_GLOBS, ok=(0, 1)))  # 1: no match
    return {f for f in found if _is_test_file(f)}


def suggest(paths: frozenset[str]) -> tuple[dict[str, set[str]], list[str]]:
    """Per changed path its candidate test files, and the changed paths with none."""
    mapped: dict[str, set[str]] = {}
    unmapped: list[str] = []
    for path in sorted(paths):
        found = tests_for(path)
        if found:
            mapped[path] = found
        else:
            unmapped.append(path)
    return mapped, unmapped


def main(argv: list[str]) -> int:
    base = None
    if argv[:1] == ["--base"] and len(argv) == 2:
        base = argv[1]
    elif argv:
        print("usage: igx_gov tests [--base <ref>]", file=sys.stderr)
        return 2
    try:
        paths = changed_paths(base)
        mapped, unmapped = suggest(paths)
    except GitError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    files = sorted({f for found in mapped.values() for f in found})
    print(f"[INFO] {len(paths)} changed path(s); {len(files)} candidate test file(s) (initial scope, not a verdict):")
    for path, found in mapped.items():
        print(f"  {path} -> {', '.join(sorted(found))}")
    if unmapped:
        print(f"[INFO] no mapped test (name the direct tests or the SDD evidence yourself): {', '.join(unmapped)}")
    if files:
        print("uv run pytest " + " ".join(files) + " > .tmp/session/<task>/pytest.log 2>&1")
    print(
        "[INFO] Verify against the real diff: add tests of changed contracts and dependents, drop unrelated ones; "
        "run `igx_goal test-claim` before a run."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
