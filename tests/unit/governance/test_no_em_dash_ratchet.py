"""Ratchet for the core rule `Plain hyphen`: the em dash (U+2014) may only disappear.

Every tracked file is compared with `fixtures/no_em_dash_baseline.tsv` (`count<TAB>path`).
A file missing from the baseline must contain no em dash; a listed file must not contain
more than its recorded count. The baseline holds the legacy occurrences that were present
when the rule was introduced (frozen code, sealed qualification records) and only shrinks.

Tighten the baseline after a cleanup:
    uv run python tests/unit/governance/test_no_em_dash_ratchet.py --write
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
_BASELINE = Path(__file__).resolve().parent / "fixtures" / "no_em_dash_baseline.tsv"
_EM_DASH = b"\xe2\x80\x94"
_GITLINK_MODE = 0o160000
_SYMLINK_MODE = 0o120000


def _index_path(repo: Path) -> Path | None:
    dot_git = repo / ".git"
    if dot_git.is_dir():
        return dot_git / "index"
    if dot_git.is_file():
        head = dot_git.read_text(encoding="utf-8").strip()
        if head.startswith("gitdir:"):
            git_dir = Path(head.split(":", 1)[1].strip())
            return (git_dir if git_dir.is_absolute() else repo / git_dir) / "index"
    return None


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    byte = data[pos]
    pos += 1
    value = byte & 0x7F
    while byte & 0x80:
        byte = data[pos]
        pos += 1
        value = ((value + 1) << 7) | (byte & 0x7F)
    return value, pos


def tracked_files(repo: Path = _REPO) -> list[str]:
    """Paths of regular tracked files, read from the git index (no subprocess)."""
    index = _index_path(repo)
    if index is None or not index.is_file():
        raise FileNotFoundError("git index not found")
    data = index.read_bytes()
    signature, version, count = struct.unpack(">4sII", data[:12])
    if signature != b"DIRC" or version not in (2, 3, 4):
        raise ValueError(f"unsupported git index: {signature!r} v{version}")
    paths: list[str] = []
    pos = 12
    previous = b""
    for _ in range(count):
        start = pos
        mode = struct.unpack(">I", data[pos + 24 : pos + 28])[0]
        flags = struct.unpack(">H", data[pos + 60 : pos + 62])[0]
        pos += 62
        if version >= 3 and flags & 0x4000:
            pos += 2
        if version == 4:
            strip, pos = _read_varint(data, pos)
            end = data.index(b"\x00", pos)
            name = previous[: len(previous) - strip] + data[pos:end]
            pos = end + 1
        else:
            end = data.index(b"\x00", pos)
            name = data[pos:end]
            pos = start + ((end - start + 8) // 8) * 8
        previous = name
        if mode & 0o170000 in (_GITLINK_MODE, _SYMLINK_MODE):
            continue
        paths.append(name.decode("utf-8", "surrogateescape"))
    return sorted(set(paths))


def count_occurrences(repo: Path = _REPO) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rel in tracked_files(repo):
        try:
            found = (repo / rel).read_bytes().count(_EM_DASH)
        except OSError:
            continue
        if found:
            counts[rel] = found
    return counts


def load_baseline(path: Path = _BASELINE) -> dict[str, int]:
    baseline: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        count, rel = line.split("\t", 1)
        baseline[rel] = int(count)
    return baseline


def violations(counts: dict[str, int], baseline: dict[str, int]) -> list[str]:
    return [
        f"{rel}: {found} (allowed {baseline.get(rel, 0)})"
        for rel, found in sorted(counts.items())
        if found > baseline.get(rel, 0)
    ]


def test_em_dash_never_grows() -> None:
    try:
        counts = count_occurrences()
    except FileNotFoundError:
        pytest.skip("not a git checkout")
    found = violations(counts, load_baseline())
    assert not found, (
        "em dash (U+2014) is forbidden, use '-' (core rule 'Plain hyphen'); "
        f"{len(found)} file(s) gained it: " + "; ".join(found[:15])
    )


def test_violations_reports_new_and_grown_files_only() -> None:
    baseline = {"legacy.md": 2}
    counts = {"legacy.md": 2, "shrunk.md": 0, "grown.md": 1}
    assert violations(counts, baseline) == ["grown.md: 1 (allowed 0)"]
    assert violations({"legacy.md": 3}, baseline) == ["legacy.md: 3 (allowed 2)"]
    assert violations({"legacy.md": 1}, baseline) == []


def test_this_guard_is_clean() -> None:
    assert _EM_DASH not in Path(__file__).read_bytes()


def _write_baseline() -> int:
    counts = count_occurrences()
    lines = [f"{found}\t{rel}" for rel, found in sorted(counts.items())]
    _BASELINE.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"baseline: {len(lines)} files, {sum(counts.values())} occurrences")
    return 0


if __name__ == "__main__":
    sys.exit(_write_baseline() if "--write" in sys.argv[1:] else 0)
