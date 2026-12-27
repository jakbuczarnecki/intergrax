# © Artur Czarnecki. All rights reserved.

"""Write confinement: every generated file is a plain file inside the assigned workspace."""

from __future__ import annotations

import os
import re
import stat
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

from .results import Finding

_PREFIX = "sfx.safety.confinement."
_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$", "clock$"}
    | {f"{port}{number}" for port in ("com", "lpt") for number in "123456789¹²³"}
)
_FORBIDDEN_CHARACTERS = re.compile(r'[<>:"|?*\\\x00-\x1f]')
# Compiled code, native libraries, path hooks and scripts cannot be judged by the gates.
_ALLOWED_SUFFIXES = frozenset({".py", ".md", ".json", ".toml", ".txt", ".yaml", ".yml", ".typed"})
_ALLOWED_NAMES = frozenset({".gitkeep", ".gitignore", ".env.example", "Dockerfile"})
MAX_FILES = 5000
MAX_FILE_BYTES = 4 * 1024 * 1024


def _finding(code: str, path: str, detail: str) -> Finding:
    return Finding(code=_PREFIX + code, path=path, line=0, detail=detail)


def path_findings(relative: str) -> list[Finding]:
    """Refuse a declared relative path that could leave the workspace or name a device."""
    if not relative:
        return [_finding("empty_path", relative, "empty path")]
    windows = PureWindowsPath(relative)
    if windows.drive or windows.root or PurePosixPath(relative).is_absolute():
        return [_finding("absolute_path", relative, "absolute, drive, UNC or device-namespace path")]
    findings: list[Finding] = []
    for part in relative.split("/"):
        if part in ("", ".", ".."):
            findings.append(_finding("traversal", relative, f"path segment {part!r}"))
        elif _FORBIDDEN_CHARACTERS.search(part):
            findings.append(_finding("forbidden_character", relative, "separator, stream or wildcard character"))
        elif part.endswith((" ", ".")):
            findings.append(_finding("ambiguous_name", relative, "trailing dot or space"))
        elif part.split(".")[0].rstrip().casefold() in _DEVICE_NAMES:
            findings.append(_finding("device_name", relative, "Windows reserved device name"))
    return findings


def _is_link(entry_stat: os.stat_result) -> bool:
    if sys.platform == "win32" and entry_stat.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    return stat.S_ISLNK(entry_stat.st_mode)


def read_confined_tree(workspace: Path, tree_root: Path) -> tuple[dict[str, bytes], list[Finding]]:
    """Read the tree without following any link; a tree with findings must not be judged further."""
    if not workspace.is_absolute() or not workspace.is_dir():
        return {}, [_finding("workspace_missing", "", "the workspace must be an existing absolute directory")]
    if not tree_root.is_absolute() or not tree_root.is_dir():
        return {}, [_finding("tree_missing", "", "the generated tree must be an existing absolute directory")]
    if _is_link(os.lstat(tree_root)) or not tree_root.resolve().is_relative_to(workspace.resolve()):
        return {}, [_finding("outside_workspace", "", "the generated tree is not inside the assigned workspace")]

    files: dict[str, bytes] = {}
    findings: list[Finding] = []
    folded: set[str] = set()
    pending: list[tuple[Path, str]] = [(tree_root, "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            path = directory / name
            relative = prefix + name
            status = os.lstat(path)
            named = path_findings(relative)
            if named:
                findings.extend(named)
            elif _is_link(status):
                findings.append(_finding("link", relative, "symbolic link, junction or reparse point"))
            elif stat.S_ISDIR(status.st_mode):
                if name == "__pycache__":
                    findings.append(_finding("compiled_cache", relative, "interpreter cache is not judged content"))
                else:
                    pending.append((path, relative + "/"))
            elif not stat.S_ISREG(status.st_mode):
                findings.append(_finding("special_file", relative, "not a regular file"))
            elif status.st_nlink > 1:
                findings.append(_finding("hardlink", relative, "hard link to content outside this path"))
            elif path.suffix not in _ALLOWED_SUFFIXES and name not in _ALLOWED_NAMES:
                findings.append(_finding("file_type", relative, "file type is not allowed in a generated package"))
            elif status.st_size > MAX_FILE_BYTES or len(files) >= MAX_FILES:
                findings.append(_finding("size", relative, "file or tree exceeds the judged size limit"))
            elif relative.casefold() in folded:
                findings.append(_finding("case_collision", relative, "names differ only in case"))
            else:
                folded.add(relative.casefold())
                files[relative] = path.read_bytes()
    if not files and not findings:
        findings.append(_finding("tree_empty", "", "the generated tree holds no file"))
    return files, findings
