# © Artur Czarnecki. All rights reserved.

"""The judged tree: file bytes read once, with the parsed Python modules."""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass
from pathlib import Path

from .results import Finding

UNPARSEABLE = "sfx.safety.source.unparseable"
GENERATED_ROOTS = ("agents", "applications")


@dataclass(frozen=True)
class TreeSnapshot:
    """``root`` is a private copy of the judged bytes; gates read nothing else."""

    root: Path
    files: dict[str, bytes]
    modules: dict[str, ast.Module]
    parse_findings: tuple[Finding, ...]

    @property
    def python_files(self) -> tuple[str, ...]:
        return tuple(sorted(name for name in self.files if name.endswith(".py")))

    @property
    def local_packages(self) -> frozenset[str]:
        """Import names the tree itself provides."""
        names: set[str] = set()
        for name in self.python_files:
            parts = name.split("/")
            if parts[0] in GENERATED_ROOTS:
                names.add(parts[0])
                if len(parts) > 2:
                    names.add(parts[1])
        return frozenset(names)


def _parse(name: str, data: bytes) -> ast.Module:
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    if encoding not in ("utf-8", "utf-8-sig"):
        raise SyntaxError(f"generated source must be UTF-8, not {encoding}")
    return ast.parse(data.decode("utf-8-sig"), filename=name)


def take_snapshot(root: Path, files: dict[str, bytes]) -> TreeSnapshot:
    """Write ``files`` below ``root`` and parse every Python file."""
    modules: dict[str, ast.Module] = {}
    findings: list[Finding] = []
    for name in sorted(files):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[name])
        if not name.endswith(".py"):
            continue
        try:
            modules[name] = _parse(name, files[name])
        except (SyntaxError, ValueError, UnicodeDecodeError, RecursionError, MemoryError) as exc:
            line = (exc.lineno or 0) if isinstance(exc, SyntaxError) else 0
            findings.append(Finding(code=UNPARSEABLE, path=name, line=line, detail=type(exc).__name__))
    return TreeSnapshot(root=root, files=files, modules=modules, parse_findings=tuple(findings))
