# © Artur Czarnecki. All rights reserved.

"""Subprocess access to the scanners: a missing, hung or crashed tool is an error."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .results import GateError


@dataclass(frozen=True)
class ToolOutput:
    returncode: int
    stdout: str


class ToolRunner(Protocol):
    def locate(self, name: str) -> str | None:
        """Absolute path of the executable, or ``None``."""
        ...

    def run(self, argv: Sequence[str], *, cwd: Path, timeout: int) -> ToolOutput: ...


class SubprocessToolRunner:
    def locate(self, name: str) -> str | None:
        found = shutil.which(name, path=str(Path(sys.executable).parent)) or shutil.which(name)
        return str(Path(found).resolve()) if found else None

    def run(self, argv: Sequence[str], *, cwd: Path, timeout: int) -> ToolOutput:
        try:
            # Only the exit code and stdout are read. stderr is not: on Windows it can carry operating
            # system messages in the console code page, which must not be decoded as UTF-8.
            completed = subprocess.run(
                list(argv),
                cwd=cwd,
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GateError(f"{Path(argv[0]).stem} timed out after {timeout}s") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise GateError(f"{Path(argv[0]).stem} could not be run: {type(exc).__name__}") from exc
        return ToolOutput(returncode=completed.returncode, stdout=completed.stdout)


def require_tool(runner: ToolRunner, name: str) -> str:
    executable = runner.locate(name)
    if executable is None:
        raise GateError(f"{name} is not available")
    return executable


def work_directory() -> tempfile.TemporaryDirectory[str]:
    """Scanners never run with the judged tree as their working directory."""
    return tempfile.TemporaryDirectory(prefix="sfx-safety-tool-")


def parse_json(tool: str, output: ToolOutput) -> Any:
    try:
        return json.loads(output.stdout)
    except json.JSONDecodeError as exc:
        raise GateError(f"{tool} gave no readable report (exit {output.returncode})") from exc
