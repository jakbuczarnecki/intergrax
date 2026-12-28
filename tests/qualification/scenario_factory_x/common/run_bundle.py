# © Artur Czarnecki. All rights reserved.

"""Run artifacts under ``<repo>/.tmp/proof/sfx/<run-id>/`` (SFX_METRICS MS-1, MS-2, MS-3, MS-7).

A bundle is made only from a clean tree at the stated SHA and never overwrites a run.
"""

from __future__ import annotations

import platform
import re
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, get_args

from agents.scenario_factory.canonical import canonical_json_bytes

from .dataset import bytes_digest

EngineeringMode = Literal["DETERMINISTIC_SCAFFOLD", "AGENTIC_ENGINEERING"]
Purpose = Literal["DEVELOPMENT_CHECK", "QUALIFICATION_RUN"]
MANIFEST_NAME = "bundle.json"
_RUN_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_SHA = re.compile(r"[0-9a-f]{40}")


class RunBundleRefused(RuntimeError):
    """The bundle cannot be written without breaking a measurement rule."""


@dataclass(frozen=True)
class TreeState:
    head_sha: str
    dirty_paths: tuple[str, ...]


TreeReader = Callable[[Path], TreeState]


def read_tree_state(repo_root: Path) -> TreeState:
    """HEAD and every modified or untracked path; a git failure refuses."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RunBundleRefused(f"git {args[0]} failed: the tree state is unknown")
        return done.stdout

    head = git("rev-parse", "HEAD").strip()
    status = git("status", "--porcelain", "--untracked-files=all")
    return TreeState(head, tuple(line[3:] for line in status.splitlines() if line))


def environment_record() -> dict[str, str]:
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "profile": "LAB",
        "authority_level": "L2",
    }


def _require_clean(state: TreeState, measurement_sha: str) -> None:
    if state.dirty_paths:
        raise RunBundleRefused(f"the tree is dirty ({len(state.dirty_paths)} paths), MS-1")
    if state.head_sha != measurement_sha:
        raise RunBundleRefused("HEAD is not the measurement SHA, MS-1")


class RunBundle:
    def __init__(
        self,
        directory: Path,
        repo_root: Path,
        header: Mapping[str, Any],
        tree_state: TreeReader,
    ) -> None:
        self.directory = directory
        self._repo_root = repo_root
        self._header = dict(header)
        self._tree_state = tree_state
        self._artifacts: dict[str, str] = {}
        self._sealed = False

    @classmethod
    def create(
        cls,
        root: Path,
        run_id: str,
        measurement_sha: str,
        *,
        engineering_mode: EngineeringMode,
        purpose: Purpose = "DEVELOPMENT_CHECK",
        human_actions: str = "NONE",
        tree_state: TreeReader = read_tree_state,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> RunBundle:
        """``root`` is the repository root. ``tree_state`` is replaced only by unit tests."""
        if not _RUN_ID.fullmatch(run_id) or not _SHA.fullmatch(measurement_sha):
            raise RunBundleRefused("run id or measurement SHA has a wrong form")
        if engineering_mode not in get_args(EngineeringMode) or purpose not in get_args(Purpose):
            raise RunBundleRefused("unknown engineering mode or purpose")
        if purpose == "QUALIFICATION_RUN" and human_actions != "REAL_PERSON":
            raise RunBundleRefused("a qualification run takes its human steps from a real person")
        _require_clean(tree_state(root), measurement_sha)
        directory = root / ".tmp" / "proof" / "sfx" / run_id
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise RunBundleRefused(f"run {run_id} exists and is never overwritten") from error
        header = {
            "run_id": run_id,
            "measurement_sha": measurement_sha,
            "engineering_mode": engineering_mode,
            "purpose": purpose,
            "human_actions": human_actions,
            "environment": environment_record(),
            "created_at": clock().isoformat(),
        }
        return cls(directory, root, header, tree_state)

    @property
    def run_id(self) -> str:
        return str(self._header["run_id"])

    def add_artifact(self, name: str, content: bytes) -> str:
        if self._sealed:
            raise RunBundleRefused("the bundle is sealed")
        path = PurePosixPath(name)
        unsafe = path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
        if unsafe or not path.parts or name == MANIFEST_NAME:
            raise RunBundleRefused("artifact names are relative paths inside the bundle")
        target = self.directory.joinpath(*path.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(target, "xb") as handle:
                handle.write(content)
        except FileExistsError as error:
            raise RunBundleRefused(f"artifact {name} exists and is never overwritten") from error
        self._artifacts[path.as_posix()] = digest = bytes_digest(content)
        return digest

    def add_json(self, name: str, value: object) -> str:
        return self.add_artifact(name, canonical_json_bytes(value))

    def seal(self) -> str:
        """Re-check the tree and every artifact, write the manifest, return its digest."""
        if self._sealed:
            raise RunBundleRefused("the bundle is sealed")
        _require_clean(self._tree_state(self._repo_root), str(self._header["measurement_sha"]))
        for name, digest in self._artifacts.items():
            if bytes_digest(self.directory.joinpath(*name.split("/")).read_bytes()) != digest:
                raise RunBundleRefused(f"artifact {name} changed after it was added")
        content = canonical_json_bytes({**self._header, "artifacts": self._artifacts})
        with open(self.directory / MANIFEST_NAME, "xb") as handle:
            handle.write(content)
        self._sealed = True
        return bytes_digest(content)
