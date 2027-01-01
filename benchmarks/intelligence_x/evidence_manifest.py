# © Artur Czarnecki. All rights reserved.

"""Manifest of the artifacts of one folder: what each file is, who made it and how."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

from benchmarks.intelligence_x.harness.summary import Refused
from benchmarks.intelligence_x.schema import StrictModel
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import Field, TypeAdapter, model_validator

MANIFEST_FILE = "evidence_manifest.json"
_SHA = re.compile(r"[0-9a-f]{40}")


class Production(StrictModel):
    command: str = Field(min_length=1)
    exit_code: int


class Artifact(StrictModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0)
    candidate_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer: str = Field(min_length=1)
    command: str = Field(min_length=1)
    exit_code: int


class ArtifactManifest(StrictModel):
    artifacts: tuple[Artifact, ...] = Field(min_length=1)
    digest: str

    @model_validator(mode="after")
    def _sealed_by_digest(self) -> ArtifactManifest:
        if self.digest != _digest(self.artifacts):
            raise ValueError("manifest digest mismatch")
        return self


_RECORDS = TypeAdapter(dict[str, Production])


def _digest(artifacts: tuple[Artifact, ...]) -> str:
    return stable_payload_hash({"artifacts": [a.model_dump(mode="json") for a in artifacts]})


def _files(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise Refused("the folder does not exist")
    found: dict[str, Path] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise Refused("a folder with symbolic links is not listed")
        name = path.relative_to(folder).as_posix()
        if path.is_file() and name != MANIFEST_FILE:
            found[name] = path
    return found


def load_records(path: Path, folder: Path) -> Mapping[str, Production]:
    """``{relative path: {command, exit_code}}``; kept outside the folder it describes."""
    if path.resolve().is_relative_to(folder.resolve()):
        raise Refused("keep the records file outside the folder it describes")
    return _RECORDS.validate_json(path.read_bytes())


def build_manifest(
    *,
    folder: Path,
    candidate_sha: str,
    producer: str,
    records: Mapping[str, Production],
    default: Production | None = None,
) -> ArtifactManifest:
    if not _SHA.fullmatch(candidate_sha):
        raise Refused("the candidate must be a full commit SHA")
    if (folder / MANIFEST_FILE).exists():
        raise Refused("the folder already has a manifest")
    files = _files(folder)
    if not files:
        raise Refused("the folder holds no artifact")
    stray = sorted(set(records) - set(files))
    if stray:
        raise Refused(f"records name files that are not in the folder: {', '.join(stray)}")
    artifacts: list[Artifact] = []
    unknown: list[str] = []
    for name, path in files.items():
        production = records.get(name, default)
        if production is None:
            unknown.append(name)
            continue
        content = path.read_bytes()
        artifacts.append(
            Artifact(
                path=name,
                sha256=hashlib.sha256(content).hexdigest(),
                size=len(content),
                candidate_sha=candidate_sha,
                producer=producer,
                command=production.command,
                exit_code=production.exit_code,
            )
        )
    if unknown:
        raise Refused(f"no command and exit code for: {', '.join(unknown)}")
    manifest = ArtifactManifest(artifacts=tuple(artifacts), digest=_digest(tuple(artifacts)))
    (folder / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def verify_manifest(folder: Path) -> tuple[str, ...]:
    """Missing, changed and unlisted files; empty means the folder matches its manifest."""
    path = folder / MANIFEST_FILE
    if not path.is_file():
        raise Refused("the folder has no manifest")
    manifest = ArtifactManifest.model_validate_json(path.read_bytes())
    files = _files(folder)
    problems: list[str] = []
    for artifact in manifest.artifacts:
        found = files.get(artifact.path)
        if found is None:
            problems.append(f"missing: {artifact.path}")
            continue
        content = found.read_bytes()
        if len(content) != artifact.size or hashlib.sha256(content).hexdigest() != artifact.sha256:
            problems.append(f"changed: {artifact.path}")
    listed = {artifact.path for artifact in manifest.artifacts}
    problems.extend(f"unlisted: {name}" for name in files if name not in listed)
    return tuple(problems)
