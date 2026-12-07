# © Artur Czarnecki. All rights reserved.

"""AHE-W8-05 audit input: exact-SHA file inventory and package record state read from git.

The package is material for the independent auditor. Everything is read from the named commit, so
uncommitted work never enters it. It carries no verdict.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import BaseModel, ConfigDict

ROADMAP = "docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md"
REGISTER = "docs/project/maintainers/plans/satellites/AHE_EXECUTION_REGISTER.md"
SCOPE = (
    "intergrax/runtime/adaptive",
    "intergrax/applications/_shared",
    "tests/unit/runtime/adaptive",
    "tests/unit/applications",
    "tests/integration/runtime/adaptive",
    "tests/acceptance/adaptive",
    "tests/unit/qualification",
    "scripts/qualification",
    "docs/project/maintainers/qualification",
    "docs/project/maintainers/plans/satellites",
    "docs/project/architecture",
    "coordination/adaptive-harness-evolution",
    "governance/mandates/M-004.yaml",
)
# Shared trees hold other programs' files; only AHE and adaptive paths belong to this audit.
_IN_SCOPE = re.compile(r"adaptive|ahe[_-]|AHE_|AHI|test_adas|M-004", re.IGNORECASE)
_PACKAGE = re.compile(r"^\| (AHE-W\d-\d{2}) \|", re.MULTILINE)
_ROW = re.compile(r"^\| AHE-(W\d)-(\d{2})(?: … W\d-(\d{2}))? \|([^|]*)\|([^|]*)\|", re.MULTILINE)


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FileEntry(_Frozen):
    path: str
    blob: str


class PackageRecord(_Frozen):
    package_id: str
    implementation: str
    formal_acceptance: str


class AuditPackage(_Frozen):
    verdict: Literal["NOT_ISSUED"] = "NOT_ISSUED"
    commit_sha: str
    files: tuple[FileEntry, ...]
    packages: tuple[PackageRecord, ...]

    @property
    def digest(self) -> str:
        return stable_payload_hash(self.model_dump(mode="json"))

    @property
    def not_accepted(self) -> tuple[str, ...]:
        return tuple(
            item.package_id for item in self.packages if not item.formal_acceptance.startswith(("ACCEPTED", "CLOSED"))
        )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(("git", "-C", str(repo), *args), check=True, capture_output=True, encoding="utf-8").stdout


def package_records(roadmap: str, register: str) -> tuple[PackageRecord, ...]:
    """Every roadmap package with its register row; a package without a row is UNRECORDED."""
    recorded: dict[str, tuple[str, str]] = {}
    for wave, first, last, implementation, acceptance in _ROW.findall(register):
        for number in range(int(first), int(last or first) + 1):
            package_id = f"AHE-{wave}-{number:02d}"
            if package_id in recorded:
                raise ValueError(f"register records {package_id} twice")
            recorded[package_id] = (implementation.strip(), acceptance.strip())
    declared = tuple(dict.fromkeys(_PACKAGE.findall(roadmap)))
    if not declared:
        raise ValueError("roadmap declares no AHE package")
    return tuple(
        PackageRecord(
            package_id=package_id,
            implementation=recorded.get(package_id, ("UNRECORDED", ""))[0],
            formal_acceptance=recorded.get(package_id, ("", "UNRECORDED"))[1],
        )
        for package_id in declared
    )


def build_audit_package(repo: Path, revision: str, scope: Sequence[str] = SCOPE) -> AuditPackage:
    commit = _git(repo, "rev-parse", "--verify", f"{revision}^{{commit}}").strip()
    listing = _git(repo, "ls-tree", "-r", "-z", "--full-tree", commit, "--", *scope)
    files = []
    for line in filter(None, listing.split("\0")):
        meta, path = line.split("\t", 1)
        if _IN_SCOPE.search(path):
            files.append(FileEntry(path=path, blob=meta.split()[2]))
    return AuditPackage(
        commit_sha=commit,
        files=tuple(files),
        packages=package_records(_git(repo, "show", f"{commit}:{ROADMAP}"), _git(repo, "show", f"{commit}:{REGISTER}")),
    )


def verify_audit_package(repo: Path, package: AuditPackage, scope: Sequence[str] = SCOPE) -> tuple[str, ...]:
    """Rebuild from the claimed commit and name every difference."""
    actual = build_audit_package(repo, package.commit_sha, scope)
    claimed = {item.path: item.blob for item in package.files}
    real = {item.path: item.blob for item in actual.files}
    problems = [f"not in commit: {path}" for path in sorted(claimed.keys() - real.keys())]
    problems += [f"omitted: {path}" for path in sorted(real.keys() - claimed.keys())]
    problems += [f"content differs: {p}" for p in sorted(claimed.keys() & real.keys()) if claimed[p] != real[p]]
    if package.commit_sha != actual.commit_sha:
        problems.append("commit_sha is not the full id of a commit")
    if package.packages != actual.packages:
        problems.append("package records differ from the committed register")
    if len(claimed) != len(package.files):
        problems.append("a file is listed twice")
    return tuple(problems)
