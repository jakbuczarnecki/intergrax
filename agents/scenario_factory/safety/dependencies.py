# © Artur Czarnecki. All rights reserved.

"""Dependency allowlist and ``pip-audit`` adapter for generated packages.

The allowlist is checked statically on declarations and imports. ``pip-audit`` needs
its vulnerability service (network or cache) when it runs; when it cannot answer for
every requested distribution the gate is errored, never passed.
"""

from __future__ import annotations

import re
import sys
import tomllib
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

from .allowlist import DependencyAllowance, SafetyAllowlist
from .results import Finding, GateError
from .snapshot import TreeSnapshot
from .syntax import imports
from .tools import ToolRunner, parse_json, require_tool, work_directory

_PREFIX = "sfx.safety.dependency."
_PLATFORM_DISTRIBUTION = "intergrax-ai"
# The platform test helper is not a distribution; only the package's own tests may import it.
_PLATFORM_TEST_SUPPORT = "testing_support"
_TEST_FILE = re.compile(r"(agents|applications)/[^/]+/tests/(?:[^/]+/)*test_[^/]+\.py")
_TIMEOUT_SECONDS = 600
_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:==\s*([A-Za-z0-9._+-]+))?\s*$")
_UNSCANNED_MANIFESTS = frozenset(
    {"setup.py", "setup.cfg", "uv.lock", "poetry.lock", "Pipfile", "Pipfile.lock", "package-lock.json", "yarn.lock"}
)

VersionLookup = Callable[[str], str | None]


def installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _finding(code: str, path: str, detail: str, line: int = 0) -> Finding:
    return Finding(code=_PREFIX + code, path=path, line=line, detail=detail)


class _Resolution:
    """What the tree asks for, and the exact versions to audit."""

    def __init__(self, snapshot: TreeSnapshot, allowlist: SafetyAllowlist, versions: VersionLookup) -> None:
        self.snapshot = snapshot
        self.versions = versions
        self.allowed = {_normalize(a.distribution): a for a in allowlist.dependencies}
        self.local = snapshot.local_packages
        self.findings: list[Finding] = []
        self.audit: dict[str, str] = {}

    def _pin(self, allowance: DependencyAllowance, path: str) -> str | None:
        version = allowance.version or self.versions(allowance.distribution)
        if version is None:
            self.findings.append(_finding("unresolved_version", path, f"{allowance.distribution} is not installed"))
        else:
            self.audit[_normalize(allowance.distribution)] = version
        return version

    def requirement(self, path: str, requirement: str, workspace_sources: set[str]) -> None:
        match = _REQUIREMENT.match(requirement)
        if match is None:
            self.findings.append(_finding("unpinned_or_indirect", path, f"not a name or exact pin: {requirement}"))
            return
        name, version = _normalize(match[1]), match[2]
        local_names = {f"intergrax-{_normalize(package)}-agent" for package in self.local}
        if name == _PLATFORM_DISTRIBUTION or name in local_names:
            if version is not None or name not in workspace_sources:
                self.findings.append(_finding("source", path, f"{name} must come from the workspace"))
            return
        allowance = self.allowed.get(name)
        if allowance is None:
            self.findings.append(_finding("not_allowlisted", path, name))
            return
        pinned = self._pin(allowance, path)
        # A platform-locked allowance may be declared bare; a new dependency needs its exact pin.
        if pinned is not None and version != pinned and not (version is None and allowance.version is None):
            self.findings.append(_finding("version", path, f"{name} must be exactly {pinned}"))

    def pyproject(self, path: str, text: str) -> None:
        try:
            document = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            self.findings.append(_finding("unreadable_manifest", path, "invalid TOML"))
            return
        uv = document.get("tool", {}).get("uv", {})
        sources = uv.get("sources", {})
        if set(uv) - {"package", "sources"} or any(value != {"workspace": True} for value in sources.values()):
            self.findings.append(_finding("source", path, "only workspace sources and no index settings"))
        workspace = {_normalize(name) for name, value in sources.items() if value == {"workspace": True}}
        project = document.get("project", {})
        if "dependencies" in project.get("dynamic", []) or "optional-dependencies" in project.get("dynamic", []):
            self.findings.append(_finding("unreadable_manifest", path, "dynamic dependencies"))
        requirements = list(project.get("dependencies", []))
        for group in (
            *project.get("optional-dependencies", {}).values(),
            *document.get("dependency-groups", {}).values(),
        ):
            requirements.extend(group)
        for requirement in requirements:
            if isinstance(requirement, str):
                self.requirement(path, requirement, workspace)
            else:
                self.findings.append(_finding("unreadable_manifest", path, "indirect dependency group"))
        build = document.get("build-system", {})
        if set(build.get("requires", [])) - {"setuptools>=68"} or "backend-path" in build:
            self.findings.append(_finding("build_system", path, "only the platform build requirement is allowed"))
        if build and build.get("build-backend") != "setuptools.build_meta":
            self.findings.append(_finding("build_system", path, "only the setuptools build backend is allowed"))

    def manifests(self) -> None:
        for path, data in sorted(self.snapshot.files.items()):
            name = path.rsplit("/", 1)[-1]
            text = data.decode("utf-8", errors="replace")
            if name == "pyproject.toml":
                self.pyproject(path, text)
            elif name.startswith(("requirements", "constraints")) and name.endswith(".txt"):
                for line in text.splitlines():
                    if line.strip() and not line.lstrip().startswith("#"):
                        self.requirement(path, line, set())
            elif name == "package.json":
                self.findings.append(_finding("unsupported_ecosystem", path, "npm packages are not audited here"))
            elif name in _UNSCANNED_MANIFESTS:
                self.findings.append(_finding("unsupported_manifest", path, "this manifest is not audited here"))

    def imported(self) -> None:
        by_import = {name: a for a in self.allowed.values() for name in a.import_names}
        provided = self.local | sys.stdlib_module_names | {"intergrax"}
        for path, tree in sorted(self.snapshot.modules.items()):
            for line, imported in imports(tree):
                root = imported.split(".")[0]
                if root in provided or (root == _PLATFORM_TEST_SUPPORT and _TEST_FILE.fullmatch(path)):
                    continue
                if root in by_import:
                    self._pin(by_import[root], path)
                else:
                    self.findings.append(_finding("import_not_allowlisted", path, root, line))


def _audit(resolution: _Resolution, allowlist: SafetyAllowlist, runner: ToolRunner, notes: list[str]) -> list[Finding]:
    pip_audit = require_tool(runner, "pip-audit")
    findings: list[Finding] = []
    with work_directory() as work:
        if not resolution.audit:
            if runner.run([pip_audit, "--version"], cwd=Path(work), timeout=_TIMEOUT_SECONDS).returncode != 0:
                raise GateError("pip-audit does not run")
            notes.append("no third-party distribution to audit")
            return findings
        requirements = Path(work) / "requirements.txt"
        requirements.write_text(
            "".join(f"{name}=={version}\n" for name, version in sorted(resolution.audit.items())), encoding="utf-8"
        )
        output = runner.run(
            [pip_audit, "--requirement", str(requirements), "--format", "json",
             "--progress-spinner", "off", "--strict"],
            cwd=Path(work),
            timeout=_TIMEOUT_SECONDS,
        )  # fmt: skip
    if output.returncode not in (0, 1):
        raise GateError(f"pip-audit failed with exit {output.returncode}")
    report: Any = parse_json("pip-audit", output)
    rows = report.get("dependencies") if isinstance(report, dict) else None
    if not isinstance(rows, list) or any("vulns" not in row or "skip_reason" in row for row in rows):
        raise GateError("pip-audit skipped a distribution or gave an unknown report")
    if not set(resolution.audit) <= {_normalize(row["name"]) for row in rows}:
        raise GateError("pip-audit did not answer for every requested distribution")
    if output.returncode == 1 and not any(row["vulns"] for row in rows):
        raise GateError("pip-audit failed without naming a vulnerability")
    for row in rows:
        name, version = _normalize(row["name"]), str(row.get("version", ""))
        for vulnerability in row["vulns"]:
            identifier = str(vulnerability["id"])
            if any(
                (a.vulnerability_id, _normalize(a.distribution), a.version) == (identifier, name, version)
                for a in allowlist.vulnerabilities
            ):
                notes.append(f"allowlisted {identifier} in {name}=={version}")
            else:
                findings.append(_finding("vulnerable", "", f"{name}=={version} {identifier}"))
    return findings


def dependency_findings(
    snapshot: TreeSnapshot,
    runner: ToolRunner,
    allowlist: SafetyAllowlist,
    versions: VersionLookup = installed_version,
) -> tuple[list[Finding], list[str]]:
    resolution = _Resolution(snapshot, allowlist, versions)
    resolution.manifests()
    resolution.imported()
    findings = list(snapshot.parse_findings) + resolution.findings
    notes: list[str] = []
    # An unlisted distribution is never installed to be audited: the allowlist decides first.
    if not findings:
        findings = _audit(resolution, allowlist, runner, notes)
    return findings, notes
