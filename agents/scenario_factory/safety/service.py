# © Artur Czarnecki. All rights reserved.

"""Gate service: judges one generated tree; anything but a full pass rejects it."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..blueprint.profile import SandboxL2Profile
from ..engineering.tree_digest import generated_tree_digest
from .allowlist import SCAFFOLD_ALLOWLIST, SafetyAllowlist
from .confinement import path_findings, read_confined_tree
from .dependencies import VersionLookup, dependency_findings, installed_version
from .egress import ENFORCEMENT_NOTE, egress_findings
from .escalation import escalation_findings
from .lifecycle import lifecycle_findings
from .results import Finding, GateError, GateResult, GateStatus, SafetyGate, SafetyReport
from .sast import ruff_findings, semgrep_findings
from .snapshot import TreeSnapshot, take_snapshot
from .tools import SubprocessToolRunner, ToolRunner

_Outcome = tuple[list[Finding], list[str]]


@dataclass(frozen=True, kw_only=True)
class GateRequest:
    """``expected_tree_digest`` is the ``generated_tree_digest`` of the engineering output."""

    workspace_root: Path
    tree_root: Path
    expected_tree_digest: str
    sandbox_profile: SandboxL2Profile | None
    declared_files: tuple[str, ...]


class SafetyGateService:
    def __init__(
        self,
        *,
        runner: ToolRunner | None = None,
        allowlist: SafetyAllowlist = SCAFFOLD_ALLOWLIST,
        versions: VersionLookup = installed_version,
    ) -> None:
        self._runner = runner or SubprocessToolRunner()
        self._allowlist = allowlist
        self._versions = versions

    def judge(self, request: GateRequest) -> SafetyReport:
        try:
            files, findings = read_confined_tree(request.workspace_root, request.tree_root)
        except OSError as exc:
            return _unjudged(GateStatus.ERRORED, [], f"the tree could not be read: {type(exc).__name__}")
        for declared in request.declared_files:
            findings.extend(path_findings(declared))
        if findings:
            return _unjudged(GateStatus.FAILED, findings, "the tree is not confined")
        with tempfile.TemporaryDirectory(prefix="sfx-safety-tree-") as copy:
            try:
                snapshot = take_snapshot(Path(copy), files)
                digest = generated_tree_digest(snapshot.root)
            except (OSError, RuntimeError, ValueError) as exc:
                return _unjudged(GateStatus.ERRORED, [], f"no snapshot: {type(exc).__name__}")
            return self._judge_snapshot(request, snapshot, digest)

    def _judge_snapshot(self, request: GateRequest, snapshot: TreeSnapshot, digest: str) -> SafetyReport:
        gates: dict[SafetyGate, Callable[[], _Outcome]] = {
            SafetyGate.WRITE_CONFINEMENT: lambda: (_identity_findings(request, snapshot, digest), []),
            SafetyGate.NO_SELF_ESCALATION: lambda: (escalation_findings(snapshot), []),
            SafetyGate.AGENT_LIFECYCLE: lambda: (lifecycle_findings(snapshot), []),
            SafetyGate.SAST_RUFF: lambda: ruff_findings(snapshot, self._runner, self._allowlist.sast),
            SafetyGate.SAST_SEMGREP: lambda: semgrep_findings(snapshot, self._runner, self._allowlist.sast),
            SafetyGate.DEPENDENCIES: lambda: dependency_findings(
                snapshot, self._runner, self._allowlist, self._versions
            ),
            SafetyGate.EGRESS_DENY: lambda: (egress_findings(snapshot, request.sandbox_profile), [ENFORCEMENT_NOTE]),
        }
        results = tuple(_run_gate(gate, check, snapshot, digest) for gate, check in gates.items())
        return SafetyReport(tree_digest=digest, results=results)


def _identity_findings(request: GateRequest, snapshot: TreeSnapshot, digest: str) -> list[Finding]:
    findings: list[Finding] = []
    if digest != request.expected_tree_digest:
        detail = "the tree is not the one the engineering output names"
        findings.append(Finding(code="sfx.safety.confinement.digest_mismatch", path="", line=0, detail=detail))
    for path in sorted(set(snapshot.files) ^ set(request.declared_files)):
        detail = "the tree and the declared generated files differ"
        findings.append(Finding(code="sfx.safety.confinement.undeclared", path=path, line=0, detail=detail))
    return findings


def _run_gate(gate: SafetyGate, check: Callable[[], _Outcome], snapshot: TreeSnapshot, digest: str) -> GateResult:
    try:
        if not snapshot.python_files:
            raise GateError("the tree holds no Python source to judge")
        findings, notes = check()
    except GateError as exc:
        return GateResult(gate=gate, status=GateStatus.ERRORED, tree_digest=digest, findings=(), notes=(str(exc),))
    except Exception as exc:  # fail closed: a gate defect rejects the package
        note = f"gate crashed: {type(exc).__name__}"
        return GateResult(gate=gate, status=GateStatus.ERRORED, tree_digest=digest, findings=(), notes=(note,))
    status = GateStatus.FAILED if findings else GateStatus.PASSED
    return GateResult(gate=gate, status=status, tree_digest=digest, findings=tuple(findings), notes=tuple(notes))


def _unjudged(status: GateStatus, findings: list[Finding], reason: str) -> SafetyReport:
    """No judgeable tree: confinement carries the reason, every other gate is errored."""
    results = tuple(
        GateResult(
            gate=gate,
            status=status if gate is SafetyGate.WRITE_CONFINEMENT else GateStatus.ERRORED,
            tree_digest=None,
            findings=tuple(findings) if gate is SafetyGate.WRITE_CONFINEMENT else (),
            notes=(reason,),
        )
        for gate in SafetyGate
    )
    return SafetyReport(tree_digest=None, results=results)
