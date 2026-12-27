# © Artur Czarnecki. All rights reserved.

"""Typed gate results, bound to the digest of the tree that was judged."""

from __future__ import annotations

from enum import StrEnum

from ..contracts import ArrayOf, Digest, SfxContractModel


class SafetyGate(StrEnum):
    WRITE_CONFINEMENT = "write_confinement"
    NO_SELF_ESCALATION = "no_self_escalation"
    AGENT_LIFECYCLE = "agent_lifecycle"
    SAST_RUFF = "sast_ruff"
    SAST_SEMGREP = "sast_semgrep"
    DEPENDENCIES = "dependencies"
    EGRESS_DENY = "egress_deny"


class GateStatus(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    ERRORED = "ERRORED"


class Finding(SfxContractModel):
    """One reason to reject; ``code`` is a stable ``sfx.safety.*`` code."""

    code: str
    path: str
    line: int
    detail: str


class GateResult(SfxContractModel):
    gate: SafetyGate
    status: GateStatus
    tree_digest: Digest | None
    findings: ArrayOf[Finding]
    notes: ArrayOf[str]


class SafetyReport(SfxContractModel):
    tree_digest: Digest | None
    results: ArrayOf[GateResult]

    @property
    def accepted(self) -> bool:
        """Every gate ran exactly once, passed and judged this tree; anything else rejects."""
        return (
            self.tree_digest is not None
            and sorted(result.gate for result in self.results) == sorted(SafetyGate)
            and all(
                result.status is GateStatus.PASSED and result.tree_digest == self.tree_digest and not result.findings
                for result in self.results
            )
        )

    def result_of(self, gate: SafetyGate) -> GateResult:
        return next(result for result in self.results if result.gate is gate)


class GateError(RuntimeError):
    """A gate could not reach a verdict; the gate is recorded as ``ERRORED``."""
