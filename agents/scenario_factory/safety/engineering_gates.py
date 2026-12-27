# © Artur Czarnecki. All rights reserved.

"""``engineering.agentic.boundaries.EngineeringGates`` over the gate service (HO-4)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..blueprint.profile import SandboxL2Profile
from ..contracts import ScenarioBlueprint
from ..engineering.tree_digest import generated_tree_digest, tree_files
from .results import GateResult, GateStatus
from .service import GateRequest, SafetyGateService

SandboxProfileSource = Callable[[str, ScenarioBlueprint], SandboxL2Profile | None]
"""The approved L2 profile of ``(tenant_id, blueprint)``; ``None`` fails the egress gate."""

_UNJUDGED = "sfx.safety.unjudged"


class SafetyEngineeringGates:
    def __init__(self, service: SafetyGateService, profiles: SandboxProfileSource) -> None:
        self._service = service
        self._profiles = profiles

    def violations(self, *, tenant_id: str, blueprint: ScenarioBlueprint, delivered_root: Path) -> tuple[str, ...]:
        """One entry per failed or errored gate; empty only for an accepted report."""
        if not tenant_id or blueprint.tenant_id != tenant_id:
            return (f"{_UNJUDGED}: the blueprint belongs to another tenant",)
        try:
            request = GateRequest(
                workspace_root=delivered_root,
                tree_root=delivered_root,
                expected_tree_digest=generated_tree_digest(delivered_root),
                sandbox_profile=self._profiles(tenant_id, blueprint),
                declared_files=tuple(sorted(tree_files(delivered_root))),
            )
            report = self._service.judge(request)
        except Exception as exc:  # fail closed: no judgement is never a pass
            return (f"{_UNJUDGED}: {type(exc).__name__}",)
        if report.accepted:
            return ()
        violations = tuple(
            _describe(result) for result in report.results if result.status is not GateStatus.PASSED or result.findings
        )
        return violations or (f"{_UNJUDGED}: the report is incomplete",)


def _describe(result: GateResult) -> str:
    codes = sorted({finding.code for finding in result.findings}) or list(result.notes)
    return f"{result.gate.value} {result.status.value}: {'; '.join(codes)}"
