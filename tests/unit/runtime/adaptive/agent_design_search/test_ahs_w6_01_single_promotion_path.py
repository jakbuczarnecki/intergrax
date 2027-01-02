# © Artur Czarnecki. All rights reserved.

"""AHS-W6-01: the AHI promotion authority with a Governance approval is the only path to activation."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.runtime.adaptive import agent_design_search
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionApprovalError,
    PromotionStage,
)
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _PRINCIPAL, _world

pytestmark = pytest.mark.unit

# Calls that move a lifecycle status or an active pointer; only AHI owner modules may make them.
_ACTIVATION_CALLS = frozenset(
    {
        "commit_apply",
        "commit_rollback",
        "commit_workspace_apply",
        "commit_workspace_rollback",
        "swap_active",
        "put_workspace_pointer",
        "save_status",
        "transition",
        "begin_activation",
        "ProfileVersionLifecycleManager",
    }
)


def _called_names(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Attribute):
                names.add(function.attr)
            elif isinstance(function, ast.Name):
                names.add(function.id)
    return names


def test_no_module_of_the_design_package_moves_a_status_or_a_pointer() -> None:
    package = Path(agent_design_search.__file__).parent
    offenders = {
        str(path.relative_to(package)): sorted(_called_names(path) & _ACTIVATION_CALLS)
        for path in package.rglob("*.py")
        if _called_names(path) & _ACTIVATION_CALLS
    }
    assert offenders == {}


@pytest.mark.parametrize("stage", list(PromotionStage))
async def test_every_stage_needs_its_own_approval(stage: PromotionStage) -> None:
    world = await _world()
    prior = [item for item in PromotionStage][: list(PromotionStage).index(stage)]
    references = []
    for earlier in prior:
        operation = world.promote(earlier)
        references.append(world.approvals.granted[operation.operation_id][0])
    before = world.active()
    for reference in ["", *references]:  # an approval of an earlier stage grants nothing later
        with pytest.raises(PromotionApprovalError):
            world.bridge.promote(
                _PRINCIPAL,
                world.request(stage),
                approval_reference=reference,
                prior_operations=dict(world.evidence.stages),
            )
    assert world.active() == before


async def test_without_the_governance_store_nothing_is_promoted() -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)
    bridge = replace(world.bridge, approvals=None)
    with pytest.raises(PromotionApprovalError):
        bridge.promote(_PRINCIPAL, request, approval_reference=world.grant(request))
    assert world.versions.get(request.target_version_id) is None
    assert bridge.journal.get(request.operation_id, tenant_id="tenant-a", workspace_id="ws-a") is None
