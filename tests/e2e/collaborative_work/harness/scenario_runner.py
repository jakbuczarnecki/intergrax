# © Artur Czarnecki. All rights reserved.

"""Provider-neutral scenario execution through public authorization boundary."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from intergrax.contracts.collaborative_work import (
    CollaborativeWorkEnforcementRequest,
    MembershipResolutionMode,
)
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.meaningful_side_effect import (
    MeaningfulSideEffectKind,
    MeaningfulSideEffectRequest,
)
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationResult,
)
from intergrax.runtime.task.active_task_registry import ActiveTaskRegistry
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from tests.e2e.collaborative_work.harness.composition import MultiplayerE2EContext
from tests.e2e.collaborative_work.harness.constants import (
    OPERATION_MUTATE,
    PRINCIPAL_ALICE,
    RESOURCE_A,
    SIDE_EFFECT_DIGEST_1,
    SIDE_EFFECT_SCOPE_1,
    TENANT_A,
    WORKSPACE_A,
)
from tests.e2e.collaborative_work.harness.side_effect_probe import SideEffectProbe

T = TypeVar("T")


def allow_runtime_decision() -> PolicyDecision:
    return PolicyDecision(
        action=PolicyAction.ALLOW,
        reason="runtime allow",
        policy_rule_id="runtime.allow",
    )


def require_human_runtime_decision(
    *,
    policy_rule_id: str = "runtime.hitl",
    policy_bundle_id: str = "bundle-collab-e2e",
    policy_bundle_version: str = "1.0.0",
    policy_bundle_digest: str = "sha256:" + ("11" * 32),
) -> PolicyDecision:
    return PolicyDecision(
        action=PolicyAction.REQUIRE_HUMAN,
        reason="runtime hitl",
        policy_rule_id=policy_rule_id,
        policy_bundle_id=policy_bundle_id,
        policy_bundle_version=policy_bundle_version,
        policy_bundle_digest=policy_bundle_digest,
    )


def build_enforcement_request(
    *,
    tenant_id: str = TENANT_A,
    workspace_id: str = WORKSPACE_A,
    operation_id: str = OPERATION_MUTATE,
    acting_principal_id: str = PRINCIPAL_ALICE,
    delegator_principal_id: str | None = None,
    resource_scope: str = RESOURCE_A,
    task_id: str | None = None,
    run_id: str | None = None,
    side_effect_scope_id: str = SIDE_EFFECT_SCOPE_1,
    side_effect_scope_digest: str | None = SIDE_EFFECT_DIGEST_1,
    side_effect_resource: str | None = None,
) -> CollaborativeWorkEnforcementRequest:
    resolved_task_id = task_id or mint_task_id()
    resolved_run_id = run_id or mint_run_id()
    resolved_attempt_id = mint_attempt_id()
    resolved_execution_id = mint_execution_id()
    return CollaborativeWorkEnforcementRequest(
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        operation_id=operation_id,
        acting_principal_id=acting_principal_id,
        delegator_principal_id=delegator_principal_id,
        resource_scope=resource_scope,
        membership_resolution_mode=MembershipResolutionMode.CANONICAL_PRINCIPAL,
        meaningful_side_effect_request=MeaningfulSideEffectRequest(
            action=operation_id,
            kinds=(MeaningfulSideEffectKind.MUTATION,),
            side_effect_scope_id=side_effect_scope_id,
            side_effect_scope_digest=side_effect_scope_digest,
            task_id=resolved_task_id,
            run_id=resolved_run_id,
            attempt_id=resolved_attempt_id,
            execution_id=resolved_execution_id,
            principal_id=acting_principal_id,
            tenant_id=tenant_id,
            resource=side_effect_resource if side_effect_resource is not None else resource_scope,
        ),
    )


@contextmanager
def bound_canonical_execution(
    request: CollaborativeWorkEnforcementRequest,
    task: Task | None,
) -> Iterator[None]:
    """Bind the request's four canonical IDs as the active execution (GR-3 inner guard).

    The default inner guard fails closed unless the side effect carries the IDs of the
    active execution and the run is registered to its task in the in-flight task registry.
    The request IDs are bound as-is; the guard comparison itself is not weakened.
    """
    side_effect = request.meaningful_side_effect_request
    assert side_effect is not None
    registered_task = task or Task(
        tenant_id=request.tenant_id,
        user_id=request.acting_principal_id,
        message="e2e-bound-execution",
        task_id=side_effect.task_id,
    )
    ActiveTaskRegistry.clear_for_tests()
    asyncio.run(ActiveTaskRegistry.register(registered_task, side_effect.run_id))
    token = bind_active_execution_identity(
        run_id=side_effect.run_id,
        attempt_id=side_effect.attempt_id,
        execution_id=side_effect.execution_id,
        task_id=side_effect.task_id,
    )
    try:
        yield
    finally:
        reset_active_execution_identity(token)
        ActiveTaskRegistry.clear_for_tests()


def run_multiplayer_e2e_scenario(
    context: MultiplayerE2EContext,
    request: CollaborativeWorkEnforcementRequest,
    probe: SideEffectProbe,
    *,
    task: Task | None = None,
    lifecycle: TaskLifecycle | None = None,
    on_authorization: Callable[[MeaningfulSideEffectAuthorizationResult], None] | None = None,
) -> object:
    side_effect = request.meaningful_side_effect_request
    assert side_effect is not None

    def execute() -> str:
        return probe.execute(side_effect)

    with bound_canonical_execution(request, task):
        return context.boundary.authorize_and_execute(
            request,
            execute,
            task=task,
            lifecycle=lifecycle,
            on_authorization=on_authorization,
        )


def assert_authorization_denied(result: object, probe: SideEffectProbe) -> None:
    assert isinstance(result, MeaningfulSideEffectAuthorizationResult)
    assert result.decision.action is PolicyAction.DENY
    assert probe.count == 0


def assert_authorization_allowed(result: object, probe: SideEffectProbe) -> None:
    assert result == "executed"
    assert probe.count == 1


def assert_require_human_paused(
    result: object,
    probe: SideEffectProbe,
    *,
    task: Task,
) -> None:
    assert isinstance(result, MeaningfulSideEffectAuthorizationResult)
    assert result.decision.action is PolicyAction.REQUIRE_HUMAN
    assert result.requires_governed_continuation is True
    assert probe.count == 0
    assert task.runtime.governance.paused is True
