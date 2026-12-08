# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Fail-closed Tier-1 composition of a production ``GovernanceService`` (T-IGX-119-A).

The composition takes only explicit, host-admitted inputs. It has no defaults,
no environment lookup and no LAB fallback. The composed service returns
evaluations that carry the admitted policy bundle, so post-run decision
evidence can stamp exactly that bundle identity (never a fabricated one).

An explicitly passed empty ``actions`` sequence is accepted and means "no
enforcement actions"; ``None`` is rejected.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.runtime.governance.execution_guard import (
    ExecutionGuard,
    GovernanceEvaluation,
)
from intergrax.runtime.governance.service import GovernanceService
from intergrax.runtime.policy.policy_engine import PolicyEngine
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig


class ProductionGovernanceCompositionError(ValueError):
    """Raised before any ``GovernanceService`` exists when composition inputs are unsafe."""


@dataclass(frozen=True, slots=True)
class ProductionGovernanceInputs:
    """Explicit host-admitted inputs; every field is required (no defaults)."""

    policy_bundle: ImmutableRuntimePolicyBundle
    replay_service: object
    metrics_engine: object
    history_evaluator: object
    replay_policy_config: ExecutionPolicyConfig
    metrics_store: object
    actions: Sequence[object]
    history_window: int


@dataclass(slots=True)
class BundleAttestedGovernanceEvaluation(GovernanceEvaluation):
    """Evaluation that carries the admitted bundle it was produced under."""

    policy_bundle: ImmutableRuntimePolicyBundle


@dataclass(slots=True)
class BundleBoundGovernanceService(GovernanceService):
    """``GovernanceService`` bound to one admitted policy bundle."""

    policy_bundle: ImmutableRuntimePolicyBundle

    def evaluate(
        self,
        tenant_id: str,
        run_id: str,
        agent_id: str,
    ) -> GovernanceEvaluation:
        evaluation = GovernanceService.evaluate(self, tenant_id, run_id, agent_id)
        return BundleAttestedGovernanceEvaluation(
            decision=evaluation.decision,
            metrics=evaluation.metrics,
            regression=evaluation.regression,
            policy_bundle=self.policy_bundle,
        )


def _require_callable(component: object, read: Callable[[], object], name: str, label: str) -> None:
    if component is None:
        raise ProductionGovernanceCompositionError(f"{label} is required")
    try:
        member = read()
    except AttributeError:
        member = None
    if not callable(member):
        raise ProductionGovernanceCompositionError(f"{label} must provide callable {name}()")


def _admit_bundle(bundle: object) -> ImmutableRuntimePolicyBundle:
    if not isinstance(bundle, ImmutableRuntimePolicyBundle):
        raise ProductionGovernanceCompositionError("policy_bundle must be an ImmutableRuntimePolicyBundle")
    if not (bundle.bundle_id or "").strip():
        raise ProductionGovernanceCompositionError("policy_bundle.bundle_id is empty")
    if not (bundle.version or "").strip():
        raise ProductionGovernanceCompositionError("policy_bundle.version is empty")
    try:
        recomputed = bundle.compute_digest()
    except Exception as exc:  # noqa: BLE001 - re-raised as typed composition error
        raise ProductionGovernanceCompositionError("policy_bundle digest cannot be computed") from exc
    if not bundle.canonical_digest:
        return bundle.model_copy(update={"canonical_digest": recomputed})
    if bundle.canonical_digest != recomputed:
        raise ProductionGovernanceCompositionError("policy_bundle.canonical_digest does not match recomputed digest")
    return bundle


def compose_production_governance_service(
    inputs: ProductionGovernanceInputs,
) -> GovernanceService:
    """Build a bundle-bound ``GovernanceService`` or raise a typed error."""
    if not isinstance(inputs, ProductionGovernanceInputs):
        raise ProductionGovernanceCompositionError("inputs must be ProductionGovernanceInputs")
    bundle = _admit_bundle(inputs.policy_bundle)
    _require_callable(inputs.replay_service, lambda: inputs.replay_service.inspect_run, "inspect_run", "replay_service")
    _require_callable(inputs.metrics_engine, lambda: inputs.metrics_engine.compute, "compute", "metrics_engine")
    _require_callable(
        inputs.history_evaluator, lambda: inputs.history_evaluator.evaluate, "evaluate", "history_evaluator"
    )
    _require_callable(inputs.metrics_store, lambda: inputs.metrics_store.save, "save", "metrics_store")
    _require_callable(inputs.metrics_store, lambda: inputs.metrics_store.get_recent, "get_recent", "metrics_store")
    if not isinstance(inputs.replay_policy_config, ExecutionPolicyConfig):
        raise ProductionGovernanceCompositionError("replay_policy_config must be an ExecutionPolicyConfig")
    actions = inputs.actions
    if actions is None:
        raise ProductionGovernanceCompositionError("actions is required")
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise ProductionGovernanceCompositionError("actions must be a sequence")
    for action in actions:
        _require_callable(action, lambda: action.handle, "handle", "action")
    window = inputs.history_window
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ProductionGovernanceCompositionError("history_window must be a positive int")
    try:
        guard = ExecutionGuard(
            replay_service=inputs.replay_service,  # type: ignore[arg-type]
            metrics_engine=inputs.metrics_engine,  # type: ignore[arg-type]
            history_evaluator=inputs.history_evaluator,  # type: ignore[arg-type]
            policy_engine=PolicyEngine.with_replay_config(inputs.replay_policy_config),
            metrics_store=inputs.metrics_store,  # type: ignore[arg-type]
            actions=list(actions),  # type: ignore[arg-type]
            history_window=window,
        )
    except Exception as exc:  # noqa: BLE001 - wrapped, original chained
        raise ProductionGovernanceCompositionError("components cannot form an ExecutionGuard") from exc
    return BundleBoundGovernanceService(guard=guard, policy_bundle=bundle)


__all__ = [
    "BundleAttestedGovernanceEvaluation",
    "BundleBoundGovernanceService",
    "ProductionGovernanceCompositionError",
    "ProductionGovernanceInputs",
    "compose_production_governance_service",
]
