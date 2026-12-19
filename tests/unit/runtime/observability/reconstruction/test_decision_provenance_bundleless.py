# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P57: bundle-less policy decisions reconstruct explicitly; strictness stays."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.governed_execution_governance_evidence import (
    GovernedExecutionEvaluationPoint,
)
from intergrax.contracts.policy_enforcement_mode import PolicyEnforcementMode
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.events.evidence_persistence_adapter import as_evidence_persistence_port
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.governance.governance_evidence_persistence import (
    RuntimeEventGovernanceEvidencePersistence,
)
from intergrax.runtime.governance.governance_evidence_recorder import GovernanceEvidenceRecorder
from intergrax.runtime.governance.governance_policy_decision_evidence_recording import (
    record_governance_policy_decision_evidence,
    record_tool_plan_or_access_evidence,
    runtime_policy_decision_from_declarative_enforcement,
)
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.runtime.observability.reconstruction import (
    ExecutionReconstructionIntegrityError,
    ExecutionReconstructor,
)
from intergrax.runtime.policy.rules.evaluation import PolicyEnforcementDecision
from intergrax.runtime.policy.rules.schema import PolicyRuleAction
from pydantic import ValidationError

pytestmark = pytest.mark.unit

_TENANT = "tenant-p57"
_DIGEST = "sha256:" + ("c" * 64)


class _Env:
    def __init__(self) -> None:
        self.task_id = mint_task_id()
        self.run_id = mint_run_id()
        self.attempt_id = mint_attempt_id()
        self.execution_id = mint_execution_id()
        self.store = InMemoryRuntimeEventStore()
        port = as_evidence_persistence_port(self.store)
        assert port is not None
        self.recorder = GovernanceEvidenceRecorder(
            persistence=RuntimeEventGovernanceEvidencePersistence(evidence_persistence=port)
        )

    def record(self, point: GovernedExecutionEvaluationPoint, decision: PolicyDecision, key: str) -> None:
        record_governance_policy_decision_evidence(
            self.recorder,
            evaluation_point=point,
            decision=decision,
            tenant_id=_TENANT,
            workspace_id="ws",
            principal_id="principal",
            action=f"act:{key}",
            digest_payload={"k": key},
            idempotency_prefix=key,
            task_id=self.task_id,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            execution_id=self.execution_id,
        )

    def reconstruct(self):
        return ExecutionReconstructor(self.store, InMemoryCausalEvidencePersistence()).reconstruct_execution(
            _TENANT, self.task_id, self.run_id
        )


def test_tool_plan_and_tool_invocation_decisions_reconstruct_as_bundleless() -> None:
    env = _Env()
    token = bind_active_execution_identity(
        run_id=env.run_id,
        attempt_id=env.attempt_id,
        execution_id=env.execution_id,
        task_id=env.task_id,
    )
    try:
        record_tool_plan_or_access_evidence(
            env.recorder,
            tenant_id=_TENANT,
            workspace_id="ws",
            principal_id="principal",
            agent_id="agent-1",
            requested_tool_count=2,
            allowed_tool_count=1,
            use_tools_requested=True,
            use_tools_allowed=True,
        )
    finally:
        reset_active_execution_identity(token)
    declarative = runtime_policy_decision_from_declarative_enforcement(
        PolicyEnforcementDecision(
            action=PolicyRuleAction.DENY,
            matched_rule_ids=("rule.x",),
            reasons=("r",),
            enforcement_mode=PolicyEnforcementMode.ENFORCE,
            enforced=True,
            would_deny=True,
            requires_hitl=False,
        )
    )
    env.record(GovernedExecutionEvaluationPoint.TOOL_INVOCATION_POLICY, declarative, "tool_inv")
    view = env.reconstruct()
    assert len(view.policy_decision_provenance) == 2
    by_rule = {p.policy_rule_id: p for p in view.policy_decision_provenance}
    plan = by_rule["tool_access_policy.plan"]
    inv = by_rule["rule.x"]
    for item in (plan, inv):
        assert item.policy_bundle_attested is False
        assert (item.policy_bundle_id, item.policy_bundle_version, item.policy_bundle_digest) == ("", "", "")


def test_bundle_stamped_decision_keeps_exact_identity() -> None:
    env = _Env()
    env.record(
        GovernedExecutionEvaluationPoint.PRE_MODEL,
        PolicyDecision(
            action=PolicyAction.ALLOW,
            reason="ok",
            policy_rule_id="default.pre_llm_allow",
            policy_bundle_id="bundle-p57",
            policy_bundle_version="3.1.4",
            policy_bundle_digest=_DIGEST,
        ),
        "stamped",
    )
    (item,) = env.reconstruct().policy_decision_provenance
    assert item.policy_bundle_attested is True
    assert (item.policy_bundle_id, item.policy_bundle_version, item.policy_bundle_digest) == (
        "bundle-p57",
        "3.1.4",
        _DIGEST,
    )


def test_unlisted_decision_without_bundle_still_fails() -> None:
    env = _Env()
    env.record(
        GovernedExecutionEvaluationPoint.PRE_MODEL,
        PolicyDecision(action=PolicyAction.ALLOW, reason="ok", policy_rule_id="some.other.pre_model_rule"),
        "unbundled_pre_model",
    )
    with pytest.raises(ExecutionReconstructionIntegrityError, match="policy_bundle_id"):
        env.reconstruct()


def _pre_llm_cases() -> list[tuple[str, dict]]:
    """Every PRE_MODEL rule the engine can return AND an evidence caller can record.

    Recorders at PRE_MODEL: the planner (planning_runner, phase NEXUS_PLANNING, any outcome) and structured
    inference (pre_model_policy_evaluation, no phase, no agent id). Tenant and principal are non-empty by
    the governance identity, so their deny rules are never recorded; the AGENT_STEP rules are returned only to
    PolicyEnforcingLLMRouter, which records no evidence.
    """
    from intergrax.contracts.runtime_policy_context import PreModelPhase, PreModelPolicyContext

    return [
        ("default.pre_llm_allow", {}),
        (
            "reasoning.planner_model_denied",
            {
                "context": PreModelPolicyContext(
                    phase=PreModelPhase.NEXUS_PLANNING, planner_model_id="m", denied_planner_model_ids=("m",)
                )
            },
        ),
        ("default.pre_llm_context", {"message_count": 0}),
        ("default.pre_model_agent_id", {"agent_id": "  "}),
    ]


def _engine_decision(rule_id: str, kwargs: dict, *, bundle=None) -> PolicyDecision:  # noqa: ANN001
    from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine

    engine = RuntimePolicyEngine(admitted_policy_bundle=bundle)
    args = {"tenant_id": _TENANT, "principal_id": "principal", "message_count": 1, **kwargs}
    decision = engine.evaluate_pre_llm(**args)
    assert decision.policy_rule_id == rule_id
    return decision


@pytest.mark.parametrize(("rule_id", "kwargs"), _pre_llm_cases(), ids=[c[0] for c in _pre_llm_cases()])
def test_recordable_pre_model_engine_decisions_reconstruct_as_not_bundle_attested(rule_id: str, kwargs: dict) -> None:
    """A run refused or allowed at PRE_MODEL on a host without a bundle still reconstructs."""
    env = _Env()
    env.record(GovernedExecutionEvaluationPoint.PRE_MODEL, _engine_decision(rule_id, kwargs), "pre_model")
    (item,) = env.reconstruct().policy_decision_provenance
    assert item.policy_rule_id == rule_id
    assert item.policy_bundle_attested is False
    assert (item.policy_bundle_id, item.policy_bundle_version, item.policy_bundle_digest) == ("", "", "")


@pytest.mark.parametrize(("rule_id", "kwargs"), _pre_llm_cases(), ids=[c[0] for c in _pre_llm_cases()])
def test_bound_engine_keeps_the_exact_stamped_identity_on_pre_model(rule_id: str, kwargs: dict) -> None:
    from intergrax.contracts.runtime_policy_bundle import build_immutable_runtime_policy_bundle

    bundle = build_immutable_runtime_policy_bundle(
        bundle_id="bundle-pre-model",
        version="2",
        rules=(),
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    env = _Env()
    env.record(GovernedExecutionEvaluationPoint.PRE_MODEL, _engine_decision(rule_id, kwargs, bundle=bundle), "bound")
    (item,) = env.reconstruct().policy_decision_provenance
    assert item.policy_bundle_attested is True
    assert (item.policy_bundle_id, item.policy_bundle_version, item.policy_bundle_digest) == (
        "bundle-pre-model",
        "2",
        bundle.canonical_digest,
    )


@pytest.mark.parametrize(("rule_id", "kwargs"), _pre_llm_cases(), ids=[c[0] for c in _pre_llm_cases()])
def test_partial_bundle_on_a_registered_pre_model_rule_is_refused_at_the_writer(rule_id: str, kwargs: dict) -> None:
    env = _Env()
    decision = _engine_decision(rule_id, kwargs).model_copy(update={"policy_bundle_id": "only-id"})
    with pytest.raises(ValidationError, match="policy_bundle"):
        env.record(GovernedExecutionEvaluationPoint.PRE_MODEL, decision, "partial")
    assert env.reconstruct().policy_decision_provenance == ()


@pytest.mark.parametrize(
    "rule_id",
    [
        "default.pre_model_tenant",
        "default.pre_model_principal",
        "default.pre_model_agent_step",
        "runtime.agent_model_denied",
        "some.other.pre_model_rule",
    ],
)
def test_unlisted_pre_model_rules_stay_fail_closed(rule_id: str) -> None:
    from intergrax.runtime.observability.reconstruction.bundleless_policy_decisions import (
        is_known_bundleless_decision,
    )

    assert not is_known_bundleless_decision(evaluation_point="pre_model", policy_rule_id=rule_id)
    env = _Env()
    env.record(
        GovernedExecutionEvaluationPoint.PRE_MODEL,
        PolicyDecision(action=PolicyAction.DENY, reason="x", policy_rule_id=rule_id),
        "unlisted",
    )
    with pytest.raises(ExecutionReconstructionIntegrityError, match="policy_bundle_id"):
        env.reconstruct()


def test_pre_model_has_no_wildcard_registry_entry() -> None:
    from intergrax.runtime.observability.reconstruction import bundleless_policy_decisions as mod

    assert ("pre_model", None) not in mod._BUNDLELESS
    assert {r for p, r in mod._BUNDLELESS if p == "pre_model"} == {c[0] for c in _pre_llm_cases()}


def test_listed_point_with_unlisted_rule_still_fails() -> None:
    env = _Env()
    env.record(
        GovernedExecutionEvaluationPoint.TOOL_PLAN_OR_ACCESS,
        PolicyDecision(action=PolicyAction.ALLOW, reason="ok", policy_rule_id="some.other.rule"),
        "other_rule",
    )
    with pytest.raises(ExecutionReconstructionIntegrityError, match="policy_bundle_id"):
        env.reconstruct()


@pytest.mark.parametrize(
    ("update", "missing"),
    [
        ({"policy_bundle_id": "b"}, "policy_bundle_version"),
        ({"policy_bundle_id": "b", "policy_bundle_version": "1"}, "policy_bundle_digest"),
    ],
)
def test_partial_provenance_fails_in_reader(update: dict[str, str], missing: str) -> None:
    from intergrax.contracts.execution_identity import mint_event_id
    from intergrax.contracts.execution_phase import ExecutionPhase
    from intergrax.contracts.runtime_event_type import RuntimeEventType
    from intergrax.runtime.events.runtime_event import RuntimeEvent

    env = _Env()
    payload = {
        "governance_evidence_schema": "governance_decision_evidence.v1",
        "evidence_id": "ev-1",
        "evaluation_point": "tool_plan_or_access",
        "action": "deny",
        "decision": "deny",
        "policy_rule_id": "tool_access_policy.plan",
        "policy_bundle_id": "",
        "policy_bundle_version": "",
        "policy_bundle_digest": "",
        "_position": 1,
        **update,
    }
    env.store.append(
        RuntimeEvent(
            event_id=mint_event_id(),
            tenant_id=_TENANT,
            task_id=env.task_id,
            run_id=env.run_id,
            attempt_id=env.attempt_id,
            execution_id=env.execution_id,
            event_type=RuntimeEventType.POLICY_DECISION,
            phase=ExecutionPhase.STEP_EXECUTION,
            timestamp=datetime(2026, 6, 1, tzinfo=UTC),
            payload=payload,
        ),
        tenant_id=_TENANT,
    )
    with pytest.raises(ExecutionReconstructionIntegrityError, match=missing):
        env.reconstruct()


def test_reference_allowing_root_admission_reconstructs_as_bundleless() -> None:
    """AllowingRuntimeExecutionPolicyAdmission takes no bundle; a host without one records it empty."""
    env = _Env()
    env.record(
        GovernedExecutionEvaluationPoint.ROOT_EXECUTION_ADMISSION,
        PolicyDecision(
            action=PolicyAction.ALLOW,
            reason="runtime_execution_policy_allow",
            policy_rule_id="test.runtime_execution.allow",
        ),
        "root_admission_allow",
    )
    view = env.reconstruct()
    (item,) = view.policy_decision_provenance
    assert item.policy_bundle_attested is False
    assert (item.policy_bundle_id, item.policy_bundle_version, item.policy_bundle_digest) == ("", "", "")


def test_root_admission_with_unlisted_rule_still_fails() -> None:
    env = _Env()
    env.record(
        GovernedExecutionEvaluationPoint.ROOT_EXECUTION_ADMISSION,
        PolicyDecision(action=PolicyAction.ALLOW, reason="ok", policy_rule_id="test.runtime_execution.other"),
        "root_admission_other",
    )
    with pytest.raises(ExecutionReconstructionIntegrityError, match="policy_bundle_id"):
        env.reconstruct()
