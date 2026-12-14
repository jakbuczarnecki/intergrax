# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""
Runtime governance policy engine (architecture §42.11).

Evaluates ``AgentDecision`` and ``ExecutionInterrupt`` against Tier-3 rules.
Use ``PolicyEngine`` facade for unified runtime + replay policy entry (§42.11).
"""

from __future__ import annotations

from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.execution_interrupt import ExecutionInterrupt
from intergrax.contracts.meaningful_side_effect import MeaningfulSideEffectRequest
from intergrax.contracts.meaningful_side_effect_policy import MeaningfulSideEffectPolicyRule
from intergrax.contracts.multi_agent_coordination_governance import (
    MultiAgentCoordinationGovernancePolicyRule,
    MultiAgentCoordinationGovernanceRequest,
)
from intergrax.contracts.physical_delegation_governance import (
    PhysicalDelegationGovernancePolicyRule,
    PhysicalDelegationGovernanceRequest,
)
from intergrax.contracts.runtime_execution_policy_admission import (
    RootExecutionAdmissionPolicyRule,
)
from intergrax.contracts.runtime_policy import EnforcementLevel, PolicyAction, PolicyDecision
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.contracts.runtime_policy_context import (
    AgentDecisionPolicyContext,
    PreModelPhase,
    PreModelPolicyContext,
)

PRE_OUTPUT_EMPTY_RULE_ID = "default.pre_output_empty"


def _meaningful_side_effect_action_rank(action: PolicyAction) -> int:
    """Explicit strictness ordering — aligned with collaborative policy composition."""
    if action is PolicyAction.DENY:
        return 0
    if action is PolicyAction.REQUIRE_HUMAN:
        return 1
    if action is PolicyAction.ESCALATE:
        return 2
    if action is PolicyAction.ALLOW:
        return 3
    return 0


def _meaningful_side_effect_rule_specificity(rule: MeaningfulSideEffectPolicyRule) -> int:
    """Lower is more specific (action match vs wildcard)."""
    return 0 if rule.action is not None else 1


def _normalize_meaningful_side_effect_rule_action(
    rule: MeaningfulSideEffectPolicyRule,
) -> PolicyAction:
    if rule.decision is PolicyAction.MODIFY:
        return PolicyAction.DENY
    return rule.decision


def _root_execution_admission_rule_specificity(rule: RootExecutionAdmissionPolicyRule) -> int:
    return 0 if rule.execution_operation is not None else 1


def _normalize_root_execution_admission_rule_action(
    rule: RootExecutionAdmissionPolicyRule,
) -> PolicyAction:
    if rule.decision is PolicyAction.MODIFY:
        return PolicyAction.DENY
    return rule.decision


def _root_execution_admission_controlling_rule(
    candidates: list[tuple[RootExecutionAdmissionPolicyRule, PolicyAction]],
) -> tuple[RootExecutionAdmissionPolicyRule, PolicyAction]:
    best_rank = min(_meaningful_side_effect_action_rank(action) for _, action in candidates)
    rank_candidates = [pair for pair in candidates if _meaningful_side_effect_action_rank(pair[1]) == best_rank]
    best_specificity = min(_root_execution_admission_rule_specificity(rule) for rule, _ in rank_candidates)
    specific_candidates = [
        pair for pair in rank_candidates if _root_execution_admission_rule_specificity(pair[0]) == best_specificity
    ]
    return min(
        specific_candidates,
        key=lambda pair: (
            1 if pair[0].decision is PolicyAction.MODIFY else 0,
            pair[0].rule_id,
        ),
    )


def _meaningful_side_effect_controlling_rule(
    candidates: list[tuple[MeaningfulSideEffectPolicyRule, PolicyAction]],
) -> tuple[MeaningfulSideEffectPolicyRule, PolicyAction]:
    best_rank = min(_meaningful_side_effect_action_rank(action) for _, action in candidates)
    rank_candidates = [pair for pair in candidates if _meaningful_side_effect_action_rank(pair[1]) == best_rank]
    best_specificity = min(_meaningful_side_effect_rule_specificity(rule) for rule, _ in rank_candidates)
    specific_candidates = [
        pair for pair in rank_candidates if _meaningful_side_effect_rule_specificity(pair[0]) == best_specificity
    ]
    return min(
        specific_candidates,
        key=lambda pair: (
            1 if pair[0].decision is PolicyAction.MODIFY else 0,
            pair[0].rule_id,
        ),
    )


def _multi_agent_coordination_rule_specificity(
    rule: MultiAgentCoordinationGovernancePolicyRule,
) -> int:
    return 0 if rule.execution_mode is not None else 1


def _normalize_multi_agent_coordination_rule_action(
    rule: MultiAgentCoordinationGovernancePolicyRule,
) -> PolicyAction:
    if rule.decision is PolicyAction.MODIFY:
        return PolicyAction.DENY
    return rule.decision


def _physical_delegation_rule_specificity(
    rule: PhysicalDelegationGovernancePolicyRule,
) -> int:
    return 0 if rule.package_id is not None else 1


def _normalize_physical_delegation_rule_action(
    rule: PhysicalDelegationGovernancePolicyRule,
) -> PolicyAction:
    if rule.decision is PolicyAction.MODIFY:
        return PolicyAction.DENY
    return rule.decision


def _physical_delegation_controlling_rule(
    candidates: list[tuple[PhysicalDelegationGovernancePolicyRule, PolicyAction]],
) -> tuple[PhysicalDelegationGovernancePolicyRule, PolicyAction]:
    best_rank = min(_meaningful_side_effect_action_rank(action) for _, action in candidates)
    rank_candidates = [pair for pair in candidates if _meaningful_side_effect_action_rank(pair[1]) == best_rank]
    best_specificity = min(_physical_delegation_rule_specificity(rule) for rule, _ in rank_candidates)
    specific_candidates = [
        pair for pair in rank_candidates if _physical_delegation_rule_specificity(pair[0]) == best_specificity
    ]
    return min(
        specific_candidates,
        key=lambda pair: (
            1 if pair[0].decision is PolicyAction.MODIFY else 0,
            pair[0].rule_id,
        ),
    )


def _multi_agent_coordination_controlling_rule(
    candidates: list[tuple[MultiAgentCoordinationGovernancePolicyRule, PolicyAction]],
) -> tuple[MultiAgentCoordinationGovernancePolicyRule, PolicyAction]:
    best_rank = min(_meaningful_side_effect_action_rank(action) for _, action in candidates)
    rank_candidates = [pair for pair in candidates if _meaningful_side_effect_action_rank(pair[1]) == best_rank]
    best_specificity = min(_multi_agent_coordination_rule_specificity(rule) for rule, _ in rank_candidates)
    specific_candidates = [
        pair for pair in rank_candidates if _multi_agent_coordination_rule_specificity(pair[0]) == best_specificity
    ]
    return min(
        specific_candidates,
        key=lambda pair: (
            1 if pair[0].decision is PolicyAction.MODIFY else 0,
            pair[0].rule_id,
        ),
    )


def _admit_policy_bundle(bundle: ImmutableRuntimePolicyBundle) -> ImmutableRuntimePolicyBundle:
    """Fail closed on a bundle whose identity cannot be recorded or whose digest does not match."""
    if not bundle.bundle_id.strip():
        raise ValueError("bundle_id_must_be_non_empty")
    if not bundle.version.strip():
        raise ValueError("bundle_version_must_be_non_empty")
    if not bundle.canonical_digest:
        return bundle.with_canonical_digest()
    if bundle.canonical_digest != bundle.compute_digest():
        raise ValueError("bundle_canonical_digest_mismatch")
    return bundle


class RuntimePolicyEngine:
    """Rule-based policy evaluation for live task execution."""

    def __init__(
        self,
        *,
        meaningful_side_effect_rules: tuple[MeaningfulSideEffectPolicyRule, ...] = (),
        root_execution_admission_rules: tuple[RootExecutionAdmissionPolicyRule, ...] = (),
        multi_agent_coordination_rules: tuple[
            MultiAgentCoordinationGovernancePolicyRule,
            ...,
        ] = (),
        physical_delegation_rules: tuple[
            PhysicalDelegationGovernancePolicyRule,
            ...,
        ] = (),
        admitted_policy_bundle: ImmutableRuntimePolicyBundle | None = None,
    ) -> None:
        self._admitted_policy_bundle = (
            None if admitted_policy_bundle is None else _admit_policy_bundle(admitted_policy_bundle)
        )
        self._meaningful_side_effect_rules = meaningful_side_effect_rules
        self._root_execution_admission_rules = root_execution_admission_rules
        self._multi_agent_coordination_rules = multi_agent_coordination_rules
        self._physical_delegation_rules = physical_delegation_rules

    def has_root_execution_admission_rules(self) -> bool:
        return bool(self._root_execution_admission_rules)

    def evaluate_root_execution_admission(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        principal_id: str,
        collaborative_authority_scopes: tuple[str, ...],
        execution_operation: str,
        resource_scope: str | None = None,
    ) -> tuple[PolicyDecision, tuple[str, ...] | None]:
        """Authorize worker root execution admission — fail closed when unconfigured."""
        if not self._root_execution_admission_rules:
            return (
                PolicyDecision(
                    action=PolicyAction.DENY,
                    reason="root_execution_admission_unconfigured",
                    enforcement_level=EnforcementLevel.MANDATORY,
                    policy_rule_id="default.root_execution_admission.unconfigured",
                ),
                None,
            )
        if not principal_id.strip():
            return (
                PolicyDecision(
                    action=PolicyAction.DENY,
                    reason="root_execution_admission_principal_missing",
                    enforcement_level=EnforcementLevel.MANDATORY,
                    policy_rule_id="default.root_execution_admission.principal",
                ),
                None,
            )

        applicable: list[tuple[RootExecutionAdmissionPolicyRule, PolicyAction]] = []
        for rule in self._root_execution_admission_rules:
            if rule.execution_operation is not None and rule.execution_operation != execution_operation:
                continue
            applicable.append(
                (rule, _normalize_root_execution_admission_rule_action(rule)),
            )

        if not applicable:
            return (
                PolicyDecision(
                    action=PolicyAction.DENY,
                    reason="root_execution_admission_indeterminate",
                    enforcement_level=EnforcementLevel.MANDATORY,
                    policy_rule_id="default.root_execution_admission.indeterminate",
                    audit_payload={"execution_operation": execution_operation},
                ),
                None,
            )

        controlling_rule, controlling_action = _root_execution_admission_controlling_rule(
            applicable,
        )
        if controlling_action is PolicyAction.DENY and controlling_rule.decision is PolicyAction.MODIFY:
            reason = "root_execution_admission_unsupported_decision"
        else:
            reason = controlling_rule.reason or f"root_execution_admission:{controlling_action.value}"

        approved_scopes: tuple[str, ...] | None = None
        if controlling_action is PolicyAction.ALLOW:
            approved_scopes = controlling_rule.approved_scopes

        return (
            PolicyDecision(
                action=controlling_action,
                reason=reason,
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id=controlling_rule.rule_id,
                audit_payload={
                    "tenant_id": tenant_id,
                    "workspace_id": workspace_id,
                    "principal_id": principal_id,
                    "execution_operation": execution_operation,
                    "resource_scope": resource_scope,
                    "collaborative_authority_scopes": list(collaborative_authority_scopes),
                },
            ),
            approved_scopes,
        )

    def evaluate_multi_agent_coordination(
        self,
        request: MultiAgentCoordinationGovernanceRequest,
    ) -> PolicyDecision:
        """Authorize semantic coordination admission — fail closed when unconfigured."""
        if not self._multi_agent_coordination_rules:
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="multi_agent_coordination_unconfigured",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.multi_agent_coordination.unconfigured",
            )
        if not request.principal.tenant_id.strip():
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="multi_agent_coordination_tenant_missing",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.multi_agent_coordination.tenant",
            )

        applicable: list[tuple[MultiAgentCoordinationGovernancePolicyRule, PolicyAction]] = []
        for rule in self._multi_agent_coordination_rules:
            if rule.execution_mode is not None and rule.execution_mode.value != request.execution_mode.value:
                continue
            applicable.append(
                (rule, _normalize_multi_agent_coordination_rule_action(rule)),
            )

        if not applicable:
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="multi_agent_coordination_indeterminate",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.multi_agent_coordination.indeterminate",
                audit_payload={
                    "intent_id": request.intent_id,
                    "execution_mode": request.execution_mode.value,
                },
            )

        controlling_rule, controlling_action = _multi_agent_coordination_controlling_rule(
            applicable,
        )
        if controlling_action is PolicyAction.DENY and controlling_rule.decision is PolicyAction.MODIFY:
            reason = "multi_agent_coordination_unsupported_decision"
        else:
            reason = controlling_rule.reason or f"multi_agent_coordination:{controlling_action.value}"

        return PolicyDecision(
            action=controlling_action,
            reason=reason,
            enforcement_level=EnforcementLevel.MANDATORY,
            policy_rule_id=controlling_rule.rule_id,
            audit_payload={
                "intent_id": request.intent_id,
                "execution_mode": request.execution_mode.value,
                "contribution_count": len(request.contributions),
                "tenant_id": request.tenant_id,
                "task_scope_id": request.task_scope_id,
            },
        )

    def evaluate_physical_delegation(
        self,
        request: PhysicalDelegationGovernanceRequest,
    ) -> PolicyDecision:
        """Authorize physical delegation admission — fail closed when unconfigured."""
        if not self._physical_delegation_rules:
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="physical_delegation_unconfigured",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.physical_delegation.unconfigured",
            )
        if not request.principal.tenant_id.strip():
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="physical_delegation_tenant_missing",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.physical_delegation.tenant",
            )

        selected_package_id = request.selected_identity.distribution_package_id
        applicable: list[tuple[PhysicalDelegationGovernancePolicyRule, PolicyAction]] = []
        for rule in self._physical_delegation_rules:
            if rule.package_id is not None and rule.package_id != selected_package_id:
                continue
            applicable.append(
                (rule, _normalize_physical_delegation_rule_action(rule)),
            )

        if not applicable:
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="physical_delegation_indeterminate",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.physical_delegation.indeterminate",
                audit_payload={
                    "delegation_id": str(request.delegation_id),
                    "selected_package_id": selected_package_id,
                },
            )

        controlling_rule, controlling_action = _physical_delegation_controlling_rule(
            applicable,
        )
        if controlling_action is PolicyAction.DENY and controlling_rule.decision is PolicyAction.MODIFY:
            reason = "physical_delegation_unsupported_decision"
        else:
            reason = controlling_rule.reason or f"physical_delegation:{controlling_action.value}"

        return PolicyDecision(
            action=controlling_action,
            reason=reason,
            enforcement_level=EnforcementLevel.MANDATORY,
            policy_rule_id=controlling_rule.rule_id,
            audit_payload={
                "delegation_id": str(request.delegation_id),
                "selected_package_id": selected_package_id,
                "tenant_id": request.tenant_id,
                "task_scope_id": str(request.task_scope_id),
            },
        )

    def evaluate_meaningful_side_effect(
        self,
        request: MeaningfulSideEffectRequest,
    ) -> PolicyDecision:
        """Authorize a proposed external side effect — fail closed by default.

        Unlike ``evaluate_decision`` (default allow), missing identity or no
        matching rule yields DENY. Does not execute the side effect.
        A bound engine records the admitted bundle the decision was evaluated under
        (as ``evaluate_pre_llm`` does); an unbound engine stamps none.
        """
        return self._stamp_admitted_bundle(self._evaluate_meaningful_side_effect_rules(request))

    def _stamp_admitted_bundle(self, decision: PolicyDecision) -> PolicyDecision:
        bundle = self._admitted_policy_bundle
        if bundle is None:
            return decision
        return decision.model_copy(
            update={
                "policy_bundle_id": bundle.bundle_id,
                "policy_bundle_version": bundle.version,
                "policy_bundle_digest": bundle.canonical_digest,
            },
        )

    def _evaluate_meaningful_side_effect_rules(
        self,
        request: MeaningfulSideEffectRequest,
    ) -> PolicyDecision:
        if not (request.task_id or "").strip() or not (request.run_id or "").strip():
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="meaningful_side_effect_identity_missing",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.meaningful_side_effect.identity",
                audit_payload={
                    "action": request.action,
                    "task_id": request.task_id,
                    "run_id": request.run_id,
                },
            )
        if not (request.principal_id or "").strip():
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="meaningful_side_effect_principal_missing",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.meaningful_side_effect.principal",
                audit_payload={"action": request.action},
            )

        applicable: list[tuple[MeaningfulSideEffectPolicyRule, PolicyAction]] = []
        for rule in self._meaningful_side_effect_rules:
            if rule.action is not None and rule.action != request.action:
                continue
            applicable.append(
                (rule, _normalize_meaningful_side_effect_rule_action(rule)),
            )

        if not applicable:
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="meaningful_side_effect_indeterminate",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.meaningful_side_effect.indeterminate",
                audit_payload={
                    "action": request.action,
                    "kinds": [k.value for k in request.kinds],
                },
            )

        controlling_rule, controlling_action = _meaningful_side_effect_controlling_rule(
            applicable,
        )
        matched_rule_ids = [rule.rule_id for rule, _ in applicable]
        if controlling_action is PolicyAction.DENY and controlling_rule.decision is PolicyAction.MODIFY:
            reason = "meaningful_side_effect_unsupported_decision"
        else:
            reason = controlling_rule.reason or f"meaningful_side_effect:{controlling_action.value}"

        return PolicyDecision(
            action=controlling_action,
            reason=reason,
            enforcement_level=EnforcementLevel.MANDATORY,
            policy_rule_id=controlling_rule.rule_id,
            audit_payload={
                "action": request.action,
                "kinds": [k.value for k in request.kinds],
                "external_target": request.external_target,
                "matched_rule_ids": matched_rule_ids,
                "resolution_reason": "conservative_precedence",
            },
        )

    def evaluate_decision(
        self,
        decision: AgentDecision,
        *,
        context: AgentDecisionPolicyContext | None = None,
    ) -> PolicyDecision:
        ctx = context or AgentDecisionPolicyContext()
        if decision.type == AgentDecisionType.INTERRUPT and decision.severity.value == "critical":
            if ctx.require_human_on_critical:
                return PolicyDecision(
                    action=PolicyAction.REQUIRE_HUMAN,
                    reason="critical_interrupt_requires_human",
                    enforcement_level=EnforcementLevel.MANDATORY,
                    policy_rule_id="default.critical_interrupt",
                )
        if decision.type == AgentDecisionType.COMPLETE and ctx.has_unresolved_critical_interrupt:
            return PolicyDecision(
                action=PolicyAction.REQUIRE_HUMAN,
                reason="unresolved_critical_interrupt",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.block_complete_on_critical",
            )
        return PolicyDecision(
            action=PolicyAction.ALLOW,
            reason="default_allow",
            policy_rule_id="default.allow",
        )

    def evaluate_pre_llm(
        self,
        *,
        tenant_id: str,
        principal_id: str,
        agent_id: str | None = None,
        message_count: int,
        context: PreModelPolicyContext | None = None,
    ) -> PolicyDecision:
        """PRE_MODEL permission evaluation (strategy-neutral).

        ``principal_id`` is the governance permission subject (required, non-empty).
        ``agent_id`` is an optional agent roster / definition identity — not a principal.
        A bound engine records the admitted bundle the decision was evaluated under;
        it does not claim that a bundle rule matched.
        """
        decision = self._evaluate_pre_llm_rules(
            tenant_id=tenant_id,
            principal_id=principal_id,
            agent_id=agent_id,
            message_count=message_count,
            context=context,
        )
        return self._stamp_admitted_bundle(decision)

    def _evaluate_pre_llm_rules(
        self,
        *,
        tenant_id: str,
        principal_id: str,
        agent_id: str | None,
        message_count: int,
        context: PreModelPolicyContext | None,
    ) -> PolicyDecision:
        ctx = context or PreModelPolicyContext()
        if not tenant_id.strip():
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="pre_model_tenant_missing",
                policy_rule_id="default.pre_model_tenant",
            )
        if not principal_id.strip():
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="pre_model_principal_missing",
                policy_rule_id="default.pre_model_principal",
            )
        if agent_id is not None and not agent_id.strip():
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="pre_model_agent_id_empty",
                policy_rule_id="default.pre_model_agent_id",
            )
        roster_agent_id = agent_id.strip() if agent_id is not None else None
        if ctx.phase is PreModelPhase.AGENT_STEP and not roster_agent_id:
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="pre_model_agent_step_agent_missing",
                policy_rule_id="default.pre_model_agent_step",
            )
        if message_count < 1:
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="pre_llm_empty_context",
                policy_rule_id="default.pre_llm_context",
            )
        if ctx.phase is PreModelPhase.NEXUS_PLANNING:
            planner_model_id = ctx.planner_model_id.strip()
            denied = {item.strip() for item in ctx.denied_planner_model_ids if item.strip()}
            if planner_model_id and planner_model_id in denied:
                return PolicyDecision(
                    action=PolicyAction.DENY,
                    reason="planner_model_denied",
                    policy_rule_id="reasoning.planner_model_denied",
                    audit_payload={
                        "tenant_id": tenant_id,
                        "planner_model_id": planner_model_id,
                    },
                )
        if ctx.phase is PreModelPhase.AGENT_STEP and roster_agent_id:
            model_id = ctx.model_id.strip()
            denied = {item.strip() for item in ctx.denied_model_ids if item.strip()}
            if model_id and model_id in denied:
                return PolicyDecision(
                    action=PolicyAction.DENY,
                    reason="agent_model_denied",
                    policy_rule_id="runtime.agent_model_denied",
                    audit_payload={
                        "tenant_id": tenant_id,
                        "principal_id": principal_id,
                        "agent_id": roster_agent_id,
                        "model_id": model_id,
                    },
                )
        return PolicyDecision(
            action=PolicyAction.ALLOW,
            reason="pre_llm_default_allow",
            policy_rule_id="default.pre_llm_allow",
            audit_payload={
                "tenant_id": tenant_id,
                "principal_id": principal_id,
                "agent_id": roster_agent_id,
            },
        )

    def evaluate_pre_output(
        self,
        *,
        tenant_id: str,
        agent_id: str,
        output_chars: int,
    ) -> PolicyDecision:
        if output_chars <= 0:
            return PolicyDecision(
                action=PolicyAction.DENY,
                reason="pre_output_empty",
                policy_rule_id=PRE_OUTPUT_EMPTY_RULE_ID,
            )
        return PolicyDecision(
            action=PolicyAction.ALLOW,
            reason="pre_output_default_allow",
            policy_rule_id="default.pre_output_allow",
            audit_payload={"tenant_id": tenant_id, "agent_id": agent_id},
        )

    def evaluate_interrupt(self, interrupt: ExecutionInterrupt) -> PolicyDecision:
        if interrupt.blocking:
            return PolicyDecision(
                action=PolicyAction.REQUIRE_HUMAN,
                reason=f"blocking_interrupt:{interrupt.interrupt_type.value}",
                enforcement_level=EnforcementLevel.MANDATORY,
                policy_rule_id="default.blocking_interrupt",
                audit_payload={"interrupt_id": interrupt.interrupt_id},
            )
        return PolicyDecision(
            action=PolicyAction.ALLOW,
            reason="non_blocking_interrupt",
            policy_rule_id="default.non_blocking_interrupt",
        )
