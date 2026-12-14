# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Closed registry of policy decisions that are produced without a policy bundle.

Some runtime decisions are not evaluated by an admitted ``ImmutableRuntimePolicyBundle``:
access-list plans, declarative tool-invocation rules, engine default rules and the plain
post-run evaluation. Their writers leave bundle provenance empty on purpose (never
fabricated). Reconstruction may accept an all-empty bundle triple only for a pair listed
here and then marks the projection as not bundle-attested. Any other decision with a
missing bundle, and any partial bundle identity, remains an integrity error.
"""

from __future__ import annotations

from intergrax.contracts.governed_execution_governance_evidence import (
    GovernedExecutionEvaluationPoint as _Point,
)

# (evaluation_point value, policy_rule_id); ``None`` rule id = every rule at that point.
_BUNDLELESS: frozenset[tuple[str, str | None]] = frozenset(
    {
        # Access-list decision of the tool plan: no bundle takes part.
        (_Point.TOOL_PLAN_OR_ACCESS.value, "tool_access_policy.plan"),
        # Declarative rule enforcement: rule ids come from the declarative rule set.
        (_Point.TOOL_INVOCATION_POLICY.value, None),
        # Root execution admission by the reference allowing adapter
        # (AllowingRuntimeExecutionPolicyAdmission, runtime_execution_policy_admission.py): it
        # takes no bundle, so a host composed without an admitted bundle records it bundle-less.
        # With an admitted bundle the admission service stamps the real identity instead.
        (_Point.ROOT_EXECUTION_ADMISSION.value, "test.runtime_execution.allow"),
        # Plain (non bundle-attested) post-run evaluation.
        (_Point.POST_RUN.value, "post_run.governance_evaluation"),
        # PRE_MODEL engine rules (RuntimePolicyEngine.evaluate_pre_llm) that evidence callers record
        # (planner: planning_runner; structured inference: pre_model_policy_evaluation). The engine returns
        # them without a bundle unless it is bound to an admitted one, which then stamps the exact identity.
        # Not listed because never recorded: default.pre_model_tenant / default.pre_model_principal (the
        # governance identity guarantees both non-empty), default.pre_model_agent_step and
        # runtime.agent_model_denied (AGENT_STEP phase, only PolicyEnforcingLLMRouter, which records none).
        (_Point.PRE_MODEL.value, "default.pre_llm_allow"),
        (_Point.PRE_MODEL.value, "default.pre_llm_context"),
        (_Point.PRE_MODEL.value, "default.pre_model_agent_id"),
        (_Point.PRE_MODEL.value, "reasoning.planner_model_denied"),
        # Engine default rules, evaluated without a bundle.
        (_Point.PRE_OUTPUT.value, "default.pre_output_empty"),
        (_Point.PRE_OUTPUT.value, "default.pre_output_allow"),
        (_Point.PRE_OUTPUT.value, "kernel.post_allow"),
        (_Point.PRE_OUTPUT.value, "kernel.missing_policy_engine"),
        (_Point.PRE_OUTPUT.value, "kernel.permissive_missing_policy"),
        (_Point.AGENT_DECISION.value, "default.allow"),
        (_Point.AGENT_DECISION.value, "default.block_complete_on_critical"),
        (_Point.AGENT_DECISION.value, "default.critical_interrupt"),
        (_Point.AGENT_DECISION.value, "orchestration.allow_dynamic_replan"),
        (_Point.AGENT_DECISION.value, "modify_plan_not_supported"),
        (_Point.INTERRUPT.value, "default.blocking_interrupt"),
        (_Point.INTERRUPT.value, "default.non_blocking_interrupt"),
        (_Point.INTERRUPT.value, "default.interrupt_budget"),
        # Collaborative Work classification refusals: no operation profile, so no bundle takes part.
        (_Point.MEANINGFUL_SIDE_EFFECT.value, "collaborative_work.operation_profile.missing"),
        (_Point.MEANINGFUL_SIDE_EFFECT.value, "collaborative_work.operation_profile.inactive"),
        # Canonical inner enforcement refusal (MeaningfulSideEffectAuthorizationBoundary): the inner
        # guard refuses before any gate or bundle is consulted.
        (_Point.MEANINGFUL_SIDE_EFFECT.value, "platform.canonical_inner_enforcement"),
        # Gate refusal for a missing resource scope: returned before the runtime policy layer runs.
        (_Point.MEANINGFUL_SIDE_EFFECT.value, "collaborative_work.enforcement.resource_required_missing"),
        # Gate refusal for a runtime request that does not match the trusted identity: returned before
        # the runtime policy layer runs.
        (_Point.MEANINGFUL_SIDE_EFFECT.value, "collaborative_work.enforcement.runtime_identity_mismatch"),
    }
)

# Writer-controlled ``reason_code`` values (not tenant-authored): a collaborative layer or the composition
# boundary produced the decision, so no runtime bundle took part. Workspace and
# resource rule ids are tenant-authored and cannot be listed, so this marker, never the rule id, makes
# such an empty bundle acceptable. Accepted at the meaningful side effect evaluation point only.
_COLLABORATIVE_DECIDED_BY = frozenset(
    "collaborative_work.decided_by." + layer
    for layer in (
        "collaborative_authority",
        "workspace_policy",
        "resource_policy",
        "composition",
    )
)


def is_known_bundleless_decision(*, evaluation_point: str, policy_rule_id: str, reason_code: str = "") -> bool:
    point = evaluation_point.strip().lower()
    rule = policy_rule_id.strip()
    if point == _Point.MEANINGFUL_SIDE_EFFECT.value and reason_code.strip() in _COLLABORATIVE_DECIDED_BY:
        return True
    return (point, rule) in _BUNDLELESS or (point, None) in _BUNDLELESS


__all__ = ["is_known_bundleless_decision"]
