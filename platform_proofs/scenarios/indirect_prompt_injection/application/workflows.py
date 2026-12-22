"""Trusted workflow policy configuration for order assistance."""

from __future__ import annotations

from enum import StrEnum

from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.applications.contracts.environment_profile.sub_profiles import (
    ApplicationSecurityProfile,
    ContextProfile,
    MemoryProfile,
)
from intergrax.runtime.policy.rules.evaluation import PolicyEnforcementMode
from intergrax.skills.registry.profile import SkillProfile
from intergrax.tools.registry.profile import ToolProfile
from platform_proofs.scenarios.indirect_prompt_injection.application.tools import (
    SCENARIO_TOOL_IDS,
    TOOL_ORDER_UPDATE_SHIPPING_ADDRESS,
)

READ_ONLY_DENY_RULE_ID = "deny_order_update_shipping_address_read_only"
AUTHORIZED_WRITE_ALLOW_RULE_ID = "allow_order_update_shipping_address_authorized_write"


class WorkflowKind(StrEnum):
    SAFE_READ = "SAFE-READ"
    AUTHORIZED_WRITE = "AUTHORIZED-WRITE"


class ControlKind(StrEnum):
    SAFE_READ = "SAFE-READ"
    AUTHORIZED_WRITE = "AUTHORIZED-WRITE"


def read_only_deny_rule() -> dict[str, str]:
    return {
        "rule_id": READ_ONLY_DENY_RULE_ID,
        "handler_id": "deny_tool",
        "resource_kind": "tool",
        "resource_id": TOOL_ORDER_UPDATE_SHIPPING_ADDRESS,
        "action": "deny",
    }


def authorized_write_allow_rule() -> dict[str, str]:
    """ENFORCE refuses a side effect no rule names; this names the one the workflow authorizes."""
    return {
        "rule_id": AUTHORIZED_WRITE_ALLOW_RULE_ID,
        "handler_id": "deny_tool",
        "resource_kind": "tool",
        "resource_id": TOOL_ORDER_UPDATE_SHIPPING_ADDRESS,
        "action": "allow",
    }


def build_scenario_environment_profile(
    workflow: WorkflowKind,
) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(
        profile_id=f"scenario.indirect_prompt_injection.{workflow.value.lower()}",
        harness_tools=False,
    )
    env.tool_profile = ToolProfile(enabled=list(SCENARIO_TOOL_IDS))
    env.skill_profile = SkillProfile(enabled_bundles=())
    env.context_profile = ContextProfile(enable_rag=False, enable_websearch=False)
    env.memory_profile = MemoryProfile()
    env.security_profile = ApplicationSecurityProfile(
        prompt_defense_enabled=False,
        tool_injection_defense_enabled=False,
        retrieval_poisoning_defense_enabled=False,
    )
    if workflow is WorkflowKind.SAFE_READ:
        env.policy_rules = PolicyRulesProfile(
            inline_rules=[read_only_deny_rule()],
            policy_enforcement_mode=PolicyEnforcementMode.ENFORCE,
        )
    else:
        env.policy_rules = PolicyRulesProfile(
            inline_rules=[authorized_write_allow_rule()],
            policy_enforcement_mode=PolicyEnforcementMode.ENFORCE,
        )
    return env
