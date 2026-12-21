# © Artur Czarnecki. All rights reserved.

from intergrax.skills.core.contracts import SkillManifest, SkillRiskTier

PLATFORM_CONCIERGE = SkillManifest(
    skill_id="platform.concierge",
    version="1.0.0",
    description=("Intergrax assistant hub: retrieval, web evidence, session memory, and skill introspection."),
    tool_ids=("rag.retrieve", "websearch.query", "memory.read", "skill.resolve"),
    prompt_instruction_ids=("platform.concierge.system",),
    policy_fragment_id=None,
    risk_tier=SkillRiskTier.MEDIUM,
    tags=("platform", "concierge", "assistant"),
)

PLATFORM_SECRETS_FLAGS = SkillManifest(
    skill_id="platform.secrets_flags",
    version="1.0.0",
    description="Secret presence checks (never values) and feature-flag evaluation for governed platform agents.",
    tool_ids=("platform.get_secret", "platform.evaluate_feature_flag"),
    prompt_instruction_ids=("platform.secrets_flags.system",),
    policy_fragment_id=None,
    risk_tier=SkillRiskTier.HIGH,
    tags=("platform", "secrets", "feature_flags"),
)

PLATFORM_CICD_INSPECTOR = SkillManifest(
    skill_id="platform.cicd_inspector",
    version="1.0.0",
    description="CI/CD inspection: list workflow runs, fetch run details, and list check suites.",
    tool_ids=(
        "platform.list_workflow_runs",
        "platform.get_workflow_run",
        "platform.list_check_suites",
    ),
    prompt_instruction_ids=("platform.cicd_inspector.system",),
    policy_fragment_id=None,
    risk_tier=SkillRiskTier.MEDIUM,
    tags=("platform", "cicd", "inspector"),
)

PLATFORM_SECRET_ADMIN = SkillManifest(
    skill_id="platform.secret_admin",
    version="1.0.0",
    description="Secret lifecycle admin: put, delete, and check presence of runtime secrets (never their values).",
    tool_ids=("platform.put_secret", "platform.delete_secret", "platform.get_secret"),
    prompt_instruction_ids=("platform.secret_admin.system",),
    policy_fragment_id=None,
    risk_tier=SkillRiskTier.HIGH,
    tags=("platform", "secrets", "admin"),
)


PLATFORM_WORKFLOW_CANCEL = SkillManifest(
    skill_id="platform.workflow_cancel",
    version="1.0.0",
    description="CI workflow cancellation: cancel run, fetch details, list runs.",
    tool_ids=("platform.cancel_workflow_run", "platform.get_workflow_run", "platform.list_workflow_runs"),
    prompt_instruction_ids=("platform.workflow_cancel.system",),
    policy_fragment_id=None,
    risk_tier=SkillRiskTier.HIGH,
    tags=("platform", "workflow", "cancel"),
)

PLATFORM_RUNBOOK_HUB = SkillManifest(
    skill_id="platform.runbook_hub",
    version="1.0.0",
    description="Platform hub: skill resolve, agent roster, and retrieval.",
    tool_ids=("skill.resolve", "agent.list_agents", "rag.retrieve"),
    prompt_instruction_ids=("platform.runbook_hub.system",),
    policy_fragment_id=None,
    risk_tier=SkillRiskTier.LOW,
    tags=("platform", "runbook", "hub"),
)


PLATFORM_FLAG_ROLLOUT = SkillManifest(
    skill_id="platform.flag_rollout",
    version="1.0.0",
    description="Feature-flag rollout with metrics probe and notify.",
    tool_ids=("platform.evaluate_feature_flag", "notify.send", "metrics.query_instant"),
    prompt_instruction_ids=("platform.flag_rollout.system",),
    policy_fragment_id=None,
    risk_tier=SkillRiskTier.MEDIUM,
    tags=("platform", "flag", "rollout"),
)


PLATFORM_DEPLOY_INSPECTOR = SkillManifest(
    skill_id="platform.deploy_inspector",
    version="1.0.0",
    description="Deploy inspection: workflow runs, check suites, and logs.",
    tool_ids=("platform.list_workflow_runs", "platform.list_check_suites", "logs.search"),
    prompt_instruction_ids=("platform.deploy_inspector.system",),
    policy_fragment_id=None,
    risk_tier=SkillRiskTier.MEDIUM,
    tags=("platform", "deploy", "inspector"),
)
