# © Artur Czarnecki. All rights reserved.

import pytest
from intergrax.applications._shared.agent_runtime_governance_wiring import (
    AgentRuntimeGovernanceMaterializationError,
)
from intergrax.applications._shared.application_composition_context import (
    composition_for_factory_context,
)
from intergrax.applications._shared.declarative_tool_wiring import (
    build_declarative_invoker_for_application_host,
    build_declarative_invoker_from_tool_wiring,
)
from intergrax.applications._shared.tool_wiring import ApplicationToolWiring
from intergrax.applications._shared.wiring import build_application_registry
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.skills.contracts.skill_profile import SkillProfile
from intergrax.tools.contracts.tool_profile import ToolProfile
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_build_declarative_invoker_returns_none_when_tools_disabled() -> None:
    wiring = ApplicationToolWiring(
        profile=ToolProfile(enabled=False),
        wiring_context=ToolWiringContext(),
        registry=ToolRegistry(),
    )
    assert build_declarative_invoker_from_tool_wiring(wiring) is None


def test_build_declarative_invoker_fail_closed_without_governance_in_production_mode() -> None:
    wiring = ApplicationToolWiring(
        profile=ToolProfile(enabled=["read_file"]),
        wiring_context=ToolWiringContext(),
        registry=ToolRegistry(),
    )
    with pytest.raises(AgentRuntimeGovernanceMaterializationError):
        build_declarative_invoker_from_tool_wiring(wiring, production_mode=True)


def test_build_declarative_invoker_for_application_host_skips_governance_when_tools_disabled() -> None:
    manifest = ApplicationManifest.lab(
        app_id="decl_skip_gov",
        name="Decl Skip Gov",
        route_prefix="/v1/decl_skip_gov",
        env_prefix="DECL_SKIP_GOV_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    build_ctx = ApplicationBuildContext.for_manifest(manifest)
    composition = composition_for_factory_context(
        build_ctx,
        policy_bundle=RuntimePolicyBundle(),
        skill_profile=SkillProfile(enabled_bundles=["harness"]),
    )
    registry = build_application_registry(manifest, build_ctx, composition=composition)
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="decl_skip_gov.strict").model_copy(
        update={"execution_mode": ExecutionMode.STRICT},
    )
    wiring = ApplicationToolWiring(
        profile=ToolProfile(enabled=False),
        wiring_context=ToolWiringContext(),
        registry=ToolRegistry(),
    )
    assert (
        build_declarative_invoker_for_application_host(
            wiring,
            env,
            manifest=manifest,
            agent_registry=registry,
            tenant_id="   ",
        )
        is None
    )


class _SideEffectPort:
    def authorize(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("not reached by these tests")


def _wiring() -> ApplicationToolWiring:
    return ApplicationToolWiring(
        profile=ToolProfile(enabled=["read_file"]),
        wiring_context=ToolWiringContext(),
        registry=ToolRegistry(),
    )


def test_build_declarative_invoker_carries_the_bundle_only_with_a_side_effect_port() -> None:
    bundle = RuntimePolicyBundle()
    invoker = build_declarative_invoker_from_tool_wiring(
        _wiring(),
        policy_bundle=bundle,
        meaningful_side_effect_authorization=_SideEffectPort(),  # type: ignore[arg-type]
    )
    assert invoker is not None
    assert invoker.policy_bundle is bundle


def test_build_declarative_invoker_without_a_bundle_invents_none() -> None:
    invoker = build_declarative_invoker_from_tool_wiring(
        _wiring(),
        meaningful_side_effect_authorization=_SideEffectPort(),  # type: ignore[arg-type]
    )
    assert invoker is not None
    assert invoker.policy_bundle is None


def test_non_strict_composition_without_the_port_drops_the_bundle_and_refuses_side_effect_tool() -> None:
    import dataclasses

    from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
    from intergrax.runtime.policy.declarative_enforcer import resolve_declarative_policy_enforcer
    from intergrax.runtime.policy.declarative_tool_authorization_gate import (
        require_meaningful_side_effect_authorization,
    )
    from intergrax.runtime.policy.side_effect_authorization_errors import (
        MeaningfulSideEffectAuthorizationRequiredError,
        SideEffectAuthorizationFailureReason,
    )
    from pydantic import BaseModel
    from testing_support.builder import tools_agent_make_contract

    class _Model(BaseModel):
        value: int = 1

    invoker = build_declarative_invoker_from_tool_wiring(
        _wiring(),
        policy_bundle=RuntimePolicyBundle(),
        meaningful_side_effect_authorization=None,
        production_mode=False,
    )
    assert invoker is not None
    assert invoker.policy_bundle is None
    state = invoker._runtime_state(  # noqa: SLF001 - wiring verification
        tenant_id="t1",
        run_id=str(mint_run_id()),
        task_id=str(mint_task_id()),
        agent_id="agent-a",
        user_id="",
    )
    assert state.context.config.policy_bundle is None
    contract = dataclasses.replace(tools_agent_make_contract("probe.delete", _Model, _Model), side_effects=True)
    with pytest.raises(MeaningfulSideEffectAuthorizationRequiredError) as refused:
        require_meaningful_side_effect_authorization(
            contract=contract,
            enforcer=resolve_declarative_policy_enforcer(state),
            run_id=state.run_id,
            agent_id="agent-a",
        )
    assert refused.value.reason is SideEffectAuthorizationFailureReason.NOT_CONFIGURED
