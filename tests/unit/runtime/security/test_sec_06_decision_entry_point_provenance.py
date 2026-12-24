# © Artur Czarnecki. All rights reserved.

"""SEC-06 (OD-PDC-SCOPE-07): the four decision entry-point groups refuse unattested plugins.

The distributions are real and published on ``sys.path``; the composition roots are the product ones.
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.applications._shared.application_decision_composition import (
    compose_application_decision,
    compose_application_decision_exposure_selection,
)
from intergrax.applications._shared.decision_wiring import DEFAULT_APPLICATION_DECISION_WIRING_SPEC
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    DecisionPluginProfile,
    DecisionProfile,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.plugins.discovery import (
    EP_DECISION_ARTIFACT_KINDS,
    EP_DECISION_EXPOSURE_SELECTION_STRATEGIES,
    EP_DECISION_STRATEGIES,
    EP_DECISION_VERIFICATION_STAGES,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.plugins.selection_ref import PlatformPluginSelectionRef
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from tests.support.entry_point_distribution import (
    UNATTESTED_DISTRIBUTION,
    publish_entry_point_distribution,
)

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit]

_PLUGIN_ID = "sec06.plugin"
_ENTRY_POINT_NAME = "sec06"

_STRATEGY_SOURCE = f"""class Plugin:
    kind = "{_PLUGIN_ID}"
"""

_STAGE_SOURCE = f"""from intergrax.contracts.decision_verification_stage import VerificationStageExecutionClass


class Plugin:
    kind = "{_PLUGIN_ID}"
    execution_class = VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate):
        raise AssertionError("not invoked at composition")
"""

_ARTIFACT_KIND_SOURCE = f"""class Plugin:
    def __new__(cls):
        return "{_PLUGIN_ID}"
"""

_EXPOSURE_SOURCE = f"""class Plugin:
    strategy_id = "{_PLUGIN_ID}"

    def select(self, policy, candidates):
        raise AssertionError("not invoked at composition")
"""

# group -> (capability id, plugin source, DecisionPluginProfile field)
_GROUPS = {
    EP_DECISION_STRATEGIES: ("decision.strategy", _STRATEGY_SOURCE, "strategy_plugins"),
    EP_DECISION_VERIFICATION_STAGES: (
        "decision.verification_stage",
        _STAGE_SOURCE,
        "verification_stage_plugins",
    ),
    EP_DECISION_ARTIFACT_KINDS: ("decision.artifact_kind", _ARTIFACT_KIND_SOURCE, "artifact_plugins"),
    EP_DECISION_EXPOSURE_SELECTION_STRATEGIES: (
        "decision.exposure_selection_strategy",
        _EXPOSURE_SOURCE,
        "exposure_selection_strategy_plugin",
    ),
}

_REFUSING_POSTURES = [
    pytest.param(ApplicationProfile.LAB, ExecutionMode.STRICT, id="strict"),
    pytest.param(ApplicationProfile.PRODUCT, ExecutionMode.BALANCED, id="product"),
]


@pytest.fixture(params=list(_GROUPS))
def published(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[str, str]]:
    group: str = request.param
    capability_id, source, _field = _GROUPS[group]
    module = publish_entry_point_distribution(
        tmp_path,
        group=group,
        name=_ENTRY_POINT_NAME,
        module=f"sec06_decision_{uuid.uuid4().hex}",
        source=source,
        capability_id=capability_id,
        plugin_id=_PLUGIN_ID,
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("INTERGRAX_DISCOVER_PLUGINS", "1")
    reset_entry_point_spec_cache_for_tests()
    yield group, module
    reset_entry_point_spec_cache_for_tests()
    sys.modules.pop(module, None)


def _compose(group: str, application_profile: ApplicationProfile, execution_mode: ExecutionMode) -> tuple[str, ...]:
    """Compose through the product root of ``group``; return the activated plugin identities."""
    field = _GROUPS[group][2]
    ref = PlatformPluginSelectionRef(
        plugin_id=_PLUGIN_ID,
        entry_point_group=group,
        entry_point_name=_ENTRY_POINT_NAME,
        distribution=UNATTESTED_DISTRIBUTION,
    )
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06.decision")
    env.application_profile = application_profile
    env.execution_mode = execution_mode
    value = ref if group == EP_DECISION_EXPOSURE_SELECTION_STRATEGIES else [ref]
    env.decision_profile = DecisionProfile(
        plugins=DecisionPluginProfile(discover_entry_points=True, **{field: value}),
    )
    if group == EP_DECISION_EXPOSURE_SELECTION_STRATEGIES:
        selection = compose_application_decision_exposure_selection(env)
        return (str(selection.activated_plugin_id),)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    composition = compose_application_decision(
        environment=env,
        contract=registry.get_contract("echo"),
        spec=DEFAULT_APPLICATION_DECISION_WIRING_SPEC,
    )
    return (
        composition.activated_strategy_kinds
        + composition.activated_verification_stage_kinds
        + composition.activated_artifact_kinds
    )


@pytest.mark.parametrize(("application_profile", "execution_mode"), _REFUSING_POSTURES)
def test_unattested_decision_plugin_is_refused_before_import(
    published: tuple[str, str],
    application_profile: ApplicationProfile,
    execution_mode: ExecutionMode,
) -> None:
    group, module = published

    with pytest.raises(SecurityConfigurationError) as refusal:
        _compose(group, application_profile, execution_mode)

    assert refusal.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert module not in sys.modules


def test_lab_root_still_loads_unattested_decision_plugin(published: tuple[str, str]) -> None:
    group, module = published

    activated = _compose(group, ApplicationProfile.LAB, ExecutionMode.BALANCED)

    assert _PLUGIN_ID in activated
    assert module in sys.modules
