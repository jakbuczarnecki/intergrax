# © Artur Czarnecki. All rights reserved.
"""NT-WF-A01..A04: STRICT/PRODUCT hosts never wire an unscoped evaluation registry."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.evaluation_assembly_resolver import (
    EvaluationAssemblyError,
    assert_evaluation_assembly_valid,
)
from intergrax.applications._shared.evaluation_wiring import wire_application_evaluation
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import EvaluationProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.runtime.architecture.online_evaluation_models import (
    OnlineEvaluationMode,
    OnlineEvaluationObservation,
)

pytestmark = pytest.mark.unit


def _env(posture: dict[str, object]) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="wf.tenant.evaluation")
    return env.model_copy(
        update={
            "meta": env.meta.model_copy(update=posture),
            "evaluation_profile": EvaluationProfile(
                shadow_eval_enabled=True,
                online_registry_enabled=True,
            ),
        }
    )


@pytest.mark.parametrize(
    "posture",
    [{"execution_mode": ExecutionMode.STRICT}, {"application_profile": ApplicationProfile.PRODUCT}],
    ids=["strict", "product"],
)
@pytest.mark.parametrize("tenant_id", [None, "", "   "])
def test_fail_closed_host_without_tenant_refused(posture: dict[str, object], tenant_id: str | None) -> None:
    env = _env(posture)
    # Blank ids are refused by the scoped registry (ValueError), None by the assembly gate.
    with pytest.raises((ValueError, EvaluationAssemblyError), match="tenant"):
        assert_evaluation_assembly_valid(wire_application_evaluation(env, tenant_id=tenant_id), env)


def test_observation_without_tenant_is_bound_to_host_tenant() -> None:
    env = _env({"execution_mode": ExecutionMode.STRICT})
    host = wire_application_evaluation(env, tenant_id="tenant-alpha").registry
    other = wire_application_evaluation(env, tenant_id="tenant-beta").registry
    assert host is not None and other is not None
    host.clear()
    host.append(
        OnlineEvaluationObservation(
            observation_id="wf-obs-1",
            run_id="run-1",
            agent_id="agent-1",
            mode=OnlineEvaluationMode.SHADOW,
            scenario_id="scenario-a",
            passed=True,
            score=0.5,
        )
    )
    assert [item.tenant_id for item in host.list_observations()] == ["tenant-alpha"]
    assert "wf-obs-1" not in {item.observation_id for item in other.list_observations()}
    host.clear()
