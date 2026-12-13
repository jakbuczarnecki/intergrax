# © Artur Czarnecki. All rights reserved.

"""NT-13 / Q-WB-03 (KR-35): a strict composition refuses a value that asks for an unconsumed capability."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications._shared.unconsumed_profile_value_admission import (
    BUSINESS_OUTCOME_WEBHOOK_FIELD,
    DELEGATED_CORRELATION_FIELD,
    TENANT_FAIRNESS_QUOTAS_FIELD,
    UnconsumedProfileValueError,
    assert_profile_values_have_a_consumer,
)
from intergrax.applications.contracts.business_outcome_webhook import BusinessOutcomeWebhookConfig
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.delegated_invocation_correlation import (
    DelegatedInvocationCorrelationDurabilityMode,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _with(env: ApplicationEnvironmentProfile, **updates: object) -> ApplicationEnvironmentProfile:
    reliability = {k: v for k, v in updates.items() if k == "delegated_invocation_correlation_durability"}
    cost = {k: v for k, v in updates.items() if k == "tenant_fairness_quotas_enabled"}
    adaptive = {k: v for k, v in updates.items() if k == "business_outcome_webhook"}
    if reliability:
        env.reliability_profile = env.reliability_profile.model_copy(update=reliability)
    if cost:
        env.cost_profile = env.cost_profile.model_copy(update=cost)
    if adaptive:
        env.adaptive_profile = env.adaptive_profile.model_copy(update=adaptive)
    return env


@pytest.mark.parametrize(
    ("updates", "field"),
    [
        (
            {"delegated_invocation_correlation_durability": DelegatedInvocationCorrelationDurabilityMode.REQUIRED},
            DELEGATED_CORRELATION_FIELD,
        ),
        (
            {
                "delegated_invocation_correlation_durability": (
                    DelegatedInvocationCorrelationDurabilityMode.NON_DURABLE_TEST
                )
            },
            DELEGATED_CORRELATION_FIELD,
        ),
        ({"tenant_fairness_quotas_enabled": True}, TENANT_FAIRNESS_QUOTAS_FIELD),
        ({"business_outcome_webhook": BusinessOutcomeWebhookConfig(enabled=True)}, BUSINESS_OUTCOME_WEBHOOK_FIELD),
    ],
)
def test_product_composition_refuses_the_value_and_names_the_field(updates: dict[str, object], field: str) -> None:
    env = _with(ApplicationEnvironmentProfile.product_defaults(), **updates)
    with pytest.raises(UnconsumedProfileValueError, match=field) as raised:
        assert_profile_values_have_a_consumer(env)
    assert raised.value.fields == (field,)


def test_wire_application_environment_refuses_before_composing_anything() -> None:
    env = _with(ApplicationEnvironmentProfile.product_defaults(), tenant_fairness_quotas_enabled=True)
    with pytest.raises(UnconsumedProfileValueError, match=TENANT_FAIRNESS_QUOTAS_FIELD):
        wire_application_environment(object(), env)  # type: ignore[arg-type]


def test_strict_execution_mode_refuses_too() -> None:
    env = _with(ApplicationEnvironmentProfile.harness_production_defaults(), tenant_fairness_quotas_enabled=True)
    with pytest.raises(UnconsumedProfileValueError):
        assert_profile_values_have_a_consumer(env)


def test_neutral_values_stay_valid_on_a_product_composition() -> None:
    env = _with(
        ApplicationEnvironmentProfile.product_defaults(),
        delegated_invocation_correlation_durability=DelegatedInvocationCorrelationDurabilityMode.DISABLED,
        tenant_fairness_quotas_enabled=False,
        business_outcome_webhook=BusinessOutcomeWebhookConfig(enabled=False),
    )
    assert_profile_values_have_a_consumer(env)


def test_laboratory_posture_is_unchanged() -> None:
    env = _with(
        ApplicationEnvironmentProfile.lab_defaults(),
        delegated_invocation_correlation_durability=DelegatedInvocationCorrelationDurabilityMode.REQUIRED,
        tenant_fairness_quotas_enabled=True,
        business_outcome_webhook=BusinessOutcomeWebhookConfig(enabled=True),
    )
    assert_profile_values_have_a_consumer(env)


@pytest.mark.parametrize(
    "build",
    [ApplicationEnvironmentProfile.product_defaults, ApplicationEnvironmentProfile.harness_production_defaults],
)
def test_shipped_strict_presets_request_no_unconsumed_value(build: Callable[[], ApplicationEnvironmentProfile]) -> None:
    assert_profile_values_have_a_consumer(build())
