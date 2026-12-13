# © Artur Czarnecki. All rights reserved.

"""Refuse declared profile values that have no production consumer (NT-13, Q-WB-03 / KR-35).

Three Tier-3-only profile values are accepted by the model but no production host composes the module that
reads them. On a fail-closed (strict / product) composition a value that asks for the capability is refused with
a typed error naming the field, until a host composes its consumer. The neutral value stays valid, and the
laboratory posture is unchanged.
"""

from __future__ import annotations

from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.delegated_invocation_correlation import (
    DelegatedInvocationCorrelationDurabilityMode,
)

DELEGATED_CORRELATION_FIELD = "ReliabilityProfile.delegated_invocation_correlation_durability"
TENANT_FAIRNESS_QUOTAS_FIELD = "CostProfile.tenant_fairness_quotas_enabled"
BUSINESS_OUTCOME_WEBHOOK_FIELD = "AdaptiveProfile.business_outcome_webhook"


class UnconsumedProfileValueError(ValueError):
    """A strict composition declared a profile value that no production host consumes."""

    def __init__(self, fields: tuple[str, ...]) -> None:
        self.fields = fields
        super().__init__(
            "strict composition refuses profile values without a production consumer: "
            + ", ".join(fields)
            + "; use the neutral value until a host composes the consumer"
        )


def unconsumed_profile_fields(env: ApplicationEnvironmentProfile) -> tuple[str, ...]:
    """Names of the declared values that ask for a capability no production host consumes."""
    fields: list[str] = []
    mode = env.reliability_profile.delegated_invocation_correlation_durability
    # NON_DURABLE_TEST (the lab default) declares no durability, so it asks for nothing; only REQUIRED does.
    if mode is DelegatedInvocationCorrelationDurabilityMode.REQUIRED:
        fields.append(DELEGATED_CORRELATION_FIELD)
    if env.cost_profile.tenant_fairness_quotas_enabled:
        fields.append(TENANT_FAIRNESS_QUOTAS_FIELD)
    webhook = env.adaptive_profile.business_outcome_webhook
    if webhook is not None and webhook.enabled:
        fields.append(BUSINESS_OUTCOME_WEBHOOK_FIELD)
    return tuple(fields)


def assert_profile_values_have_a_consumer(env: ApplicationEnvironmentProfile) -> None:
    """Raise ``UnconsumedProfileValueError`` on a fail-closed composition that asks for an unconsumed value."""
    if not wiring_fails_closed(env):
        return
    fields = unconsumed_profile_fields(env)
    if fields:
        raise UnconsumedProfileValueError(fields)


__all__ = [
    "BUSINESS_OUTCOME_WEBHOOK_FIELD",
    "DELEGATED_CORRELATION_FIELD",
    "TENANT_FAIRNESS_QUOTAS_FIELD",
    "UnconsumedProfileValueError",
    "assert_profile_values_have_a_consumer",
    "unconsumed_profile_fields",
]
