# © Artur Czarnecki. All rights reserved.

"""Qualified host authority for tests that materialize through strict GCA factory injection."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.runtime_policy_bundle import (
    ImmutableRuntimePolicyBundle,
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)

from governed_contractor_application.host.environment_profile import (
    build_governed_contractor_environment_profile,
)
from governed_contractor_application.host.settings import GovernedContractorBackendSettings


def strict_host_environment() -> ApplicationEnvironmentProfile:
    environment = build_governed_contractor_environment_profile(GovernedContractorBackendSettings.from_env())
    return environment.model_copy(
        update={
            "reliability_profile": environment.reliability_profile.model_copy(
                update={
                    "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration(
                        "strict-injection-tool",
                    ),
                },
            ),
        },
    )


def strict_host_policy_bundle() -> ImmutableRuntimePolicyBundle:
    return build_immutable_runtime_policy_bundle(
        bundle_id="gca-strict-host",
        version="1.0.0",
        rules=(PolicyBundleRule(rule_id="r1", description="allow", effect="allow"),),
        issued_at=datetime(2026, 7, 20, 12, 0, 0, tzinfo=UTC),
    )


def strict_host_authorization_boundary() -> MeaningfulSideEffectAuthorizationBoundary:
    return MagicMock(spec=MeaningfulSideEffectAuthorizationBoundary)
