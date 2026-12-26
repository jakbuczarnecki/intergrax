# © Artur Czarnecki. All rights reserved.

"""Validate and wire ApplicationRecoveryContract (APP-EVOL-5 · §49.5)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.application_recovery_contract import (
    APPLICATION_RECOVERY_CONTRACT_KEY,
    ApplicationRecoveryContract,
    CorruptCheckpointRecoveryAction,
    HostRestartRecoveryAction,
    TaskInterruptedRecoveryAction,
)
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    ReliabilityProfile,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.enterprise_reliability.plugin_spi import EnterpriseReliabilityPluginGateway
from intergrax.contracts.enterprise_reliability.repeat_eligibility import ExternalEffectRepeatPolicy
from intergrax.contracts.recovery_admission import (
    RecoveryAdmissionPolicy,
    RecoveryAdmissionPort,
    RecoveryKind,
)
from intergrax.contracts.self_healing.registry import SelfHealingStrategyRegistry
from intergrax.runtime.enterprise_reliability.default_repeat_eligibility_policy import (
    DefaultDenyExternalEffectRepeatPolicy,
)
from intergrax.runtime.resilience.local_recovery_admission import LocalRecoveryAdmission
from intergrax.runtime.self_healing.decision_engine import SelfHealingDecisionEngine

RECOVERY_ARCHITECTURE_MARKERS: tuple[str, ...] = (
    "Runtime recovery",
    "Host restart",
    "Checkpoint",
    "In-flight tasks on deploy",
)


def validate_recovery_contract(
    reliability: ReliabilityProfile,
    *,
    strict_product: bool,
) -> list[str]:
    """Validate recovery contract consistency with reliability profile flags."""
    contract = reliability.recovery_contract
    if strict_product and contract is None:
        return ["recovery_contract required on STRICT product ReliabilityProfile"]

    violations: list[str] = []
    if contract is None:
        return violations

    if contract.on_host_restart is HostRestartRecoveryAction.RESUME_SCHEDULER:
        if not reliability.long_running_scheduler_enabled:
            violations.append(
                "on_host_restart=resume_scheduler requires long_running_scheduler_enabled",
            )

    if contract.on_task_interrupted is TaskInterruptedRecoveryAction.RESUME:
        if not reliability.idempotency_enabled:
            violations.append("on_task_interrupted=resume requires idempotency_enabled")
        if reliability.checkpoint_interval_steps < 1:
            violations.append(
                "on_task_interrupted=resume requires checkpoint_interval_steps >= 1",
            )

    if contract.on_corrupt_checkpoint is CorruptCheckpointRecoveryAction.REPLAY_FROM_SNAPSHOT:
        if strict_product and not contract.preserve_snapshot_id:
            violations.append(
                "replay_from_snapshot on STRICT product hosts requires preserve_snapshot_id",
            )

    return violations


def check_product_architecture_recovery_docs(
    package: str,
    *,
    applications_root: Path,
) -> list[str]:
    """Ensure product ARCHITECTURE.md documents recovery posture."""
    architecture_path = applications_root / package / "docs" / "ARCHITECTURE.md"
    if not architecture_path.is_file():
        return [f"{package}: missing ARCHITECTURE.md for recovery documentation"]

    text = architecture_path.read_text(encoding="utf-8")
    violations: list[str] = []
    for marker in RECOVERY_ARCHITECTURE_MARKERS:
        if marker not in text:
            violations.append(f"{package}: ARCHITECTURE.md missing recovery marker {marker!r}")
    return violations


def validate_strict_product_recovery_contract(
    manifest: ApplicationManifest,
    env: ApplicationEnvironmentProfile,
) -> list[str]:
    """Validate recovery contract and product architecture documentation."""
    if env.execution_mode is not ExecutionMode.STRICT:
        return []
    if manifest.profile is not ApplicationProfile.PRODUCT:
        return []

    strict_product = True
    violations = validate_recovery_contract(
        env.reliability_profile,
        strict_product=strict_product,
    )
    return violations


def check_strict_product_recovery_contract(
    product_id: str,
    manifest: ApplicationManifest,
    *,
    applications_root: Path,
) -> list[str]:
    """Return recovery-contract violations for one STRICT product host."""
    env = manifest.resolved_environment()
    package = f"{product_id}_application"

    violations = validate_strict_product_recovery_contract(manifest, env)
    violations.extend(
        check_product_architecture_recovery_docs(package, applications_root=applications_root),
    )
    prefix = f"{product_id}:"
    return [f"{prefix}{item}" for item in violations]


def attach_recovery_contract_to_task_metadata(
    task_metadata: dict[str, object],
    contract: ApplicationRecoveryContract | None,
) -> dict[str, object]:
    """Attach recovery contract wire payload to task metadata when declared."""
    if contract is None:
        return task_metadata
    updated = dict(task_metadata)
    updated[APPLICATION_RECOVERY_CONTRACT_KEY] = contract.model_dump(mode="json")
    return updated


class HostRecoveryCompositionError(ValueError):
    """Recovery is configured for a host but cannot work."""


@dataclass(frozen=True, slots=True)
class HostRecoverySettings:
    """What a host supplies; every part is optional and nothing is created by default."""

    admission_policies: Mapping[RecoveryKind, RecoveryAdmissionPolicy] | None = None
    reliability_gateway: EnterpriseReliabilityPluginGateway | None = None
    recovery_plugin_id: str | None = None
    repeat_policy: ExternalEffectRepeatPolicy | None = None
    self_healing_registry: SelfHealingStrategyRegistry | None = None


@dataclass(frozen=True, slots=True)
class HostRecoveryComposition:
    """Existing recovery owners composed for one host; a ``None`` part is not configured."""

    recovery_admission: RecoveryAdmissionPort | None
    reliability_gateway: EnterpriseReliabilityPluginGateway | None
    recovery_plugin_id: str | None
    repeat_policy: ExternalEffectRepeatPolicy | None
    self_healing: SelfHealingDecisionEngine | None


def compose_host_recovery(
    settings: HostRecoverySettings | None,
    *,
    tenant_id: str | None,
) -> HostRecoveryComposition | None:
    """Compose recovery admission, execution reliability and Self-Healing decisions.

    ``None`` or empty settings keep today's behaviour. Self-Healing is composed for decisions
    only: its execution gates and action providers stay with their owner.
    """
    if settings is None or settings == HostRecoverySettings():
        return None

    admission = None
    if settings.admission_policies is not None:
        if not settings.admission_policies:
            raise HostRecoveryCompositionError("recovery admission configured without any policy")
        admission = LocalRecoveryAdmission(settings.admission_policies)

    gateway = settings.reliability_gateway
    plugin_id = settings.recovery_plugin_id
    repeat_policy = settings.repeat_policy
    if gateway is None:
        if plugin_id is not None or repeat_policy is not None:
            raise HostRecoveryCompositionError("execution reliability configured without a plugin gateway")
    else:
        if plugin_id is None or not gateway.recovery_strategy_registered(plugin_id):
            raise HostRecoveryCompositionError("execution reliability has no registered recovery strategy")
        if repeat_policy is None:
            repeat_policy = DefaultDenyExternalEffectRepeatPolicy()

    self_healing = None
    if settings.self_healing_registry is not None:
        if tenant_id is None or not tenant_id.strip():
            raise HostRecoveryCompositionError("Self-Healing requires a host tenant")
        if not settings.self_healing_registry.list_available(tenant_id=tenant_id):
            raise HostRecoveryCompositionError("Self-Healing has no strategy available to the host tenant")
        self_healing = SelfHealingDecisionEngine(settings.self_healing_registry)

    return HostRecoveryComposition(
        recovery_admission=admission,
        reliability_gateway=gateway,
        recovery_plugin_id=plugin_id,
        repeat_policy=repeat_policy,
        self_healing=self_healing,
    )
