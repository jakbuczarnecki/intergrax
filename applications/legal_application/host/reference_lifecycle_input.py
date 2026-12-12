# © Artur Czarnecki. All rights reserved.

"""Reference production lifecycle input for the Legal STRICT host."""

from __future__ import annotations

from pathlib import Path

from intergrax.agent_distribution.admin_models import ActivateRuntimeRevisionRequest
from intergrax.applications._shared.reference_package_release import build_reference_host_packages
from intergrax.applications._shared.registry_projection import RegistryProjectionInputBundle
from intergrax.applications._shared.registry_projection_input_bundle import (
    build_reference_activation_request,
    build_reference_registry_projection_input_bundle,
)
from intergrax.memory.contracts.provider_admission_evidence import (
    MemoryProviderAdmissionEvidenceContext,
)

from legal_application.host.agent_builders import LEGAL_AGENT_BUILDERS
from legal_application.host.settings import LegalBackendSettings
from legal_application.host.wiring import (
    apply_operator_notification_channel,
    build_legal_environment_profile,
    build_legal_manifest,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def build_legal_reference_lifecycle_input(
    settings: LegalBackendSettings | None = None,
    *,
    runtime_revision_id: str = "legal-reference-runtime-revision",
    memory_admission_evidence: MemoryProviderAdmissionEvidenceContext | None = None,
) -> tuple[RegistryProjectionInputBundle, ActivateRuntimeRevisionRequest]:
    """Explicit deploy input for reference Legal production (not host startup)."""
    resolved_settings = settings or LegalBackendSettings.from_env()
    manifest = build_legal_manifest(resolved_settings)
    env = apply_operator_notification_channel(
        manifest.environment or build_legal_environment_profile(resolved_settings)
    )
    manifest = manifest.model_copy(update={"environment": env})
    projection_input = build_reference_registry_projection_input_bundle(
        manifest,
        env,
        builders=LEGAL_AGENT_BUILDERS,
        runtime_revision_id=runtime_revision_id,
        reference_packages=build_reference_host_packages("legal", _REPO_ROOT),
        settings=resolved_settings,
        tenant_id=resolved_settings.host_tenant_id.strip() or None,
        memory_admission_evidence=memory_admission_evidence,
    )
    activation_request = build_reference_activation_request(projection_input)
    return projection_input, activation_request


__all__ = ["build_legal_reference_lifecycle_input"]
