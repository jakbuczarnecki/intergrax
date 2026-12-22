# © Artur Czarnecki. All rights reserved.

"""ApplicationPackage build, persistence, and dependency closure (APP-EVOL-7)."""

from __future__ import annotations

import atexit
import contextlib
import json
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from intergrax.applications._shared.capability_graph_wiring import EnvironmentCapabilityGraphView
from intergrax.applications._shared.environment_snapshot_wiring import stable_digest_hex
from intergrax.applications._shared.import_policy import import_policy_for_environment
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.registry_projection_authority_resolver import (
    RegistryProjectionAuthorityResolver,
)
from intergrax.applications._shared.registry_snapshot import HarnessRegistrySnapshot
from intergrax.applications._shared.roster_agent_contract_authority import (
    ContractAuthority,
    ManifestAgentContractAuthority,
    RosterAgentContractAuthority,
    StrictAgentContractAuthorityError,
    resolve_roster_agent_contract,
)
from intergrax.applications._shared.serving_runtime_handoff import (
    ServingRuntimeHandoff,
    validate_serving_runtime_handoff_against_projection_evidence,
)
from intergrax.applications.contracts.application_capability_projection import (
    resolve_binding_contract_id,
)
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.application_package import (
    ApplicationDependency,
    ApplicationDependencyKind,
    ApplicationDistribution,
    ApplicationDistributionChannel,
    ApplicationPackage,
    ApplicationPackageClosureError,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.memory.contracts.provider_admission_evidence import (
    MemoryProviderAdmissionEvidenceContext,
)
from intergrax.runtime.architecture.capability_graph_applications import application_capability_node_id
from intergrax.skills.registry.factory import enabled_skill_ids_for_profile
from intergrax.tools.registry.factory import enabled_tool_ids_for_profile

PACKAGE_GATE_TENANT_ID = "ci-package-gate-tenant"
PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT = "http://127.0.0.1:0/v1/logs"
_PACKAGE_GATE_SANDBOX_PREFIX = "igx-package-gate-sandbox-"
_SIDE_EFFECT_TOOL_PREFIXES = ("sandbox.", "workspace.", "gitlab.", "websearch.")

_active_package_gate_qualifications: list[PackageGateQualificationRun] = []


def package_gate_integration_profile(env: ApplicationEnvironmentProfile) -> IntegrationProfile:
    """CI package-gate bindings: STABLE Qdrant under guarded posture, in-memory vector store for LAB."""
    from intergrax.applications._shared.wiring_posture import wiring_fails_closed
    from intergrax.integrations.contracts.integration_profile import (
        DOCLING,
        INMEMORY,
        LOG,
        QDRANT,
        SQLITE,
    )

    if wiring_fails_closed(env):
        embedding_binding = env.integration_profile.embedding_provider
        if embedding_binding is None:
            from intergrax.integrations.registry.factory import build_profile_from_env

            embedding_binding = build_profile_from_env().embedding_provider
        if embedding_binding is None:
            from intergrax.rag.embedding.contracts.runtime_binding import EmbeddingProviderConfigurationError

            raise EmbeddingProviderConfigurationError(
                "embedding provider binding is required for the package gate in STRICT or PRODUCT posture"
            )
        return IntegrationProfile(
            relational_store=SQLITE,
            notification_channel=LOG,
            document_parser=DOCLING,
            # Explicit binding only; no laboratory default under the fail-closed posture.
            embedding_provider=embedding_binding,
            vector_store=QDRANT,
            options={QDRANT.slug: {"tenant_id": PACKAGE_GATE_TENANT_ID}},
        )
    return IntegrationProfile(
        relational_store=SQLITE,
        notification_channel=LOG,
        document_parser=DOCLING,
        vector_store=INMEMORY,
    )


@dataclass
class PackageGateQualificationRun:
    """One CI package-gate qualification run with owned temporary sandbox resources."""

    metadata_env: ApplicationEnvironmentProfile
    composition_env: ApplicationEnvironmentProfile
    _qualification_root: Path | None = field(default=None, repr=False)
    _released: bool = field(default=False, init=False, repr=False)

    def release(self) -> None:
        if self._released:
            return
        root = self._qualification_root
        if root is not None and root.is_dir():
            shutil.rmtree(root)
        self._qualification_root = None
        self._released = True
        try:
            _active_package_gate_qualifications.remove(self)
        except ValueError:
            pass


def _package_gate_has_side_effect_tools(env: ApplicationEnvironmentProfile) -> bool:
    enabled = set(env.tool_profile.enabled)
    for bundle in env.tool_profile.enabled_bundles:
        enabled.add(bundle)
    return any(tool_id.startswith(_SIDE_EFFECT_TOOL_PREFIXES) or tool_id == "sandbox.exec" for tool_id in enabled)


def _shipped_bundles_referenced_by_package_gate_profile(
    env: ApplicationEnvironmentProfile,
) -> list[str]:
    from intergrax.tools.registry.shipped_plugins import shipped_tool_bundle_ids

    shipped = shipped_tool_bundle_ids()
    profile = env.tool_profile
    if profile.register_all_catalog_bundles:
        return sorted(shipped)
    referenced: set[str] = set()
    for bundle_id in profile.enabled_bundles:
        normalized = bundle_id.strip().lower()
        if normalized and normalized in shipped:
            referenced.add(normalized)
    return sorted(referenced)


def _ensure_package_gate_tool_catalog_for_qualification(
    env: ApplicationEnvironmentProfile,
) -> None:
    """Register shipped bundles required before sandbox admission resolves bundle members."""
    from intergrax.tools.registry.bootstrap import register_default_tools
    from intergrax.tools.registry.catalog import is_tool_bundle_registered

    profile = env.tool_profile
    if profile.register_all_catalog_bundles:
        bundle_ids = _shipped_bundles_referenced_by_package_gate_profile(env)
        missing = [bid for bid in bundle_ids if not is_tool_bundle_registered(bid)]
        if missing:
            register_default_tools(bundle_ids=missing)
        return

    missing = [
        bid for bid in _shipped_bundles_referenced_by_package_gate_profile(env) if not is_tool_bundle_registered(bid)
    ]
    if missing:
        register_default_tools(bundle_ids=missing)


def _package_gate_requires_sandbox_root(gate_env: ApplicationEnvironmentProfile) -> bool:
    from intergrax.applications._shared.sandbox_wiring import product_requires_sandbox
    from intergrax.applications._shared.wiring_posture import wiring_fails_closed

    _ensure_package_gate_tool_catalog_for_qualification(gate_env)
    if product_requires_sandbox(gate_env):
        return True
    if wiring_fails_closed(gate_env) and gate_env.sandbox is not None and gate_env.sandbox.enable_exec_tool:
        return True
    if wiring_fails_closed(gate_env) and _package_gate_has_side_effect_tools(gate_env):
        return True
    return False


def package_gate_metadata_environment(env: ApplicationEnvironmentProfile) -> ApplicationEnvironmentProfile:
    """Deterministic package-gate projection (integration + qualification OTLP only).

    Does not inject a sandbox root or change posture, sandbox enablement, or other source fields.
    """
    return env.model_copy(
        update={
            "integration_profile": package_gate_integration_profile(env),
            "observability_profile": env.observability_profile.model_copy(
                update={"otlp_export_endpoint": PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT},
            ),
        },
    )


def _compose_package_gate_environment(
    metadata_env: ApplicationEnvironmentProfile,
) -> tuple[ApplicationEnvironmentProfile, Path | None]:
    from intergrax.contracts.sandbox_profile import SandboxProfile

    if not _package_gate_requires_sandbox_root(metadata_env):
        return metadata_env, None
    sandbox = metadata_env.sandbox
    if sandbox is not None and sandbox.root is not None:
        return metadata_env, None
    sandbox = sandbox or SandboxProfile()
    qualification_root = Path(tempfile.mkdtemp(prefix=_PACKAGE_GATE_SANDBOX_PREFIX))
    qualification_root.mkdir(parents=True, exist_ok=True)
    composition_env = metadata_env.model_copy(
        update={
            "sandbox": sandbox.model_copy(update={"root": qualification_root}),
        },
    )
    return composition_env, qualification_root


def _register_package_gate_qualification(run: PackageGateQualificationRun) -> None:
    _active_package_gate_qualifications.append(run)


@contextlib.contextmanager
def package_gate_qualification(
    env: ApplicationEnvironmentProfile,
) -> Iterator[PackageGateQualificationRun]:
    """Isolate one package-gate qualification run and release temporary resources."""
    metadata_env = package_gate_metadata_environment(env)
    composition_env, qualification_root = _compose_package_gate_environment(metadata_env)
    run = PackageGateQualificationRun(
        metadata_env=metadata_env,
        composition_env=composition_env,
        _qualification_root=qualification_root,
    )
    _register_package_gate_qualification(run)
    try:
        yield run
    finally:
        run.release()


def package_gate_qualification_release(run: PackageGateQualificationRun) -> None:
    """Release a package-gate qualification run started via :func:`package_gate_environment`."""
    run.release()


def release_all_package_gate_qualifications() -> None:
    """Release every active package-gate qualification run (process shutdown helper)."""
    for run in tuple(_active_package_gate_qualifications):
        run.release()
    _active_package_gate_qualifications.clear()


def package_gate_environment(env: ApplicationEnvironmentProfile) -> ApplicationEnvironmentProfile:
    """Start an owned qualification run and return its composition environment.

    Prefer :func:`package_gate_qualification` or :func:`package_gate_metadata_environment`
    for deterministic package metadata. Callers that only need package projection should use
    ``metadata_env`` from :func:`package_gate_qualification`.
    """
    metadata_env = package_gate_metadata_environment(env)
    composition_env, qualification_root = _compose_package_gate_environment(metadata_env)
    run = PackageGateQualificationRun(
        metadata_env=metadata_env,
        composition_env=composition_env,
        _qualification_root=qualification_root,
    )
    _register_package_gate_qualification(run)
    return composition_env


atexit.register(release_all_package_gate_qualifications)


def package_id_for_app(app_id: str) -> str:
    """Return canonical reverse-DNS package id."""
    return f"com.intergrax.{app_id}"


def resolve_strict_package_contract_authority_for_serving_handoff(
    *,
    manifest: ApplicationManifest,
    env: ApplicationEnvironmentProfile,
    handoff: ServingRuntimeHandoff,
    registry_projection: MaterializedRegistryProjection,
    registry_projection_authority: RegistryProjectionAuthorityResolver,
) -> RosterAgentContractAuthority:
    """Bind package closure to the same revision identity as serving handoff (AUTH-01)."""
    identity = handoff.identity
    if manifest.app_id != identity.application_id:
        raise StrictAgentContractAuthorityError(
            "manifest application_id disagrees with serving handoff identity",
        )
    if env.profile_id != identity.application_environment_id:
        raise StrictAgentContractAuthorityError(
            "environment profile_id disagrees with serving handoff identity",
        )
    validate_serving_runtime_handoff_against_projection_evidence(
        handoff,
        runtime_revision_id=registry_projection.evidence.runtime_revision_id,
        materialization_artifact_digest=registry_projection.evidence.materialization_artifact_digest,
    )
    resolved = registry_projection_authority.require_for_revision(
        application_id=identity.application_id,
        application_environment_id=identity.application_environment_id,
        runtime_revision_id=identity.runtime_revision_id,
    )
    return registry_projection_authority.roster_contract_authority_for(
        resolved=resolved,
        manifest=manifest,
    )


def collect_application_dependencies(
    manifest: ApplicationManifest,
    env: ApplicationEnvironmentProfile,
    *,
    contract_authority: ContractAuthority | None = None,
) -> list[ApplicationDependency]:
    """Collect direct dependencies from manifest and resolved environment."""
    dependencies: list[ApplicationDependency] = []

    strict_product = (
        env.execution_mode is ExecutionMode.STRICT and env.application_profile is ApplicationProfile.PRODUCT
    )
    requires_revision_authority = contract_authority is None and strict_product
    import_policy = import_policy_for_environment(env)
    for binding in manifest.enabled_agents():
        reference_only = binding.agent_type is None and binding.import_path is None
        authority_has_no_snapshot = contract_authority is None or (
            isinstance(contract_authority, ManifestAgentContractAuthority)
            and resolve_binding_contract_id(binding) not in contract_authority.contracts_by_id
        )
        if reference_only and authority_has_no_snapshot and not strict_product:
            # Contract-id-only reference: no agent code, so no version to pin.
            dependencies.append(
                ApplicationDependency(
                    kind=ApplicationDependencyKind.AGENT,
                    ref=resolve_binding_contract_id(binding),
                    version_constraint="*",
                ),
            )
            continue
        contract = resolve_roster_agent_contract(
            binding,
            contract_authority=contract_authority,
            allow_compatibility_resolver=not requires_revision_authority,
            allowed_prefixes=import_policy.agent_modules,
            fail_closed=import_policy.fail_closed,
        )
        contract_ref = contract.id
        version_constraint = f"={contract.version}"
        dependencies.append(
            ApplicationDependency(
                kind=ApplicationDependencyKind.AGENT,
                ref=contract_ref,
                version_constraint=version_constraint,
            ),
        )

    for skill_id in sorted(enabled_skill_ids_for_profile(env.skill_profile)):
        dependencies.append(
            ApplicationDependency(
                kind=ApplicationDependencyKind.SKILL,
                ref=skill_id,
                version_constraint="*",
            ),
        )

    for tool_id in sorted(enabled_tool_ids_for_profile(env.tool_profile)):
        dependencies.append(
            ApplicationDependency(
                kind=ApplicationDependencyKind.TOOL,
                ref=tool_id,
                version_constraint="*",
            ),
        )

    integration = env.integration_profile or manifest.integration_profile
    if integration is not None:
        dependencies.extend(_integration_dependencies(integration))

    dependencies.append(
        ApplicationDependency(
            kind=ApplicationDependencyKind.PROFILE_FRAGMENT,
            ref=env.profile_id,
            version_constraint=f"={env.spec_version}",
        ),
    )
    return dependencies


def _integration_dependencies(profile: IntegrationProfile) -> list[ApplicationDependency]:
    dependencies: list[ApplicationDependency] = []
    for field_name in IntegrationProfile._SLUG_FIELDS:
        binding = profile.binding_for_field(field_name)
        if binding is None:
            continue
        slug = binding.resolved_slug()
        if not slug:
            continue
        dependencies.append(
            ApplicationDependency(
                kind=ApplicationDependencyKind.INTEGRATION,
                ref=slug,
                version_constraint="*",
            ),
        )
    return dependencies


def compute_package_checksum(package: ApplicationPackage) -> str:
    """Return sha256 hex digest for an immutable package artifact."""
    payload = package.model_copy(
        update={
            "distribution": package.distribution.model_copy(update={"checksum": ""}),
        },
    )
    return stable_digest_hex(payload.model_dump(mode="json"))


def build_application_package(
    manifest: ApplicationManifest,
    env: ApplicationEnvironmentProfile,
    *,
    channel: ApplicationDistributionChannel = ApplicationDistributionChannel.GIT,
    artifact_uri: str | None = None,
    contract_authority: ContractAuthority | None = None,
) -> ApplicationPackage:
    """Materialize an ApplicationPackage from a live manifest and environment."""
    dependencies = collect_application_dependencies(
        manifest,
        env,
        contract_authority=contract_authority,
    )
    package = ApplicationPackage(
        package_id=package_id_for_app(manifest.app_id),
        app_id=manifest.app_id,
        version=manifest.version,
        manifest=manifest,
        dependencies=dependencies,
        distribution=ApplicationDistribution(
            channel=channel,
            artifact_uri=artifact_uri,
        ),
    )
    checksum = compute_package_checksum(package)
    return package.model_copy(
        update={
            "distribution": package.distribution.model_copy(update={"checksum": checksum}),
        },
    )


def load_application_package(path: Path) -> ApplicationPackage:
    """Parse a package JSON document."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ApplicationPackage.model_validate(payload)


def write_application_package_json(path: Path, package: ApplicationPackage, *, force: bool = False) -> None:
    """Persist a package artifact as canonical JSON."""
    if path.exists() and not force:
        raise FileExistsError(f"Package file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(package.model_dump(mode="json"), indent=2, sort_keys=True)
    path.write_text(f"{text}\n", encoding="utf-8")


def validate_application_package_closure(
    package: ApplicationPackage,
    manifest: ApplicationManifest,
    env: ApplicationEnvironmentProfile,
    snapshot: HarnessRegistrySnapshot,
    *,
    capability_graph: EnvironmentCapabilityGraphView | None = None,
    contract_authority: ContractAuthority | None = None,
) -> list[str]:
    """Verify package dependencies against wired harness catalogs."""
    violations: list[str] = []

    if package.app_id != manifest.app_id:
        violations.append(
            f"package app_id {package.app_id!r} does not match manifest {manifest.app_id!r}",
        )
    if package.version != manifest.version:
        violations.append(
            f"package version {package.version!r} does not match manifest {manifest.version!r}",
        )

    expected = collect_application_dependencies(
        manifest,
        env,
        contract_authority=contract_authority,
    )
    if _dependency_keys(package.dependencies) != _dependency_keys(expected):
        violations.append("package.dependencies drift from manifest/environment materialization")

    roster_contract_ids = {resolve_binding_contract_id(binding) for binding in manifest.enabled_agents()}
    for dep in package.dependencies:
        if dep.kind is ApplicationDependencyKind.AGENT and dep.ref not in roster_contract_ids:
            violations.append(f"package agent dependency {dep.ref!r} not on enabled roster")

    snapshot_tools = frozenset(snapshot.tool_ids())
    snapshot_skills = frozenset(snapshot.skill_ids())
    for dep in package.dependencies:
        if dep.kind is ApplicationDependencyKind.TOOL and dep.ref not in snapshot_tools:
            violations.append(f"tool dependency {dep.ref!r} missing from wired tool registry")
        if dep.kind is ApplicationDependencyKind.SKILL and dep.ref not in snapshot_skills:
            violations.append(f"skill dependency {dep.ref!r} missing from wired skill registry")

    integration = env.integration_profile or manifest.integration_profile
    if integration is not None:
        integration_slugs = _integration_slugs(integration)
        for dep in package.dependencies:
            if dep.kind is not ApplicationDependencyKind.INTEGRATION:
                continue
            if dep.ref.strip().lower() not in integration_slugs:
                violations.append(f"integration dependency {dep.ref!r} not declared on profile")

    violations.extend(_validate_graph_spec_capabilities(manifest, env))

    if capability_graph is not None:
        app_node = application_capability_node_id(manifest.app_id)
        if not capability_graph.contains_node(app_node):
            violations.append(f"capability graph missing application node {app_node!r}")

    if package.distribution.checksum:
        expected_checksum = compute_package_checksum(
            package.model_copy(
                update={
                    "distribution": package.distribution.model_copy(update={"checksum": ""}),
                },
            ),
        )
        if package.distribution.checksum != expected_checksum:
            violations.append("package distribution checksum mismatch")

    return violations


def assert_manifest_package_closure(
    manifest: ApplicationManifest,
    env: ApplicationEnvironmentProfile,
    snapshot: HarnessRegistrySnapshot,
    *,
    capability_graph: EnvironmentCapabilityGraphView | None = None,
    contract_authority: ContractAuthority | None = None,
) -> None:
    """Build and validate package closure during environment wiring."""
    package = build_application_package(
        manifest,
        env,
        contract_authority=contract_authority,
    )
    violations = validate_application_package_closure(
        package,
        manifest,
        env,
        snapshot,
        capability_graph=capability_graph,
        contract_authority=contract_authority,
    )
    if violations:
        raise ApplicationPackageClosureError(violations)


def build_scaffold_application_package(
    *,
    app_id: str,
    version: str,
    manifest: ApplicationManifest,
    env: ApplicationEnvironmentProfile,
    contract_authority: ContractAuthority | None = None,
) -> ApplicationPackage:
    """Build a local-channel package for scaffolded applications."""
    return build_application_package(
        manifest,
        env,
        channel=ApplicationDistributionChannel.LOCAL,
        artifact_uri=None,
        contract_authority=contract_authority,
    )


def _dependency_keys(dependencies: list[ApplicationDependency]) -> frozenset[tuple[str, str, str, bool]]:
    return frozenset((dep.kind.value, dep.ref, dep.version_constraint, dep.optional) for dep in dependencies)


def _integration_slugs(profile: IntegrationProfile) -> frozenset[str]:
    slugs: set[str] = set()
    for field_name in IntegrationProfile._SLUG_FIELDS:
        binding = profile.binding_for_field(field_name)
        if binding is None:
            continue
        resolved = binding.resolved_slug()
        if resolved:
            slugs.add(resolved.strip().lower())
    return frozenset(slugs)


def _validate_graph_spec_capabilities(
    manifest: ApplicationManifest,
    env: ApplicationEnvironmentProfile,
) -> list[str]:
    graph = env.graph_spec
    if graph is None:
        return []

    violations: list[str] = []
    try:
        graph.validate_against_roster(manifest.enabled_agents())
    except ValueError as exc:
        violations.append(str(exc))

    return violations


_PACKAGE_GATE_MEMORY_QUALIFICATION_PREFIX = "igx-package-gate-memory-qual-"
_package_gate_memory_admission_cache: list[MemoryProviderAdmissionEvidenceContext] = []


def package_gate_memory_admission_evidence() -> MemoryProviderAdmissionEvidenceContext:
    """Qualify the built-in durable SQLite memory providers once per gate process (T-IGX-125-A).

    Runs the canonical UserProfile suite plus restart-reopen proofs in an owned temp root and
    returns platform-owned admission evidence. Failed proofs produce non-qualified / non-durable
    evidence, so STRICT/PRODUCT admission still fails closed.

    Synchronous and safe inside a running event loop: the proofs get their own loop on a worker thread.
    """
    if _package_gate_memory_admission_cache:
        return _package_gate_memory_admission_cache[0]
    import asyncio
    import uuid
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime

    from intergrax.applications._shared.memory_builtin_qualification import (
        qualify_builtin_sqlite_memory_providers,
    )

    root = Path(tempfile.mkdtemp(prefix=_PACKAGE_GATE_MEMORY_QUALIFICATION_PREFIX))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(
                asyncio.run,
                qualify_builtin_sqlite_memory_providers(
                    root,
                    qualification_run_id=f"package-gate-memory-{uuid.uuid4().hex}",
                    reference_time_iso=datetime.now(UTC).isoformat(),
                ),
            ).result()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    _package_gate_memory_admission_cache.append(result.admission_evidence)
    return result.admission_evidence
