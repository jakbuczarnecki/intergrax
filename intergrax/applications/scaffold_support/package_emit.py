# © Artur Czarnecki. All rights reserved.

"""Emit ApplicationPackage JSON for scaffolded Tier-3 hosts (APP-EVOL-7)."""

from __future__ import annotations

import sys
from pathlib import Path

from intergrax.applications._shared.agent_resolution import resolve_agent_contract_from_binding
from intergrax.applications._shared.import_allowlist import ImportPrefixAllowlist
from intergrax.applications._shared.package_wiring import (
    build_scaffold_application_package,
    write_application_package_json,
)
from intergrax.applications._shared.roster_agent_contract_authority import (
    ManifestAgentContractAuthority,
    StrictAgentContractAuthorityError,
)
from intergrax.applications.contracts.application_capability_projection import (
    resolve_binding_contract_id,
)
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.integrations.registry.presets import lab_stack
from intergrax.scaffold.agent_catalog import ScaffoldAgentSpec
from intergrax.scaffold.application_names import ScaffoldApplicationNames


def _bindings_from_specs(specs: list[ScaffoldAgentSpec]) -> list[AgentBinding]:
    bindings: list[AgentBinding] = []
    for index, spec in enumerate(specs):
        bindings.append(
            AgentBinding.deserialize(
                import_path=f"{spec.module}.{spec.class_name}",
                contract_id=spec.contract_id,
                capabilities=list(spec.capabilities),
                default=index == 0,
            ),
        )
    return bindings


def build_scaffold_manifest_and_env(
    names: ScaffoldApplicationNames,
    specs: list[ScaffoldAgentSpec],
    profile: str,
) -> tuple[ApplicationManifest, ApplicationEnvironmentProfile]:
    """Build manifest and environment matching scaffold templates."""
    agents = _bindings_from_specs(specs)
    if profile == "product":
        environment = ApplicationEnvironmentProfile.product_defaults(
            profile_id=f"{names.short}.product",
        )
        manifest = ApplicationManifest.product(
            app_id=names.short,
            name=f"{names.display} API",
            route_prefix=names.route_prefix,
            env_prefix=names.env_prefix,
            default_port=names.port,
            integration_profile=lab_stack(),
            environment=environment,
            agents=agents,
            description=f"Scaffolded Tier-3 product environment ({names.pkg})",
        )
        return manifest, environment

    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"{names.short}.scaffold")
    manifest = ApplicationManifest.lab(
        app_id=names.short,
        name=f"{names.display} Lab Application",
        route_prefix=names.route_prefix,
        env_prefix=names.env_prefix,
        integration_profile=lab_stack(),
        environment=environment,
        agents=agents,
        description="Scaffolded Tier-3 lab environment (Phase DX-1.5)",
    )
    return manifest, environment


def _intergrax_repo_root() -> Path:
    """Locate monorepo root (``pyproject.toml`` + ``agents/``)."""
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file() and (candidate / "agents").is_dir():
            return candidate
    raise RuntimeError("Cannot locate Intergrax repository root for scaffold packaging")


def _ensure_scaffold_pythonpath(target: Path) -> None:
    """Add generated agent/application roots for roster resolution during packaging."""
    nested_root = target.parent.parent
    if (nested_root / "pyproject.toml").is_file() and (nested_root / "agents").is_dir():
        repo_root = nested_root
    else:
        repo_root = _intergrax_repo_root()
    path_candidates = [
        repo_root,
        repo_root / "agents",
        repo_root / "applications",
    ]
    if nested_root != repo_root:
        path_candidates.extend([nested_root, nested_root / "agents"])
    for path in path_candidates:
        if not path.is_dir():
            continue
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def scaffold_authoring_contract_authority(
    manifest: ApplicationManifest,
    environment: ApplicationEnvironmentProfile,
    specs: list[ScaffoldAgentSpec],
) -> ManifestAgentContractAuthority:
    """Authoring-time contract authority for a freshly scaffolded STRICT product package.

    No runtime revision exists while the scaffold writes ``package.json``, and the new
    manifest is not yet in the product manifest registry, so the scaffold itself is the
    authority for the agents it declares. Each enabled binding must match a scaffold spec,
    is imported fail-closed under an allowlist of only the spec top-level packages (the
    same derivation as ``registered_agent_prefixes``, applied to this manifest) and must
    yield exactly the contract id the spec declares. Any mismatch raises
    :class:`StrictAgentContractAuthorityError`. Not for runtime serving or activation paths.
    """
    if not _requires_scaffold_contract_authority(environment):
        raise StrictAgentContractAuthorityError("scaffold authoring authority applies to STRICT product only")
    declared = {spec.contract_id: f"{spec.module}.{spec.class_name}" for spec in specs}
    allowed_prefixes = ImportPrefixAllowlist(
        prefixes=tuple(sorted({spec.module.split(".", 1)[0] for spec in specs})),
    )
    contracts: dict[str, AgentContract] = {}
    for binding in manifest.enabled_agents():
        contract_id = resolve_binding_contract_id(binding)
        expected_import = declared.get(contract_id)
        if expected_import is None or binding.import_path != expected_import:
            raise StrictAgentContractAuthorityError(
                f"manifest agent {contract_id!r} is not declared by the scaffold agent specs",
            )
        contract = resolve_agent_contract_from_binding(
            binding,
            allowed_prefixes=allowed_prefixes,
            fail_closed=True,
        )
        if contract.id != contract_id:
            raise StrictAgentContractAuthorityError(
                f"scaffold agent {expected_import!r} declares contract {contract.id!r}, expected {contract_id!r}",
            )
        contracts[contract_id] = contract
    return ManifestAgentContractAuthority(contracts_by_id=contracts)


def _requires_scaffold_contract_authority(environment: ApplicationEnvironmentProfile) -> bool:
    return (
        environment.execution_mode is ExecutionMode.STRICT
        and environment.application_profile is ApplicationProfile.PRODUCT
    )


def write_scaffold_package_json(
    target: Path,
    names: ScaffoldApplicationNames,
    specs: list[ScaffoldAgentSpec],
    profile: str,
    *,
    force: bool,
) -> None:
    """Write ``package.json`` beside a scaffolded application tree."""
    _ensure_scaffold_pythonpath(target)
    manifest, environment = build_scaffold_manifest_and_env(names, specs, profile)
    contract_authority = (
        scaffold_authoring_contract_authority(manifest, environment, specs)
        if _requires_scaffold_contract_authority(environment)
        else None
    )
    package = build_scaffold_application_package(
        app_id=manifest.app_id,
        version=manifest.version,
        manifest=manifest,
        env=environment,
        contract_authority=contract_authority,
    )
    write_application_package_json(target / "package.json", package, force=force)
