# © Artur Czarnecki. All rights reserved.

"""SFP-S16-01: the register of one customer, computed from the stored records on every call.

The customer is the tenant and workspace of the scope; no other partition is ever listed or read.
A scenario is in the register when it has a lifecycle, a catalog entry, a deployment or a declared use.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Final

from intergrax.runtime.vendor_knowledge.tenant_connections import TenantConnectionRepository

from ..catalog.loading import load_ref
from ..contracts import (
    BusinessScenarioSpecification,
    ScenarioBlueprint,
    ScenarioCatalogEntry,
)
from ..deployment.contracts import DeploymentRecord
from ..execution.connection_records import ConnectionQualification
from ..persistence import LifecycleStore, SfxArtifactStore, SfxScope
from ..persistence.scope import (
    CATALOG_ENTRY_KIND,
    DEPLOYMENT_RECORD_KIND,
    INTEGRATION_USE_APPROVAL_KIND,
    INTEGRATION_USE_KIND,
    LIFECYCLE_KIND,
    SCENARIO_OWNER_KIND,
)
from .approval import IntegrationUseApprovalService
from .contracts import (
    CustomerScenarioRegister,
    InterfaceItem,
    ListingState,
    RegisteredDeployment,
    RegisteredScenario,
    RegisterGap,
    ScenarioOwnerDeclaration,
    UsedIntegration,
)
from .integrations import IntegrationReader
from .reuse import APPROVED_STATES
from .sources import UNREADABLE, ScenarioSources

_MEMBERSHIP: Final = frozenset(
    {
        LIFECYCLE_KIND,
        CATALOG_ENTRY_KIND,
        DEPLOYMENT_RECORD_KIND,
        INTEGRATION_USE_KIND,
        INTEGRATION_USE_APPROVAL_KIND,
        SCENARIO_OWNER_KIND,
    }
)
Version = tuple[str, str]
Interface = tuple[tuple[InterfaceItem, ...] | None, tuple[InterfaceItem, ...] | None]


class ScenarioRegisterBuilder:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        connections: TenantConnectionRepository,
        approvals: IntegrationUseApprovalService,
    ) -> None:
        self._records = records
        self._integrations = IntegrationReader(connections, approvals)

    def build(self, scope: SfxScope) -> CustomerScenarioRegister:
        """A store that cannot be listed at all raises; one unreadable record is a named gap."""
        members: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for artifact_id in self._records.workspace_artifact_ids(scope):
            parts = artifact_id.split(":")
            if len(parts) >= 3 and parts[0] == "sfx":
                members[parts[1]].append((parts[2], artifact_id))
        scenarios: list[RegisteredScenario] = []
        gaps: set[RegisterGap] = set()
        for scenario_id in sorted(members):
            if not any(kind in _MEMBERSHIP for kind, _ in members[scenario_id]):
                continue
            sources = ScenarioSources(self._records, scope, scenario_id)
            scenarios.extend(self._scenario(sources, members[scenario_id]))
            gaps |= sources.gaps
        ordered = tuple(sorted(gaps, key=lambda gap: (gap.scenario_id, gap.source, gap.code, gap.detail)))
        return CustomerScenarioRegister.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            complete=not ordered,
            scenarios=tuple(scenarios),
            gaps=ordered,
        )

    def _scenario(self, sources: ScenarioSources, artifacts: list[tuple[str, str]]) -> list[RegisteredScenario]:
        records, scope = sources.records, sources.scope
        kinds: dict[str, list[str]] = defaultdict(list)
        for kind, artifact_id in artifacts:
            kinds[kind].append(artifact_id)
        history = sources.read(
            "LIFECYCLE",
            "the lifecycle",
            lambda: LifecycleStore(records).history(scope, sources.scenario_id) or None,
        )
        state = None if not history else history[-1].to
        owner = None
        for artifact_id in kinds[SCENARIO_OWNER_KIND]:
            declared = sources.read(
                "OWNER",
                "the owner declaration",
                lambda key=artifact_id: records.current(scope, key, ScenarioOwnerDeclaration),
            )
            owner = None if declared is None else declared.customer_owner
        listed = self._catalog(sources, kinds[CATALOG_ENTRY_KIND])
        deployed = self._deployments(sources, kinds[DEPLOYMENT_RECORD_KIND])
        integrations = self._used(sources, artifacts, approved=state in APPROVED_STATES)
        versions: list[Version | None] = [*sorted({*listed, *deployed})] or [None]
        found: list[RegisteredScenario] = []
        for version in versions:
            entry = None if version is None else listed.get(version)
            if version is not None and entry is None:
                sources.gap(
                    "CATALOG",
                    "sfx.register.source_missing",
                    f"deployed version {version[0]} {version[1]} has no catalog entry; its interface is unknown",
                )
            needs, produces = (None, None) if entry is None else self._interface(sources, entry)
            listing: ListingState | None = None if entry is None else entry.listing_state
            found.append(
                RegisteredScenario(
                    scenario_id=sources.scenario_id,
                    package_id=None if version is None else version[0],
                    package_version=None if version is None else version[1],
                    lifecycle_state=state,
                    listing_state=listing,
                    retired=listing == "retired",
                    customer_owner=owner,
                    needs=needs,
                    produces=produces,
                    deployments=tuple(deployed.get(version, ())) if version is not None else (),
                    integrations=integrations,
                )
            )
        return found

    def _catalog(self, sources: ScenarioSources, artifact_ids: list[str]) -> dict[Version, ScenarioCatalogEntry]:
        found: dict[Version, ScenarioCatalogEntry] = {}
        for artifact_id in artifact_ids:
            entry = sources.read(
                "CATALOG",
                f"catalog entry {artifact_id}",
                lambda key=artifact_id: sources.records.current(sources.scope, key, ScenarioCatalogEntry),
            )
            if entry is not None:
                found[(entry.package_id, entry.package_version)] = entry
        return found

    def _deployments(
        self, sources: ScenarioSources, artifact_ids: list[str]
    ) -> dict[Version, list[RegisteredDeployment]]:
        found: dict[Version, list[RegisteredDeployment]] = defaultdict(list)
        for artifact_id in sorted(artifact_ids):
            record = sources.read(
                "DEPLOYMENT",
                f"deployment record {artifact_id}",
                lambda key=artifact_id: sources.records.current(sources.scope, key, DeploymentRecord),
            )
            if record is not None:
                found[(record.package.package_id, record.package.package_version)].append(
                    RegisteredDeployment(deployment_id=record.deployment_id, environment_class=record.environment_class)
                )
        return found

    def _interface(self, sources: ScenarioSources, entry: ScenarioCatalogEntry) -> Interface:
        records, scope, scenario_id = sources.records, sources.scope, sources.scenario_id
        blueprint = sources.read(
            "BLUEPRINT",
            f"the blueprint of {entry.package_id} {entry.package_version}",
            lambda: load_ref(records, scope, scenario_id, entry.blueprint_ref, ScenarioBlueprint),
        )
        if blueprint is None:
            return None, None
        spec = sources.read(
            "SPECIFICATION",
            f"the specification of {entry.package_id} {entry.package_version}",
            lambda: load_ref(records, scope, scenario_id, blueprint.specification_ref, BusinessScenarioSpecification),
        )
        if spec is None:
            return None, None
        return (
            tuple(InterfaceItem(item_id=item.input_id, description=item.description) for item in spec.inputs),
            tuple(InterfaceItem(item_id=item.output_id, description=item.description) for item in spec.outputs),
        )

    def _used(
        self, sources: ScenarioSources, artifacts: list[tuple[str, str]], *, approved: bool
    ) -> tuple[UsedIntegration, ...]:
        found: list[UsedIntegration | None] = []
        for kind, artifact_id in artifacts:
            if kind == INTEGRATION_USE_KIND:
                found.append(self._integrations.reused(sources, artifact_id))
                continue
            if kind in _MEMBERSHIP:
                continue
            try:
                schema_id = sources.records.current_schema_id(sources.scope, artifact_id)
            except UNREADABLE:
                sources.gap("STORE", "sfx.register.source_unreadable", f"artifact {artifact_id} cannot be read")
                continue
            if schema_id == ConnectionQualification.SCHEMA_ID:
                found.append(self._integrations.qualified(sources, artifact_id, scenario_approved=approved))
        used = [item for item in found if item is not None]
        return tuple(sorted(used, key=lambda item: (item.system_id, item.basis, item.connection_ref)))
