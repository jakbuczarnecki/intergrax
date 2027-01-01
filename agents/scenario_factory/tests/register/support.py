# © Artur Czarnecki. All rights reserved.

"""Synthetic world of the register tests: scenarios of one customer over the real SFX store (tests only)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intergrax.contracts.capability_catalog import CapabilityKind
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.runtime.vendor_knowledge.tenant_connections import (
    TenantConnection,
    TenantConnectionAdministrativeStatus,
)

from agents.scenario_factory import contracts as c
from agents.scenario_factory.contracts.base import DataClassification
from agents.scenario_factory.deployment.contracts import DeploymentRecord
from agents.scenario_factory.execution.connection_records import ConnectionQualification
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import CATALOG_ENTRY_KIND, CATALOG_WORK_ITEM, LIFECYCLE_KIND
from agents.scenario_factory.register import (
    CustomerScenarioRegister,
    IntegrationReuse,
    IntegrationUse,
    IntegrationUseApproval,
    IntegrationUseApprovalService,
    ReuseOrder,
    ScenarioRegisterBuilder,
)
from agents.scenario_factory.resolution.inventory import DataSet, SystemInventory, SystemOperation
from agents.scenario_factory.resolution.system_match import CustomerSystem, ProviderClaim, build_system_inventory
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.tests.blueprint.support import APPROVER, TENANT, WORKSPACE, Harness, evidence, principal
from agents.scenario_factory.tests.execution.connection_support import Connections
from agents.scenario_factory.tests.persistence.support import Platform
from agents.scenario_factory.tests.ref1_fixtures import build
from agents.scenario_factory.tests.resolution.support import AUTHOR, catalog, specification

SCOPE = SfxScope(TENANT, WORKSPACE)
FOREIGN = SfxScope("tenant-other", WORKSPACE)
AT = datetime(2027, 1, 2, 8, 0, tzinfo=UTC)
WORK_ITEM = "wi-1"
CONNECTION = "erp-read"


class World:
    def __init__(self, root: Path, kind: str = "sqlite") -> None:
        self.platform = Platform(kind, root)
        backend = self.platform.open()
        self.records = backend.records
        self.content = backend.content
        self.connections = Connections()
        self.harness = Harness()
        self.approvals = IntegrationUseApprovalService(
            bindings=self.harness.service._bindings,
            artifact_versions=self.harness.artifacts.version,
            authority=self.harness.gate,
            decisions=PlatformApprovalDecisions(
                human_records=self.harness.human_records, finalizations=self.harness.finalizations
            ),
        )
        self.inventories: dict[str, SystemInventory] = {}
        for scope in (SCOPE, FOREIGN):
            for work_item in (WORK_ITEM, CATALOG_WORK_ITEM):
                self.records.open_scenario(scope, work_item_id=work_item, principal_id=AUTHOR.principal_id, at=AT)
            self.connect(scope)

    def builder(self) -> ScenarioRegisterBuilder:
        return ScenarioRegisterBuilder(records=self.records, connections=self.connections, approvals=self.approvals)

    def reuse(self) -> IntegrationReuse:
        return IntegrationReuse(records=self.records, connections=self.connections, approvals=self.approvals)

    def register(self, scope: SfxScope = SCOPE) -> CustomerScenarioRegister:
        return self.builder().build(scope)

    def connect(self, scope: SfxScope) -> None:
        self.connections.create(
            TenantConnection(
                connection_ref=CONNECTION,
                tenant_id=scope.tenant_id,
                provider_id="erp",
                integration_kind=IntegrationCategory.CRM,
                safe_display_name="ERP reading",
                administrative_status=TenantConnectionAdministrativeStatus.ACTIVE,
                credential_ref="secretref:tenant/erp",
                validated_secret_free_config={},
                configuration_version=1,
                created_at=AT,
                updated_at=AT,
            )
        )

    def _envelope(self, scope: SfxScope, scenario_id: str, artifact_id: str, **changes: Any) -> dict[str, Any]:
        return {
            "tenant_id": scope.tenant_id,
            "workspace_id": scope.workspace_id,
            "work_item_id": WORK_ITEM,
            "scenario_id": scenario_id,
            "artifact_id": artifact_id,
            "version": 1,
            "created_at": AT,
            "created_by": AUTHOR,
            **changes,
        }

    def put[RecordT: c.SfxArtifactRecord](self, scope: SfxScope, record: RecordT) -> RecordT:
        self.records.append_envelope(scope, record)
        return record

    def inventory(
        self,
        scope: SfxScope,
        scenario_id: str,
        *,
        product: str = "ERP 7",
        classification: DataClassification = "CONFIDENTIAL",
    ) -> SystemInventory:
        system = CustomerSystem(
            system_id="erp",
            name="Synthetic ERP",
            product=product,
            integration_ids=("erp",),
            data=(DataSet(data_id="orders", description="sales orders", classification=classification),),
            operations=(
                SystemOperation(operation_id="read_invoices", access="READ", data_id="orders"),
                SystemOperation(operation_id="read_orders", access="READ", data_id="orders"),
                SystemOperation(operation_id="update_order", access="WRITE", data_id="orders"),
            ),
        )
        claim = ProviderClaim(
            system_id="erp",
            operation_ids=("read_invoices", "read_orders", "update_order"),
            kind=CapabilityKind.TOOL,
            logical_id="erp.read_orders",
            evidence_ref="evidence/erp",
        )
        spec = specification(
            tenant_id=scope.tenant_id,
            scenario_id=scenario_id,
            integrations_required=[{"integration_id": "erp", "purpose": "synthetic", "direction": "INBOUND"}],
        )
        record = build_system_inventory(
            spec,
            (system,),
            (claim,),
            catalog(),
            artifact_id=sfx_artifact_id(scenario_id, "system-inventory"),
            version=1,
            created_at=AT,
            created_by=AUTHOR,
        )
        return self.put(scope, record)

    def state(self, scope: SfxScope, scenario_id: str, to: str = "APPROVED") -> None:
        """The legal transition chain from nothing up to ``to``."""
        artifact_id = sfx_artifact_id(scenario_id, LIFECYCLE_KIND)
        previous: c.ScenarioLifecycleRecord | None = None
        path = ("DRAFT", "DISCOVERED", "SPECIFIED", "BLUEPRINTED", "APPROVED")
        for number, step in enumerate(path[: path.index(to) + 1], start=1):
            record = c.ScenarioLifecycleRecord.sealed(
                **self._envelope(scope, scenario_id, artifact_id, version=number),
                event_kind="TRANSITION",
                sequence=number,
                previous_record_digest=None if previous is None else previous.canonical_digest,
                from_state=None if previous is None else previous.to,
                to=step,
                actor=AUTHOR,
                intervention_class="AUTOMATED",
                subject_artifact_ref=None,
                evidence_refs=[],
                decision_binding_ref="binding-approval" if step == "APPROVED" else None,
                engineering_job_ref=None,
                legacy_lifecycle_projection=None,
                reason=None,
            )
            previous = self.put(scope, record)

    def listed(
        self, scope: SfxScope, scenario_id: str, version: str = "1.0.0", listing_state: str = "listed"
    ) -> c.ScenarioCatalogEntry:
        """A specification, a blueprint and the catalog entry of one package version."""
        spec = self.put(
            scope,
            build(
                c.BusinessScenarioSpecification,
                **self._envelope(scope, scenario_id, sfx_artifact_id(scenario_id, "specification")),
            ),
        )
        blueprint = self.put(
            scope,
            build(
                c.ScenarioBlueprint,
                **self._envelope(scope, scenario_id, sfx_artifact_id(scenario_id, "blueprint")),
                specification_ref=spec.artifact_ref(),
            ),
        )
        artifact_id = sfx_artifact_id(scenario_id, CATALOG_ENTRY_KIND, version.replace(".", "-"))
        entry = build(
            c.ScenarioCatalogEntry,
            **self._envelope(scope, scenario_id, artifact_id, work_item_id=CATALOG_WORK_ITEM),
            scenario_work_item_id=WORK_ITEM,
            package_id=f"pkg.{scenario_id}",
            package_version=version,
            listing_state=listing_state,
            deprecation=None if listing_state == "listed" else {"reason": "old", "replacement_package_id": None},
            blueprint_ref=blueprint.artifact_ref(),
            qualification_record_ref=None,
        )
        return self.put(scope, entry)

    def deployed(self, scope: SfxScope, scenario_id: str, version: str = "1.0.0") -> None:
        package = {"package_id": f"pkg.{scenario_id}", "package_version": version}
        record = DeploymentRecord.sealed(
            **self._envelope(scope, scenario_id, sfx_artifact_id(scenario_id, "deployment-record", "dep-1")),
            deployment_id="dep-1",
            environment_class="LAB",
            package={**package, "package_checksum": "sha256:" + "a" * 64},
            admission={
                "decision_id": "d-1",
                "kind": "TEST",
                "issued_by": AUTHOR,
                "expires_at": AT.replace(year=2028),
            },
            rollback={
                "package": {**package, "package_version": "0.9.0", "package_checksum": "sha256:" + "b" * 64},
                "decision_id": "d-0",
            },
            start={"schedule": None, "event_types": [], "person": True},
        )
        self.put(scope, record)

    def qualified(
        self, scope: SfxScope, scenario_id: str, operations: tuple[str, ...] = ("read_orders",)
    ) -> ConnectionQualification:
        inventory = self.inventory(scope, scenario_id)
        record = ConnectionQualification.sealed(
            **self._envelope(scope, scenario_id, sfx_artifact_id(scenario_id, "connection-qualification", "erp")),
            inventory_ref=inventory.artifact_ref(),
            system_id="erp",
            operation_ids=operations,
            connection_ref=CONNECTION,
            configuration_version=1,
            secret_ref="secretref:tenant/erp",
            endpoint="https://erp.example.test",
            read_path="/orders",
            refused_writes=[{"path": "/orders", "status": 403}],
            calls_per_minute=10,
            data_origin="SYNTHETIC",
            decisions=[],
        )
        return self.put(scope, record)

    def scenario(self, scope: SfxScope, scenario_id: str, **listing: Any) -> None:
        self.state(scope, scenario_id)
        self.listed(scope, scenario_id, **listing)

    def order(
        self,
        source: ConnectionQualification,
        scenario_id: str = "beta",
        *,
        inventory: SystemInventory | None = None,
        **changes: Any,
    ) -> ReuseOrder:
        own = inventory or self.inventory(SCOPE, scenario_id)
        fields: dict[str, Any] = {
            "scenario_id": scenario_id,
            "work_item_id": WORK_ITEM,
            "inventory_ref": own.artifact_ref(),
            "source_scenario_id": source.scenario_id,
            "qualification_ref": source.artifact_ref(),
            "system_id": "erp",
            "operation_ids": ("read_orders",),
            "data_origin": "SYNTHETIC",
        }
        return ReuseOrder(**{**fields, **changes})

    def approve(self, use: IntegrationUse, subject: str = APPROVER) -> IntegrationUseApproval:
        version_ref = self.harness.publish(use)
        # The platform decision recorder owns an event loop, so it runs beside the test's loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                self.approvals.approve_use,
                records=self.records,
                use=use,
                reviewed_digest=use.canonical_digest,
                version_ref=version_ref,
                approver=evidence(subject),
                principal=principal(subject),
                at=AT,
            ).result()

    def close(self) -> None:
        self.platform.close()
