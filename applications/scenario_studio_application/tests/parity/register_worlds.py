# © Artur Czarnecki. All rights reserved.

"""Worlds of the register doors: the synthetic customer of the register tests on the production composition."""

from __future__ import annotations

from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.contracts.base import ArtifactVersionRef
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.persistence.scope import CATALOG_WORK_ITEM
from agents.scenario_factory.register import IntegrationReuse, IntegrationUse, ReuseOrder
from agents.scenario_factory.tests.register import support as register_support
from agents.scenario_factory.tests.resolution.support import AUTHOR

from scenario_studio_application.tests.serving import lifecycle_support as studio_support

SOURCE = "alpha"
TARGET = "beta"
CUSTOMER_OWNER = "user-customer"


class StudioCustomer(register_support.World):
    """The register test world over the stores the host composed."""

    def __init__(self, studio: studio_support.Studio, scope: SfxScope = studio_support.SCOPE) -> None:
        assert studio.ports.records is not None and studio.ports.use_approvals is not None
        assert studio.ports.connections is not None
        self.scope = scope
        self.records = studio.ports.records
        self.connections = studio.ports.connections  # type: ignore[assignment]
        self.approvals = studio.ports.use_approvals
        self.inventories = {}
        # The platform work item comes with the first scenario of the workspace.
        studio.walk_to("DRAFT")
        self.records.open_scenario(
            scope, work_item_id=CATALOG_WORK_ITEM, principal_id=AUTHOR.principal_id, at=register_support.AT
        )

    def _envelope(self, scope: SfxScope, scenario_id: str, artifact_id: str, **changes: Any) -> dict[str, Any]:
        changes = {"work_item_id": studio_support.WORK_ITEM, **changes}
        return super()._envelope(scope, scenario_id, artifact_id, **changes)

    def put[RecordT: c.SfxArtifactRecord](self, scope: SfxScope, record: RecordT) -> RecordT:
        """The shared builders state their own workspace and work item; the record is sealed again."""
        work_item_id = record.work_item_id
        if work_item_id != CATALOG_WORK_ITEM:
            work_item_id = studio_support.WORK_ITEM
        if (record.workspace_id, record.work_item_id) != (scope.workspace_id, work_item_id):
            fields = {name: value for name, value in dict(record).items() if name != "canonical_digest"}
            fields.update(workspace_id=scope.workspace_id, work_item_id=work_item_id)
            record = type(record).sealed(**fields)
        return super().put(scope, record)

    def use_order(self) -> dict[str, Any]:
        """A qualified and approved first scenario, and the command declaring its reuse in the second."""
        self.connect(self.scope)
        self.scenario(self.scope, SOURCE)
        self.state(self.scope, TARGET, "SPECIFIED")
        qualification = self.qualified(self.scope, SOURCE)
        inventory = self.inventory(self.scope, TARGET)
        return {
            "scenario_id": TARGET,
            "work_item_id": studio_support.WORK_ITEM,
            "inventory_ref": inventory.artifact_ref().model_dump(mode="json"),
            "source_scenario_id": SOURCE,
            "qualification_ref": qualification.artifact_ref().model_dump(mode="json"),
            "system_id": "erp",
            "operation_ids": ["read_orders"],
            "data_origin": "SYNTHETIC",
        }

    def declared(self) -> IntegrationUse:
        order = self.use_order()
        reuse = IntegrationReuse(records=self.records, connections=self.connections, approvals=self.approvals)
        inventory_ref, qualification_ref = order.pop("inventory_ref"), order.pop("qualification_ref")
        typed = ReuseOrder(
            **{**order, "operation_ids": tuple(order["operation_ids"])},
            inventory_ref=ArtifactVersionRef.model_validate(inventory_ref),
            qualification_ref=ArtifactVersionRef.model_validate(qualification_ref),
        )
        return reuse.declare(self.scope, typed, actor=AUTHOR, at=register_support.AT)


def seed_register(studio: studio_support.Studio) -> dict[str, Any]:
    StudioCustomer(studio).declared()
    return {}


def seed_owner(studio: studio_support.Studio) -> dict[str, Any]:
    customer = StudioCustomer(studio)
    customer.state(customer.scope, TARGET)
    return {"scenario_id": TARGET, "work_item_id": studio_support.WORK_ITEM, "customer_owner_id": CUSTOMER_OWNER}


def seed_declaration(studio: studio_support.Studio) -> dict[str, Any]:
    return StudioCustomer(studio).use_order()


def seed_read_use(studio: studio_support.Studio) -> dict[str, Any]:
    StudioCustomer(studio).declared()
    return {"scenario_id": TARGET, "system_id": "erp", "source_scenario_id": SOURCE}


def seed_use_approval(studio: studio_support.Studio) -> dict[str, Any]:
    use = StudioCustomer(studio).declared()
    return {
        "scenario_id": TARGET,
        "use_ref": use.artifact_ref().model_dump(mode="json"),
        "reviewed_digest": use.canonical_digest,
        "reason": "the same system, reading only",
    }
