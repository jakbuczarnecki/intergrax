# © Artur Czarnecki. All rights reserved.

"""Worlds of the register doors: the synthetic customer of the register tests on the production composition."""

from __future__ import annotations

import base64
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.contracts.base import ArtifactVersionRef
from agents.scenario_factory.customer_model import CustomerModelService
from agents.scenario_factory.intake import (
    CustomerDataPlane,
    CustomerDataProcessingRecord,
    IntakeScope,
    ProcessingRef,
    SourceIntakeService,
)
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import CATALOG_WORK_ITEM
from agents.scenario_factory.regeneration.records import FrozenCriterion, Measurement
from agents.scenario_factory.regeneration.service import FreezeRequest, RegenerationComparisons
from agents.scenario_factory.register import IntegrationReuse, IntegrationUse, ReuseOrder
from agents.scenario_factory.services.product import PROBLEM_KIND
from agents.scenario_factory.tests.blueprint.support import evidence, principal
from agents.scenario_factory.tests.customer_model import support as model_support
from agents.scenario_factory.tests.intake.support import MarkerScannerDouble, upload
from agents.scenario_factory.tests.links import support as link_support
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
        # Earlier than any clock of the Studio: a later version of a record must not look older.
        written = datetime.fromisoformat(studio_support.NOW)
        changes = {"work_item_id": studio_support.WORK_ITEM, "created_at": written, **changes}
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


def offering(studio: studio_support.Studio) -> tuple[StudioCustomer, dict[str, Any]]:
    """``alpha`` listed, ``beta`` specified to take its first output; nothing is confirmed yet."""
    customer = StudioCustomer(studio)
    scope = customer.scope
    customer.listed(scope, SOURCE)
    key = sfx_artifact_id(SOURCE, "specification")
    specification = customer.records.current(scope, key, c.BusinessScenarioSpecification)
    assert specification is not None
    output = specification.outputs[0]
    link_support.specify(customer, TARGET, inputs=(output.output_id,), scope=scope)
    offered = link_support.offer(output.output_id, output.description)
    command = {
        "scenario_id": SOURCE,
        "specification_ref": specification.artifact_ref().model_dump(mode="json"),
        "offers": [offered.model_dump(mode="json")],
        "uses": [],
        "states_no_links": True,
    }
    return customer, command


def use_of(customer: StudioCustomer, offering_command: dict[str, Any]) -> dict[str, Any]:
    """The declaration of ``beta`` that takes what ``alpha`` offers."""
    offered = offering_command["offers"][0]
    link = link_support.use(SOURCE, offered["output_id"], offered["output_id"], offered["meaning"])
    key = sfx_artifact_id(TARGET, "specification")
    specification = customer.records.current(customer.scope, key, c.BusinessScenarioSpecification)
    assert specification is not None
    return {
        "scenario_id": TARGET,
        "specification_ref": specification.artifact_ref().model_dump(mode="json"),
        "offers": [],
        "uses": [link.model_dump(mode="json")],
        "states_no_links": False,
    }


def seed_link_proposals(studio: studio_support.Studio) -> dict[str, Any]:
    offering(studio)
    return {"scenario_id": TARGET}


def seed_link_read(studio: studio_support.Studio) -> dict[str, Any]:
    offering(studio)
    return {"scenario_id": SOURCE}


def seed_link_confirm(studio: studio_support.Studio) -> dict[str, Any]:
    return offering(studio)[1]


def seed_suspend(studio: studio_support.Studio) -> dict[str, Any]:
    customer, _ = offering(studio)
    customer.deployed(customer.scope, SOURCE)
    return {"scenario_id": SOURCE, "deployment_id": "dep-1", "cause_code": "wrong-results"}


def offered(studio: studio_support.Studio) -> tuple[StudioCustomer, dict[str, Any]]:
    """``alpha`` with a confirmed output, and the command publishing a result of it."""
    customer, offering_command = offering(studio)
    output_id = offering_command["offers"][0]["output_id"]
    link_support.confirm(
        customer,
        SOURCE,
        offers=(link_support.offer(output_id, offering_command["offers"][0]["meaning"]),),
        scope=customer.scope,
        approver=evidence(tenant_id=studio_support.TENANT),
        principal=principal(tenant_id=studio_support.TENANT),
        at=datetime.fromisoformat(studio_support.NOW),
    )
    return customer, {
        "scenario_id": SOURCE,
        "output_id": output_id,
        "result_key": "period-1",
        "content_base64": base64.b64encode(b'{"total": 1}').decode("ascii"),
        "media_type": "application/json",
        "data_origin": "SYNTHETIC",
        "simulated": True,
    }


def seed_publish(studio: studio_support.Studio) -> dict[str, Any]:
    return offered(studio)[1]


def _published(studio: studio_support.Studio) -> dict[str, Any]:
    customer, command = offered(studio)
    assert studio.ports.result_publisher is not None
    studio.ports.result_publisher.publish(
        customer.scope,
        SOURCE,
        command["output_id"],
        command["result_key"],
        body=b'{"total": 1}',
        media_type="application/json",
        data_origin="SYNTHETIC",
        simulated=True,
        published_by=AUTHOR,
    )
    return {"scenario_id": SOURCE, "output_id": command["output_id"], "result_key": command["result_key"]}


def seed_published(studio: studio_support.Studio) -> dict[str, Any]:
    return {**_published(studio), "reason": "made from a wrong input"}


def seed_result_read(studio: studio_support.Studio) -> dict[str, Any]:
    return _published(studio)


def seed_receipts(studio: studio_support.Studio) -> dict[str, Any]:
    _published(studio)
    return {"scenario_id": SOURCE}


def seed_query(withdraw: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in withdraw.items() if name != "reason"}


class _Mappings(model_support.Models):
    """The mapping builders of the customer model tests over the composed stores."""

    def __init__(self, customer: StudioCustomer) -> None:
        self.world = customer
        self.records = customer.records


def conflicting_model(studio: studio_support.Studio) -> StudioCustomer:
    """``alpha`` and ``beta`` give one field two meanings; both approved mappings are in the model."""
    customer, _ = offering(studio)
    assert studio.ports.approvals is not None
    mappings = _Mappings(customer)
    service = CustomerModelService(records=customer.records, approvals=studio.ports.approvals)
    for scenario_id, field in ((SOURCE, model_support.GROSS), (TARGET, model_support.NET)):
        mapping, domain_model = mappings.mapping(scenario_id, field, scope=customer.scope)
        approval = studio.ports.approvals.approve(
            approval_kind="SEMANTIC_MAPPING_APPROVAL",
            artifact=mapping,
            reviewed_digest=mapping.canonical_digest,
            version_ref=mappings.version_ref(customer.scope, mapping),
            approver=evidence(tenant_id=studio_support.TENANT),
            principal=principal(tenant_id=studio_support.TENANT),
            contributors=(),
        )
        service.contribute(
            customer.scope,
            scenario_id=scenario_id,
            mapping=mapping,
            domain_model=domain_model,
            approval=approval,
            actor=AUTHOR,
            at=datetime.fromisoformat(studio_support.NOW),
        )
    return customer


def seed_model_read(studio: studio_support.Studio) -> dict[str, Any]:
    conflicting_model(studio)
    return {}


def seed_term_decision(studio: studio_support.Studio) -> dict[str, Any]:
    customer = conflicting_model(studio)
    assert studio.ports.approvals is not None
    model = CustomerModelService(records=customer.records, approvals=studio.ports.approvals).current(customer.scope)
    assert model is not None
    term = next(item for item in model.terms if item.open_conflict)
    return {
        "term_id": term.term_id,
        "definition_digest": term.definitions[0].digest(),
        "reason": "finance reports use it",
        "model_ref": model.artifact_ref().model_dump(mode="json"),
    }


def _freeze_command() -> dict[str, Any]:
    return {
        "scenario_id": "regen-1",
        "work_item_id": studio_support.WORK_ITEM,
        "scenario_path": studio_support.LISTED_PATH,
        "criteria": [{"criterion_id": "total", "statement": "the total equals the sum of the lines"}],
        "data": [{"data_id": "orders", "content_base64": base64.b64encode(b"1;2").decode("ascii")}],
        "measures": [],
        "hand_built": [
            {"measure_id": name, "status": "NOT_RECORDED", "value": None, "unit": None, "evidence_ref": None}
            for name in ("time", "cost", "interventions")
        ],
        "hand_built_by": ["somebody-else"],
    }


def seed_freeze(studio: studio_support.Studio) -> dict[str, Any]:
    # The work item of the workspace comes with its first scenario.
    studio.walk_to("DRAFT")
    return _freeze_command()


def _frozen(studio: studio_support.Studio) -> tuple[SfxScope, RegenerationComparisons, str]:
    command = seed_freeze(studio)
    assert studio.ports.records is not None and studio.ports.scenario_list is not None
    service = RegenerationComparisons(studio.ports.records)
    record = service.freeze(
        studio_support.SCOPE,
        FreezeRequest(
            scenario_id=command["scenario_id"],
            work_item_id=command["work_item_id"],
            scenario_path=command["scenario_path"],
            criteria=[FrozenCriterion.model_validate(item) for item in command["criteria"]],
            data={"orders": b"1;2"},
            measures=[],
            hand_built=[Measurement.model_validate(item) for item in command["hand_built"]],
            hand_built_by=command["hand_built_by"],
        ),
        listed=studio.ports.scenario_list,
        author=AUTHOR,
        at=datetime.fromisoformat(studio_support.NOW),
    )
    return studio_support.SCOPE, service, record.criteria_digest


def seed_expectations_read(studio: studio_support.Studio) -> dict[str, Any]:
    _frozen(studio)
    return {"scenario_id": "regen-1"}


def seed_judge(studio: studio_support.Studio) -> dict[str, Any]:
    scope, service, digest = _frozen(studio)
    at = datetime.fromisoformat(studio_support.NOW)
    generator = c.PrincipalRef(principal_id="generator-1", actor_kind="AGENT")
    service.start_run(scope, "regen-1", run_id="run-1", criteria_digest=digest, generator=generator, at=at)
    service.finish_run(
        scope,
        "regen-1",
        run_id="run-1",
        data={"orders": b"1;2"},
        cost=Measurement.not_recorded("cost"),
        interventions=Measurement.not_recorded("interventions"),
        measures=[],
        at=at,
    )
    return {"scenario_id": "regen-1", "run_id": "run-1", "results": []}


DESCRIPTION = b"# Orders\n\n## Problem\n\nInvoices are matched by hand.\n\n## Goals\n\n- match every invoice\n"


def seed_takeover(studio: studio_support.Studio) -> dict[str, Any]:
    studio.walk_to("DRAFT")
    studio.ports = replace(studio.ports, malware_scanner=MarkerScannerDouble())
    document = {
        "source_id": "description",
        "origin": "description.md",
        "content_base64": base64.b64encode(DESCRIPTION).decode("ascii"),
    }
    return {
        "scenario_id": studio_support.SCENARIO,
        "mission_id": "mission-1",
        "scenario_name": "orders",
        "documents": [document],
    }


def seed_takeover_read(studio: studio_support.Studio) -> dict[str, Any]:
    command = seed_takeover(studio)
    studio.ok("sfx.takeover_take", **command)
    return {"scenario_id": studio_support.SCENARIO}


def seed_holding(studio: studio_support.Studio) -> dict[str, Any]:
    """A registered processing with released synthetic data; registering and intake have no door."""
    studio.walk_to("DRAFT")
    records, content = studio.ports.records, studio.ports.content_store
    assert records is not None and content is not None and studio.ports.content_eraser is not None
    scope, scenario_id = studio_support.SCOPE, studio_support.SCENARIO
    problem = records.current(scope, sfx_artifact_id(scenario_id, PROBLEM_KIND), c.BusinessProblemStatement)
    assert problem is not None
    ref = ProcessingRef(scope, problem.work_item_id, scenario_id, "processing-1")
    person = c.PrincipalRef(principal_id=studio_support.OPERATOR, actor_kind="HUMAN")
    plane = CustomerDataPlane(
        records=records,
        intake=SourceIntakeService(content_store=content, scanner=MarkerScannerDouble()),
        eraser=studio.ports.content_eraser,
        clock=studio.ports.clock,
    )
    plane.register(ref, _processing_record(ref, person, studio.ports.clock()))
    plane.intake(
        ref,
        environment_class="CUSTOMER_SANDBOX",
        requested=IntakeScope(scope.tenant_id, scope.workspace_id, "mission-1"),
        uploads=[upload(b"customer,amount\nsynthetic,10\n")],
        principal=person,
    )
    return {"scenario_id": scenario_id, "processing_id": "processing-1"}


def seed_deleted(studio: studio_support.Studio) -> dict[str, Any]:
    command = seed_holding(studio)
    studio.ok("sfx.data_processing_delete", **command)
    return command


def _processing_record(ref: ProcessingRef, person: c.PrincipalRef, at: datetime) -> CustomerDataProcessingRecord:
    return CustomerDataProcessingRecord.sealed(
        tenant_id=ref.scope.tenant_id,
        workspace_id=ref.scope.workspace_id,
        work_item_id=ref.work_item_id,
        scenario_id=ref.scenario_id,
        artifact_id=ref.artifact_id(),
        version=1,
        created_at=at,
        created_by=person,
        processing_id=ref.processing_id,
        mission_id="mission-1",
        data_origin="SYNTHETIC",
        legal_basis="synthetic test data",
        purpose="invoice reconciliation",
        environment_classes=("CUSTOMER_SANDBOX",),
        source_origins=("REF-1 synthetic generator",),
        retention_until=at + timedelta(days=30),
        sub_processors=(),
    )
