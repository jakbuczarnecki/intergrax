# © Artur Czarnecki. All rights reserved.

"""Two synthetic scenarios with approved mappings over the real store and Collaborative Work (tests only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from intergrax.collaborative_work.decision_binding_composition import (
    build_collaborative_decision_binding_service,
)
from intergrax.collaborative_work.in_memory_repository import InMemoryCollaborativeDecisionBindingRepository
from intergrax.contracts.collaborative_work import WorkArtifactVersionRef

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import ScenarioApprovalService
from agents.scenario_factory.customer_model import CustomerDomainModel, CustomerModelService
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import CUSTOMER_MODEL_WORK_ITEM
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.specification.domain_model import DomainEntity, DomainField, FamilyDomainModel
from agents.scenario_factory.specification.semantic_mapping import (
    FieldMapping,
    SemanticMapping,
    SourceColumn,
    SourceTable,
)
from agents.scenario_factory.tests.blueprint.support import Harness, evidence, principal
from agents.scenario_factory.tests.register.support import AT, SCOPE, World
from agents.scenario_factory.tests.resolution.support import NOW

AUTHOR = c.PrincipalRef(principal_id="user-author", actor_kind="HUMAN")
#: ``(field id, meaning, type, unit)``.
Field = tuple[str, str, str, str | None]
ORDER_ID: Field = ("order_id", "the number of the order", "IDENTIFIER", None)
GROSS: Field = ("amount", "the gross amount", "MONEY", "PLN")
NET: Field = ("amount", "the net amount", "MONEY", "PLN")


class Models:
    def __init__(self, tmp_path: Path) -> None:
        self.world = World(tmp_path)
        self.records = self.world.records
        self.bindings = InMemoryCollaborativeDecisionBindingRepository()
        self.mapping_approvals = self._approvals(Harness())
        self.approvals = self._approvals(Harness(work_item=CUSTOMER_MODEL_WORK_ITEM))
        self.service = CustomerModelService(records=self.records, approvals=self.approvals)

    def close(self) -> None:
        self.world.close()

    def without_bindings(self) -> CustomerModelService:
        """The same records, read where the decision bindings are gone."""
        self.bindings = InMemoryCollaborativeDecisionBindingRepository()
        approvals = self._approvals(Harness(work_item=CUSTOMER_MODEL_WORK_ITEM))
        return CustomerModelService(records=self.records, approvals=approvals)

    def _approvals(self, harness: Harness) -> ScenarioApprovalService:
        return ScenarioApprovalService(
            bindings=build_collaborative_decision_binding_service(
                work_item_repository=self.records._work_items,
                work_artifact_version_repository=self.records._versions,
                binding_repository=self.bindings,
                enforcement_gate=harness.gate,
                clock=lambda: NOW,
            ),
            artifact_versions=self.records._versions,
            authority=harness.gate,
            decisions=PlatformApprovalDecisions(
                human_records=harness.human_records, finalizations=harness.finalizations
            ),
        )

    def _put[RecordT: c.SfxArtifactRecord](self, scope: SfxScope, record: RecordT) -> RecordT:
        self.records.append(scope, record)
        return record

    def mapping(
        self, scenario_id: str, *fields: Field, unmapped: tuple[str, ...] = (), scope: SfxScope = SCOPE
    ) -> tuple[SemanticMapping, FamilyDomainModel]:
        """A stored domain model and mapping of one scenario, the next version when it has some."""
        if self.records.current_version_number(scope, sfx_artifact_id(scenario_id, "lifecycle")) == 0:
            self.world.state(scope, scenario_id, "SPECIFIED")
        model_id = sfx_artifact_id(scenario_id, "domain-model")
        mapping_id = sfx_artifact_id(scenario_id, "semantic-mapping")
        declared = [(name, meaning, kind) for name, meaning, kind, _ in fields]
        declared += [(name, f"the {name}", "TEXT") for name in unmapped]
        model = self._put(
            scope,
            FamilyDomainModel.sealed(
                **self.world._envelope(
                    scope, scenario_id, model_id, version=1 + self.records.current_version_number(scope, model_id)
                ),
                family_id="orders",
                entities=(
                    DomainEntity(
                        entity_id="order",
                        meaning="a customer order",
                        fields=tuple(
                            DomainField(field_id=name, meaning=meaning, field_type=kind, required=False)  # type: ignore[arg-type]
                            for name, meaning, kind in declared
                        ),
                    ),
                ),
            ),
        )
        mapping = self._put(
            scope,
            SemanticMapping.sealed(
                **self.world._envelope(
                    scope, scenario_id, mapping_id, version=1 + self.records.current_version_number(scope, mapping_id)
                ),
                domain_model_ref=model.artifact_ref(),
                source_tables=(
                    SourceTable(
                        name="orders",
                        columns=tuple(
                            SourceColumn(name=name, column_type="TEXT", units=()) for name, _, _, _ in fields
                        ),
                    ),
                ),
                field_mappings=tuple(
                    FieldMapping(entity_id="order", field_id=name, table="orders", column=name, unit=unit)
                    for name, _, _, unit in fields
                ),
                unmapped_fields=(),
            ),
        )
        return mapping, model

    def version_ref(self, scope: SfxScope, record: c.SfxArtifactRecord) -> WorkArtifactVersionRef:
        stored = self.records.require_reference(scope, record.scenario_id, record.artifact_ref())
        return WorkArtifactVersionRef(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=stored.work_item_id,
            work_artifact_id=stored.work_artifact_id,
            work_artifact_version_id=stored.work_artifact_version_id,
        )

    def approval(self, mapping: SemanticMapping, scope: SfxScope = SCOPE) -> c.ScenarioApprovalRef:
        return self.mapping_approvals.approve(
            approval_kind="SEMANTIC_MAPPING_APPROVAL",
            artifact=mapping,
            reviewed_digest=mapping.canonical_digest,
            version_ref=self.version_ref(scope, mapping),
            approver=evidence(),
            principal=principal(),
            contributors=(),
        )

    def contribute(self, scenario_id: str, *fields: Field, **options: Any) -> CustomerDomainModel:
        mapping, model = self.mapping(scenario_id, *fields, **options)
        return self.service.contribute(
            SCOPE,
            scenario_id=scenario_id,
            mapping=mapping,
            domain_model=model,
            approval=self.approval(mapping),
            actor=AUTHOR,
            at=AT,
        )

    def decide(self, term_id: str, meaning: str, **changes: Any) -> CustomerDomainModel:
        model = self.service.current(SCOPE)
        assert model is not None
        term = next(item for item in model.terms if item.term_id == term_id)
        chosen = next(item for item in term.definitions if item.meaning == meaning)
        arguments: dict[str, Any] = {
            "term_id": term_id,
            "definition_digest": chosen.digest(),
            "reason": "finance reports use it",
            "model_ref": model.artifact_ref(),
            "approver": evidence(),
            "principal": principal(),
            "at": AT,
            **changes,
        }
        return self.service.decide(SCOPE, **arguments)
