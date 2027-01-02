# © Artur Czarnecki. All rights reserved.

"""The customer domain model grows from approved mappings; a person decides conflicts (SFP-S16-03)."""

from __future__ import annotations

from datetime import datetime
from typing import Final

from intergrax.contracts.collaborative_work import CollaborativePrincipal, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..blueprint.approval import ScenarioApprovalService
from ..canonical import canonical_digest
from ..contracts import PrincipalRef, ScenarioApprovalRef
from ..contracts.base import ArtifactVersionRef
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from ..persistence.scope import CUSTOMER_MODEL_KIND, CUSTOMER_MODEL_WORK_ITEM
from ..register.membership import live_scenarios
from ..specification.domain_model import FamilyDomainModel
from ..specification.mapping_use import MAPPING_APPROVAL_KIND
from ..specification.semantic_mapping import SemanticMapping
from .contracts import CustomerDomainModel, CustomerTerm, TermDecision, TermDefinition
from .errors import CustomerModelRefused
from .growth import grown_terms

CHOICE_KIND: Final = "CUSTOMER_TERM_DECISION"
_ARTIFACT: Final = sfx_artifact_id(CUSTOMER_MODEL_WORK_ITEM, CUSTOMER_MODEL_KIND)


def _choice_digest(term_id: str, definition_digest: str, reason: str) -> str:
    return canonical_digest({"term_id": term_id, "definition": definition_digest, "reason": reason})


class CustomerModelService:
    def __init__(self, *, records: SfxArtifactStore, approvals: ScenarioApprovalService) -> None:
        self._records = records
        self._approvals = approvals

    def current(self, scope: SfxScope) -> CustomerDomainModel | None:
        return self._records.current(scope, _ARTIFACT, CustomerDomainModel)

    def contribute(
        self,
        scope: SfxScope,
        *,
        scenario_id: str,
        mapping: SemanticMapping,
        domain_model: FamilyDomainModel,
        approval: ScenarioApprovalRef,
        actor: PrincipalRef,
        at: datetime,
    ) -> CustomerDomainModel:
        """Take into the model what this scenario's approved mapping uses, and nothing else."""
        self._require_approved_mapping(scope, scenario_id, mapping, domain_model, approval)
        current = self.current(scope)
        terms = grown_terms(() if current is None else current.terms, scenario_id, domain_model, mapping)
        if current is not None and current.terms == terms:
            return current
        contributors = set() if current is None else set(current.contributors)
        contributors |= {actor.principal_id, mapping.created_by.principal_id, domain_model.created_by.principal_id}
        return self._append(scope, current, terms, tuple(sorted(contributors)), actor=actor, at=at)

    def decide(
        self,
        scope: SfxScope,
        *,
        term_id: str,
        definition_digest: str,
        reason: str,
        model_ref: ArtifactVersionRef,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        at: datetime,
    ) -> CustomerDomainModel:
        """Decide an open conflict; ``approver`` and ``principal`` come from the door."""
        model = self.current(scope)
        if model is None or model.artifact_ref() != model_ref:
            raise CustomerModelRefused("sfx.customer_model.stale_model", "decide on the current model version")
        term = self._term(model, term_id)
        if not term.open_conflict:
            raise CustomerModelRefused("sfx.customer_model.no_conflict", f"term {term_id} has no open conflict")
        if definition_digest not in {item.digest() for item in term.definitions}:
            raise CustomerModelRefused("sfx.customer_model.unknown_definition", f"term {term_id}: choose one shown")
        if not reason.strip():
            raise CustomerModelRefused("sfx.customer_model.no_reason", f"term {term_id}: state why this meaning holds")
        stored = self._records.require_reference(scope, CUSTOMER_MODEL_WORK_ITEM, model_ref)
        choice = self._approvals.choose(
            choice_kind=CHOICE_KIND,
            artifact=model,
            choice_digest=_choice_digest(term_id, definition_digest, reason),
            version_ref=WorkArtifactVersionRef(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=stored.work_item_id,
                work_artifact_id=stored.work_artifact_id,
                work_artifact_version_id=stored.work_artifact_version_id,
            ),
            approver=approver,
            principal=principal,
            contributors=_authors(model),
            reason=reason,
        )
        decider = PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN")
        decision = TermDecision(
            definition_digest=definition_digest,
            reason=reason,
            decided_by=decider,
            binding_id=choice.binding_id,
            model_ref=model_ref,
        )
        terms = tuple(
            item.model_copy(update={"decision": decision}) if item.term_id == term_id else item for item in model.terms
        )
        return self._append(scope, model, terms, model.contributors, actor=decider, at=at)

    def conflicts(self, scope: SfxScope) -> tuple[CustomerTerm, ...]:
        """Every open conflict with its definitions and the scenarios behind each."""
        model = self.current(scope)
        return () if model is None else tuple(term for term in model.terms if term.open_conflict)

    def definition_of(self, scope: SfxScope, term_id: str) -> TermDefinition:
        """The one definition every scenario of the customer uses; refused while a conflict is open."""
        model = self.current(scope)
        if model is None:
            raise CustomerModelRefused("sfx.customer_model.unknown_term", f"no scenario needs the term {term_id}")
        return self._definition(scope, self._term(model, term_id))

    def definitions_for(self, scope: SfxScope, scenario_id: str) -> tuple[tuple[str, TermDefinition], ...]:
        """All the terms one scenario needs; one open conflict refuses the whole answer."""
        model = self.current(scope)
        needed = [
            term
            for term in (() if model is None else model.terms)
            if any(need.scenario_id == scenario_id for need in term.needs)
        ]
        if not needed:
            raise CustomerModelRefused(
                "sfx.customer_model.not_contributed",
                f"scenario {scenario_id} has no term in the model; contribute its approved mapping first",
            )
        return tuple((term.term_id, self._definition(scope, term)) for term in needed)

    def _definition(self, scope: SfxScope, term: CustomerTerm) -> TermDefinition:
        if term.open_conflict:
            raise CustomerModelRefused(
                "sfx.customer_model.conflict_open",
                f"term {term.term_id} has {len(term.definitions)} meanings; a person decides before either is used",
            )
        if term.decision is None:
            return term.definitions[0]
        self._require_decision(scope, term.term_id, term.decision)
        return next(item for item in term.definitions if item.digest() == term.decision.definition_digest)

    def _require_decision(self, scope: SfxScope, term_id: str, decision: TermDecision) -> None:
        history = self._records.history(scope, _ARTIFACT, CustomerDomainModel)
        reviewed = next((item for item in history if item.artifact_ref() == decision.model_ref), None)
        if reviewed is None:
            raise CustomerModelRefused(
                "sfx.customer_model.decision_unbacked", f"term {term_id}: the decided version is missing"
            )
        self._approvals.require_choice(
            choice_kind=CHOICE_KIND,
            artifact=reviewed,
            choice_digest=_choice_digest(term_id, decision.definition_digest, decision.reason),
            binding_id=decision.binding_id,
            approver_principal_id=decision.decided_by.principal_id,
            contributors=_authors(reviewed),
        )

    def _require_approved_mapping(
        self,
        scope: SfxScope,
        scenario_id: str,
        mapping: SemanticMapping,
        domain_model: FamilyDomainModel,
        approval: ScenarioApprovalRef,
    ) -> None:
        if mapping.scenario_id != scenario_id or scenario_id not in live_scenarios(self._records, scope):
            raise CustomerModelRefused(
                "sfx.customer_model.unknown_scenario",
                f"the mapping is not of a live scenario {scenario_id} of this customer",
            )
        scope.require(tenant_id=mapping.tenant_id, workspace_id=mapping.workspace_id)
        if mapping.domain_model_ref != domain_model.artifact_ref():
            raise CustomerModelRefused(
                "sfx.customer_model.other_domain_model", "give the model the mapping was made for"
            )
        self._records.require_reference(scope, scenario_id, mapping.artifact_ref())
        domain_model.verify_digest()
        self._approvals.require_valid(approval, mapping, approval_kind=MAPPING_APPROVAL_KIND, contributors=())

    def _term(self, model: CustomerDomainModel, term_id: str) -> CustomerTerm:
        found = next((item for item in model.terms if item.term_id == term_id), None)
        if found is None:
            raise CustomerModelRefused("sfx.customer_model.unknown_term", f"no scenario needs the term {term_id}")
        return found

    def _append(
        self,
        scope: SfxScope,
        current: CustomerDomainModel | None,
        terms: tuple[CustomerTerm, ...],
        contributors: tuple[str, ...],
        *,
        actor: PrincipalRef,
        at: datetime,
    ) -> CustomerDomainModel:
        model = CustomerDomainModel.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=CUSTOMER_MODEL_WORK_ITEM,
            scenario_id=CUSTOMER_MODEL_WORK_ITEM,
            artifact_id=_ARTIFACT,
            version=1 if current is None else current.version + 1,
            created_at=at.isoformat(),
            created_by=actor,
            terms=terms,
            contributors=contributors,
        )
        try:
            self._records.open_scenario(
                scope, work_item_id=CUSTOMER_MODEL_WORK_ITEM, principal_id=actor.principal_id, at=at
            )
        except SfxConflict:
            self._records.require_work_item(scope, CUSTOMER_MODEL_WORK_ITEM)
        self._records.append_envelope(scope, model)
        return model


def _authors(model: CustomerDomainModel) -> tuple[PrincipalRef, ...]:
    return tuple(PrincipalRef(principal_id=item, actor_kind="HUMAN") for item in model.contributors)
