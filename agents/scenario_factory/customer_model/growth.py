# © Artur Czarnecki. All rights reserved.

"""How the terms change when one scenario contributes its approved mapping; no store, no decision."""

from __future__ import annotations

from collections.abc import Iterable

from ..specification.domain_model import FamilyDomainModel
from ..specification.semantic_mapping import FieldMapping, SemanticMapping
from .contracts import CustomerTerm, TermDefinition, TermNeed


def _definitions_of(model: FamilyDomainModel, mapping: SemanticMapping) -> dict[tuple[str, str], TermDefinition]:
    """Only mapped fields: a field no column feeds is not something the scenario needs."""
    fields = {(entity.entity_id, item.field_id): item for entity in model.entities for item in entity.fields}

    def units(item: FieldMapping) -> tuple[str, ...]:
        return item.accepted_units or (() if item.unit is None else (item.unit,))

    return {
        (item.entity_id, item.field_id): TermDefinition(
            meaning=" ".join(fields[(item.entity_id, item.field_id)].meaning.split()),
            field_type=fields[(item.entity_id, item.field_id)].field_type,
            units=units(item),
        )
        for item in mapping.field_mappings
        if (item.entity_id, item.field_id) in fields
    }


def _term(
    entity_id: str,
    field_id: str,
    needs: Iterable[tuple[TermNeed, TermDefinition]],
    previous: CustomerTerm | None,
) -> CustomerTerm:
    pairs = sorted(needs, key=lambda pair: pair[0].scenario_id)
    definitions = {need.definition_digest: definition for need, definition in pairs}
    decision = None
    if previous is not None and previous.decision is not None:
        decision = previous.decision
        chosen = decision.definition_digest
        known = {(need.scenario_id, need.definition_digest) for need in previous.needs}
        # A person decided over these scenarios: a new one that means otherwise reopens the conflict.
        unseen = {(need.scenario_id, need.definition_digest) for need, _ in pairs} - known
        if chosen not in definitions or len(definitions) < 2 or any(digest != chosen for _, digest in unseen):
            decision = None
    return CustomerTerm(
        term_id=f"{entity_id}.{field_id}",
        entity_id=entity_id,
        field_id=field_id,
        definitions=tuple(definitions[digest] for digest in sorted(definitions)),
        needs=tuple(need for need, _ in pairs),
        decision=decision,
    )


def grown_terms(
    terms: tuple[CustomerTerm, ...], scenario_id: str, model: FamilyDomainModel, mapping: SemanticMapping
) -> tuple[CustomerTerm, ...]:
    """The scenario's earlier needs are replaced; a term no scenario needs leaves."""
    before = {(term.entity_id, term.field_id): term for term in terms}
    needs: dict[tuple[str, str], list[tuple[TermNeed, TermDefinition]]] = {}
    for key, term in before.items():
        known = {definition.digest(): definition for definition in term.definitions}
        needs[key] = [(need, known[need.definition_digest]) for need in term.needs if need.scenario_id != scenario_id]
    for key, definition in _definitions_of(model, mapping).items():
        need = TermNeed(
            scenario_id=scenario_id, mapping_ref=mapping.artifact_ref(), definition_digest=definition.digest()
        )
        needs.setdefault(key, []).append((need, definition))
    return tuple(_term(key[0], key[1], pairs, before.get(key)) for key, pairs in sorted(needs.items()) if pairs)
