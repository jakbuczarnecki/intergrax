# © Artur Czarnecki. All rights reserved.

"""Who wrote what a person is asked to approve: the input of the self-approval check (OD-SFX-18)."""

from __future__ import annotations

from ..contracts import ArtifactVersionRef, BusinessScenarioSpecification, PrincipalRef, ScenarioBlueprint
from ..persistence import SfxArtifactStore, SfxScope


def artifact_author(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, ref: ArtifactVersionRef
) -> PrincipalRef:
    """The principal the store recorded for one exact version."""
    stored = records.require_reference(scope, scenario_id, ref)
    return PrincipalRef(principal_id=stored.created_by_principal_id, actor_kind="HUMAN")


def blueprint_contributors(
    records: SfxArtifactStore, scope: SfxScope, blueprint: ScenarioBlueprint
) -> tuple[PrincipalRef, ...]:
    """Every author of this blueprint and its specification, up to the exact versions a person decides on.

    A person who only answered discovery questions wrote no artifact and is not named: the business
    owner whose answers were written up by somebody else may decide.
    """
    ref = blueprint.specification_ref
    recorded = artifact_author(records, scope, blueprint.scenario_id, ref)
    authors = {
        item.created_by.principal_id: item.created_by
        for item in (
            *(
                item
                for item in records.history(scope, blueprint.artifact_id, ScenarioBlueprint)
                if item.version <= blueprint.version
            ),
            *(
                item
                for item in records.history(scope, ref.artifact_id, BusinessScenarioSpecification)
                if item.version <= ref.version
            ),
        )
    }
    authors.setdefault(recorded.principal_id, recorded)
    return tuple(authors[key] for key in sorted(authors))
