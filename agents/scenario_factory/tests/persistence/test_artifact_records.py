# © Artur Czarnecki. All rights reserved.

"""Append-only versions, compare-and-swap and tenant isolation (SFX-P5-05)."""

from __future__ import annotations

import pytest
from agents.scenario_factory.contracts import ScenarioBlueprint
from agents.scenario_factory.persistence import (
    SfxConflict,
    SfxNotFound,
    SfxScope,
    SfxScopeViolation,
)
from agents.scenario_factory.tests.persistence.support import (
    FOREIGN_SCOPES,
    SCOPE,
    WORK_ITEM,
    Backend,
    at,
    blueprint,
    lifecycle,
)
from intergrax.collaborative_work.content_storage import ArtifactContentIntegrityError

pytestmark = pytest.mark.unit

_ARTIFACT = "sfx:ref1:blueprint"


def test_versions_are_appended_and_read_back(backend: Backend) -> None:
    first, second = blueprint(1), blueprint(2)
    backend.records.append(SCOPE, first)
    backend.records.append(SCOPE, second)

    assert backend.records.current(SCOPE, _ARTIFACT, ScenarioBlueprint) == second
    assert backend.records.get(SCOPE, _ARTIFACT, 1, ScenarioBlueprint) == first
    assert backend.records.history(SCOPE, _ARTIFACT, ScenarioBlueprint) == (first, second)


def test_a_published_version_is_never_overwritten(backend: Backend) -> None:
    first = blueprint(1)
    backend.records.append(SCOPE, first)

    with pytest.raises(SfxConflict):
        backend.records.append(SCOPE, blueprint(1, slug="other"))
    with pytest.raises(SfxConflict):
        backend.records.append(SCOPE, blueprint(3))
    assert backend.records.history(SCOPE, _ARTIFACT, ScenarioBlueprint) == (first,)


@pytest.mark.parametrize("foreign", FOREIGN_SCOPES)
def test_every_read_and_write_is_denied_across_scopes(backend: Backend, foreign: SfxScope) -> None:
    record = blueprint(1)
    backend.records.append(SCOPE, record)

    assert backend.records.current(foreign, _ARTIFACT, ScenarioBlueprint) is None
    assert backend.records.get(foreign, _ARTIFACT, 1, ScenarioBlueprint) is None
    assert backend.records.history(foreign, _ARTIFACT, ScenarioBlueprint) == ()
    assert backend.records.artifact_ids(foreign, WORK_ITEM) == ()
    assert backend.records.current_version_number(foreign, _ARTIFACT) == 0
    with pytest.raises(SfxNotFound):
        backend.records.require_reference(foreign, "ref1", record.artifact_ref())
    with pytest.raises(SfxNotFound):
        backend.records.require_work_item(foreign, WORK_ITEM)
    with pytest.raises(SfxScopeViolation):
        backend.records.append(foreign, blueprint(2))
    assert backend.records.get_decision_binding(foreign, "binding-1") is None


def test_padded_scope_is_refused() -> None:
    with pytest.raises(SfxScopeViolation):
        SfxScope("tenant-a ", "workspace-a")


def test_records_need_a_work_item(backend: Backend) -> None:
    with pytest.raises(SfxConflict):
        backend.records.open_scenario(SCOPE, work_item_id=WORK_ITEM, principal_id="user-1", at=at(0))
    with pytest.raises(SfxNotFound):
        backend.records.require_work_item(SCOPE, "missing")


def test_lifecycle_records_cannot_bypass_their_adapter(backend: Backend) -> None:
    with pytest.raises(SfxScopeViolation):
        backend.records.append(SCOPE, lifecycle(None, "DRAFT"))


def test_tampered_content_fails_closed(backend: Backend) -> None:
    backend.records.append(SCOPE, blueprint(1))
    for key, stored in list(backend.content.objects.items()):
        backend.content.put(key, stored.body.replace(b"LAB", b"PRD"))

    with pytest.raises(ArtifactContentIntegrityError):
        backend.records.current(SCOPE, _ARTIFACT, ScenarioBlueprint)
