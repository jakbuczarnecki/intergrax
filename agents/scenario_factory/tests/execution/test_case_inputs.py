# © Artur Czarnecki. All rights reserved.

"""``ReleasedFixtures``: only a released, unchanged fixture source of the scenario resolves."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.intake import (
    IntakeRefusalCode,
    IntakeRefused,
    IntakeScope,
    SourceIntakeService,
    SourceUpload,
)
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.services.case_inputs import ReleasedFixtures
from agents.scenario_factory.services.product import INTAKE_KIND
from agents.scenario_factory.tests.intake import support as intake
from agents.scenario_factory.tests.persistence.support import Platform

SCOPE = SfxScope("tenant-lab", "ws-1")
BODY = b'{"invoice":"1"}'
NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Sources:
    def __init__(self, tmp_path: Path) -> None:
        self.records: SfxArtifactStore = Platform("in_memory", tmp_path).open().records
        self.records.open_scenario(SCOPE, work_item_id="wi-1", principal_id="operator", at=NOW)
        self.content = intake.content_store()
        self.version = 0

    def declare(self, **changes: Any) -> None:
        upload = SourceUpload(
            **{
                "source_id": "fixture.invoice",
                "source_kind": "JSON",
                "origin": "upload",
                "data_classification": "SYNTHETIC_LAB",
                "allowed_use_scope": "FIXTURE_ONLY",
                "content": BODY,
                **changes,
            }
        )
        scope = IntakeScope(SCOPE.tenant_id, SCOPE.workspace_id, "mission-1")
        service = SourceIntakeService(content_store=self.content, scanner=intake.MarkerScannerDouble())
        manifest = service.intake(authorized=scope, requested=scope, uploads=[upload]).manifest
        self.version += 1
        self.records.publish(
            SCOPE,
            manifest,
            work_item_id="wi-1",
            artifact_id=sfx_artifact_id("ref1", INTAKE_KIND, "mission-1"),
            version=self.version,
            at=NOW,
            principal_id="operator",
        )

    def resolve(self, tenant_id: str = "tenant-lab", scenario_id: str = "ref1") -> Any:
        return ReleasedFixtures(self.records, self.content).resolve(
            tenant_id=tenant_id, workspace_id="ws-1", scenario_id=scenario_id, fixture_refs=["fixture.invoice"]
        )


def test_a_released_fixture_resolves_to_its_bytes_and_digest(tmp_path: Path) -> None:
    sources = Sources(tmp_path)
    sources.declare()

    found = sources.resolve()["fixture.invoice"]

    assert (found.content, found.media_type) == (BODY, "application/json")
    assert found.ref.content_digest.startswith("sha256:")


@pytest.mark.parametrize(
    ("declarations", "code"),
    [
        ([], IntakeRefusalCode.NOT_RELEASED),
        ([{"allowed_use_scope": "DISCOVERY_ONLY"}], IntakeRefusalCode.NOT_FIXTURE_USE),
        ([{}, {"content": b'{"invoice":"2"}'}], IntakeRefusalCode.SOURCE_CHANGED),
        ([{"content": b"not json"}], IntakeRefusalCode.NOT_RELEASED),
    ],
)
def test_anything_else_refuses(tmp_path: Path, declarations: list[dict], code: IntakeRefusalCode) -> None:
    sources = Sources(tmp_path)
    for changes in declarations:
        sources.declare(**changes)

    with pytest.raises(IntakeRefused) as refused:
        sources.resolve()

    assert refused.value.code == code


def test_a_source_of_another_scenario_or_tenant_does_not_resolve(tmp_path: Path) -> None:
    sources = Sources(tmp_path)
    sources.declare()

    for changes in ({"scenario_id": "other"}, {"tenant_id": "tenant-other"}):
        with pytest.raises(IntakeRefused) as refused:
            sources.resolve(**changes)
        assert refused.value.code == IntakeRefusalCode.NOT_RELEASED
