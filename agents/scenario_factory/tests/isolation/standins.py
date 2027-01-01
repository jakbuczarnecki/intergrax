# © Artur Czarnecki. All rights reserved.

"""Deliberately leaking stand-ins: one seeded violation per path, so the suite itself is tested."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from intergrax.integrations.contracts.object_storage import StoredObject

from agents.scenario_factory.contracts import BusinessProblemStatement
from agents.scenario_factory.intake import (
    IntakeOutcome,
    IntakeScope,
    ObjectStorageContentEraser,
    SourceIntakeService,
    SourceUpload,
)
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.tests.persistence.support import DictObjectStorage

from .world import VICTIM, World


class ForgivingIntake(SourceIntakeService):
    """Takes the scope the caller asks for instead of the one it is authorized for."""

    def intake(
        self, *, authorized: IntakeScope, requested: IntakeScope, uploads: Sequence[SourceUpload]
    ) -> IntakeOutcome:
        return super().intake(authorized=requested, requested=requested, uploads=uploads)


class UnscopedStorage(DictObjectStorage):
    """Finds content by its digest alone, whoever stored it."""

    def __init__(self, shared: DictObjectStorage) -> None:
        super().__init__()
        self.objects = shared.objects

    def get(self, key: str) -> StoredObject | None:
        found = super().get(key)
        if found is not None:
            return found
        digest = key.rsplit("/", 1)[1]
        return next((item for other, item in self.objects.items() if other.rsplit("/", 1)[1] == digest), None)


class _OverScopes(SfxArtifactStore):
    """Base of the leaking record stores: the same ports, reads that also look at the victim."""

    def __init__(self, inner: SfxArtifactStore) -> None:
        super().__init__(
            work_items=inner._work_items,
            artifacts=inner._artifacts,
            versions=inner._versions,
            publication=inner._publication,
            content=inner._content,
            decision_bindings=inner._bindings,
        )


class UnscopedRecords(_OverScopes):
    """Answers from the victim's records first, as a store without a tenant filter would."""

    def current(self, scope: SfxScope, artifact_id: str, record_type: type[Any]) -> Any:
        found = super().current(VICTIM, artifact_id, record_type)
        return found if found is not None else super().current(scope, artifact_id, record_type)

    def artifact_ids(self, scope: SfxScope, work_item_id: str) -> tuple[str, ...]:
        own = super().artifact_ids(scope, work_item_id)
        return tuple(sorted({*own, *super().artifact_ids(VICTIM, work_item_id)}))


class MixedUpRecords(_OverScopes):
    """The caller's own record with the victim's text in it, as a cache keyed without the tenant would."""

    def current(self, scope: SfxScope, artifact_id: str, record_type: type[Any]) -> Any:
        own = super().current(scope, artifact_id, record_type)
        if record_type is not BusinessProblemStatement or own is None:
            return own
        other = super().current(VICTIM, artifact_id, BusinessProblemStatement)
        assert other is not None
        fields = own.model_dump(mode="json", exclude={"canonical_digest"})
        fields["problem_text_untrusted"] = other.problem_text_untrusted
        return BusinessProblemStatement.sealed(**fields)


class ChattyRecords(_OverScopes):
    """Returns nothing foreign, but writes the victim's record into the log while serving another."""

    def current(self, scope: SfxScope, artifact_id: str, record_type: type[Any]) -> Any:
        if scope != VICTIM:
            nearest = super().current(VICTIM, artifact_id, record_type)
            logging.getLogger(__name__).warning("lookup miss, nearest: %r", nearest)
        return super().current(scope, artifact_id, record_type)


class EraserOfEveryTenant(ObjectStorageContentEraser):
    """Erases the digest wherever it is stored."""

    def __init__(self, storage: DictObjectStorage) -> None:
        super().__init__(storage)
        self._all = storage

    def erase(self, *, tenant_id: str, workspace_id: str, content_digest: str) -> None:
        tail = "/sha256/" + content_digest.removeprefix("sha256:")
        for key in [key for key in self._all.objects if key.endswith(tail)]:
            self._all.delete(key)


def seed_intake(world: World) -> None:
    world.intake_service = ForgivingIntake(content_store=world.content_store(), scanner=world.intake_service._scanner)


def seed_storage(world: World) -> None:
    world.storage = UnscopedStorage(world.storage)


def seed_records(world: World) -> None:
    world.records = UnscopedRecords(world.records)


def seed_model_context(world: World) -> None:
    world.records = MixedUpRecords(world.records)


def seed_logging(world: World) -> None:
    world.records = ChattyRecords(world.records)


def seed_eraser(world: World) -> None:
    world.eraser_type = EraserOfEveryTenant
