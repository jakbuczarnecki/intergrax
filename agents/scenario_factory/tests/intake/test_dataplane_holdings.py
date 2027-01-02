# © Artur Czarnecki. All rights reserved.

"""SFP-S7-02: equal bytes of two processings are two holdings; deleting one leaves the other."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from intergrax.collaborative_work.content_storage import ArtifactContentPersistenceError
from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory.intake import (
    IntakeRefusalCode,
    IntakeRefused,
    ObjectStorageContentEraser,
    ProcessingRef,
    SourceIntakeService,
)
from agents.scenario_factory.tests.persistence import support as stores

from .support import upload
from .test_dataplane import _BODY, _EXPIRY, _HUMAN, _MARKER, _REF, _record, _World

pytestmark = pytest.mark.unit

_DIGEST = compute_sha256_content_digest(_BODY)
_OTHER_ITEM = "work-item-ref2"
_OTHER = ProcessingRef(stores.SCOPE, _OTHER_ITEM, stores.SCENARIO, "processing:2")


class _SharedLayoutIntake(SourceIntakeService):
    """The layout before per-holding objects: everything released into the workspace scope."""

    def releasing_into(self, content_workspace: str) -> SourceIntakeService:
        return self


class _HookEraser(ObjectStorageContentEraser):
    """Test double: runs ``hook`` once, before the first erasure."""

    def __init__(self, storage: Any, hook: Callable[[], object]) -> None:
        super().__init__(storage)
        self._hook: Callable[[], object] | None = hook

    def erase(self, *, tenant_id: str, workspace_id: str, content_digest: str) -> None:
        hook, self._hook = self._hook, None
        if hook is not None:
            hook()
        super().erase(tenant_id=tenant_id, workspace_id=workspace_id, content_digest=content_digest)


def _interrupt() -> None:
    raise ConnectionError("storage went away")


@pytest.fixture(params=["in_memory", "sqlite"])
def world(request: pytest.FixtureRequest, tmp_path: Path) -> _World:
    built = _World(tmp_path, request.param)
    built.backend.records.open_scenario(stores.SCOPE, work_item_id=_OTHER_ITEM, principal_id="user-1", at=stores.at(0))
    return built


def _old_layout(world: _World) -> None:
    """Both processings take the same bytes in, as the earlier code stored them."""
    current = world.plane
    service = _SharedLayoutIntake(
        content_store=current._intake.content_store,  # the same store, the earlier release rule
        scanner=current._intake._scanner,
    )
    world.plane = type(current)(
        records=world.backend.records,
        intake=service,
        eraser=ObjectStorageContentEraser(world.backend.content),
        clock=world.now,
    )
    _both(world)
    world.plane = current


def _both(world: _World, expiry_of_first: int = _EXPIRY) -> None:
    world.plane.register(_REF, _record(retention_until=stores.at(expiry_of_first)))
    world.plane.register(_OTHER, _record(_OTHER))
    world.take_in()
    world.take_in(ref=_OTHER)


def _gone(world: _World, ref: ProcessingRef) -> None:
    with pytest.raises(IntakeRefused) as closed:
        world.plane.content(ref, _DIGEST)
    assert closed.value.code == IntakeRefusalCode.PROCESSING_CLOSED
    assert world.plane.verify_deletion(ref).outcome == "OWNED_STORES_ERASED"


def test_equal_bytes_of_two_processings_are_two_objects(world: _World) -> None:
    _both(world)
    assert world.copies() == 2

    world.plane.delete(_REF, principal=_HUMAN)

    _gone(world, _REF)
    assert world.plane.content(_OTHER, _DIGEST) == _BODY
    assert world.copies() == 1
    world.plane.delete(_OTHER, principal=_HUMAN)
    _gone(world, _OTHER)
    assert world.copies() == 0


def test_the_expiry_of_one_leaves_the_other(world: _World) -> None:
    _both(world, expiry_of_first=10)
    world.minute = 10

    (proof,) = world.plane.purge_expired(stores.SCOPE, stores.WORK_ITEM, principal=_HUMAN)

    assert proof.outcome == "OWNED_STORES_ERASED"
    _gone(world, _REF)
    assert world.plane.content(_OTHER, _DIGEST) == _BODY
    assert world.copies() == 1


def test_equal_bytes_of_two_sources_of_one_processing_are_all_deleted(world: _World) -> None:
    world.plane.register(_REF, _record())
    world.take_in(uploads=[upload(_BODY), upload(_BODY, source_id="source-2")])
    assert world.copies() == 1

    world.plane.delete(_REF, principal=_HUMAN)

    _gone(world, _REF)
    assert world.copies() == 0


def test_a_processing_reads_only_what_it_holds(world: _World) -> None:
    world.plane.register(_REF, _record())
    world.plane.register(_OTHER, _record(_OTHER))
    world.take_in()

    with pytest.raises(IntakeRefused) as refused:
        world.plane.content(_OTHER, _DIGEST)

    assert refused.value.code == IntakeRefusalCode.NOT_RELEASED
    assert world.plane.content(_REF, _DIGEST) == _BODY


@pytest.mark.parametrize("old_layout", [False, True])
def test_an_interrupted_deletion_is_repeated(world: _World, old_layout: bool) -> None:
    _old_layout(world) if old_layout else _both(world)
    broken = world.with_eraser(_HookEraser(world.backend.content, _interrupt))
    with pytest.raises(ConnectionError):
        broken.delete(_REF, principal=_HUMAN)
    with pytest.raises(IntakeRefused) as unproven:
        world.plane.verify_deletion(_REF)
    assert unproven.value.code == IntakeRefusalCode.DELETION_UNPROVEN

    world.plane.delete(_REF, principal=_HUMAN)
    world.plane.delete(_REF, principal=_HUMAN)

    _gone(world, _REF)
    assert world.plane.content(_OTHER, _DIGEST) == _BODY
    assert world.copies() == 1


@pytest.mark.parametrize("old_layout", [False, True])
def test_two_deletions_at_once_leave_nothing(world: _World, old_layout: bool) -> None:
    _old_layout(world) if old_layout else _both(world)
    racing = world.with_eraser(_HookEraser(world.backend.content, lambda: world.plane.delete(_OTHER, principal=_HUMAN)))

    racing.delete(_REF, principal=_HUMAN)

    _gone(world, _REF)
    _gone(world, _OTHER)
    assert world.copies() == 0


def test_old_data_stays_with_the_other_holder(world: _World) -> None:
    _old_layout(world)
    assert world.copies() == 1
    assert world.plane.content(_OTHER, _DIGEST) == _BODY

    world.plane.delete(_REF, principal=_HUMAN)

    _gone(world, _REF)
    assert world.plane.content(_OTHER, _DIGEST) == _BODY
    assert world.copies() == 1
    world.plane.delete(_OTHER, principal=_HUMAN)
    _gone(world, _OTHER)
    assert world.copies() == 0


def test_a_holder_deleted_while_its_copy_is_made_gets_none_back(world: _World) -> None:
    _old_layout(world)
    content = world.backend.content
    original = content.put_if_absent
    raced: list[bool] = []

    def racing(key: str, body: bytes, **options: Any) -> bool:
        if _MARKER.encode() in body and not raced:
            raced.append(True)
            world.plane.delete(_OTHER, principal=_HUMAN)
        return original(key, body, **options)

    content.put_if_absent = racing  # type: ignore[method-assign]
    world.plane.delete(_REF, principal=_HUMAN)

    assert raced
    _gone(world, _REF)
    _gone(world, _OTHER)
    assert world.copies() == 0


def test_a_copy_that_cannot_be_made_stops_the_deletion_before_anything_is_erased(world: _World) -> None:
    _old_layout(world)
    content = world.backend.content
    original = content.put_if_absent
    content.put_if_absent = lambda key, body, **options: False  # type: ignore[method-assign]

    with pytest.raises(ArtifactContentPersistenceError):
        world.plane.delete(_REF, principal=_HUMAN)

    assert world.copies() == 1
    content.put_if_absent = original  # type: ignore[method-assign]
    world.plane.delete(_REF, principal=_HUMAN)
    assert world.plane.content(_OTHER, _DIGEST) == _BODY
