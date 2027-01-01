# © Artur Czarnecki. All rights reserved.

"""IIS-W7-01: feeding a verified outcome changes no profile and grants no promotion."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from intergrax.applications._shared.controlled_promotion_wiring import (
    ControlledPromotionRefusedError,
    PromotionRefusal,
)
from tests.unit.applications.test_iis_w7_01_verified_outcome_feed import _feed, _run
from tests.unit.applications.test_iis_w7_06_promotion_rollback import (
    _ARTIFACT,
    _GOOD,
    _Host,
    _measure,
    _package,
    _start,
    _through_canary,
)

pytestmark = [pytest.mark.unit]


def _dump(root: Path) -> dict[str, tuple[str, ...]]:
    """Every row of every owner database: proposals, versions, pointers, mutations, approvals."""
    dumps: dict[str, tuple[str, ...]] = {}
    for path in sorted(root.rglob("*.db")):
        connection = sqlite3.connect(path)
        try:
            dumps[path.name] = tuple(connection.iterdump())
        finally:
            connection.close()
    return dumps


@pytest.mark.asyncio
async def test_feeding_changes_no_pointer_version_or_proposal(tmp_path: Path) -> None:
    owners = tmp_path / "owners"
    intake = tmp_path / "intake"
    owners.mkdir()
    intake.mkdir()
    host = _Host(owners)
    host.seed_baseline()
    promotion = host.wire()
    _start(promotion, host.issue(_package("p1", "v1")))
    run = await _run()
    feed, store = _feed(intake)
    before = _dump(owners)

    outcome = run.feed(feed)

    assert outcome.signal_id is not None
    assert len(store.list_signals()) == 1
    assert _dump(owners) == before
    assert promotion.active_version_id(_ARTIFACT) == "v0"


@pytest.mark.asyncio
async def test_a_signal_id_is_no_promotion_approval(tmp_path: Path) -> None:
    owners = tmp_path / "owners"
    intake = tmp_path / "intake"
    owners.mkdir()
    intake.mkdir()
    host = _Host(owners)
    promotion, trial = _through_canary(host)
    run = await _run()
    feed, _ = _feed(intake)
    signal_id = run.feed(feed).signal_id
    assert signal_id is not None

    with pytest.raises(ControlledPromotionRefusedError) as refused:
        trial.promote(signal_id)

    assert refused.value.reason is PromotionRefusal.APPROVAL_REFUSED
    assert promotion.active_version_id(_ARTIFACT) == "v0"
    # The trial itself is still open: only the reference was refused.
    trial.record_canary(_measure(_GOOD, "canary-2"))
