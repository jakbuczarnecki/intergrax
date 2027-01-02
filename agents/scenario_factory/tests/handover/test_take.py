# © Artur Czarnecki. All rights reserved.

"""SFP-S16-04: what a step of the receiver gets, and why it stops."""

from __future__ import annotations

from datetime import timedelta

import pytest

from agents.scenario_factory.handover import HandoverRefused, ResultReceipt, ScenarioResult
from agents.scenario_factory.handover.store import read_receipt
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.tests.handover.support import KEY, SYSTEM, Handover, linked
from agents.scenario_factory.tests.links.support import confirm, offer, specify
from agents.scenario_factory.tests.register.support import FOREIGN, SCOPE, World

pytestmark = pytest.mark.unit


def _receipt(handover: Handover, receiver: str = "scn-b", source: str = "scn-a") -> ResultReceipt:
    found = read_receipt(handover.world.records, SCOPE, receiver, source, "invoice", KEY)
    assert found is not None
    return found


def _stops(handover: Handover, code: str, **changes: object) -> str:
    with pytest.raises(HandoverRefused) as refused:
        handover.take(**changes)  # type: ignore[arg-type]
    assert refused.value.code == code
    return refused.value.message


def test_the_result_arrives_with_its_origin_tenant_version_digest_and_level(world: World) -> None:
    handover = linked(world)
    published = handover.publish()

    result, body = handover.take()

    assert body == b"synthetic invoice"
    assert (result.scenario_id, result.tenant_id, result.version) == ("scn-a", SCOPE.tenant_id, 1)
    assert result.content_digest == published.content_digest
    assert (result.simulated, result.proof_level) == (True, None)
    assert _receipt(handover).outcome == "ACCEPTED"


def test_the_same_step_again_adds_nothing_and_keeps_its_version(world: World) -> None:
    handover = linked(world)
    handover.publish()
    handover.take()
    handover.publish(body=b"corrected invoice", replaces_version=1)
    before = _receipt(handover).version

    result, body = handover.take()

    assert (result.version, body) == (1, b"synthetic invoice")
    assert _receipt(handover).version == before


def test_a_missing_result_stops_the_step_and_says_why(world: World) -> None:
    handover = linked(world)

    assert "is missing" in _stops(handover, "sfx.handover.missing")

    assert _receipt(handover).outcome == "MISSING"


def test_a_result_that_is_not_due_yet_waits_and_a_late_one_is_not_used(world: World) -> None:
    handover = linked(world)
    due = handover.now + timedelta(minutes=10)

    _stops(handover, "sfx.handover.not_yet", needed_by=due)
    assert _receipt(handover).outcome == "WAITING"

    handover.later(20)
    _stops(handover, "sfx.handover.missing")
    handover.publish()
    _stops(handover, "sfx.handover.late")
    _stops(handover, "sfx.handover.late")
    assert _receipt(handover).outcome == "LATE"


def test_a_withdrawn_result_stops_the_dependent_step_and_says_why(world: World) -> None:
    handover = linked(world)
    handover.publish()
    handover.withdraw()

    assert "wrong amount" in _stops(handover, "sfx.handover.withdrawn")
    assert _receipt(handover).outcome == "WITHDRAWN"


def test_a_withdrawal_names_every_dependent_and_stops_it_before_its_next_step(world: World) -> None:
    handover = linked(world, "scn-a", "scn-b", "scn-c")
    handover.publish()
    handover.take()
    handover.receiver.record_effect(
        SCOPE, "scn-b", run_id="run-1", step_id="post", effect_ref="ledger-7", description="booked", by=SYSTEM
    )
    handover.publish("scn-b", run_id="run-1")
    handover.take("scn-c", "scn-b")
    handover.receiver.require_step(SCOPE, "scn-b", run_id="run-1")

    reached = handover.withdraw()

    assert [item.scenario_id for item in reached] == ["scn-b", "scn-c"]
    assert reached[0].steps == (("run-1", "post"),)
    assert reached[0].recorded_effects == ("ledger-7: booked",)
    assert reached[1].recorded_effects == ()
    for receiver in ("scn-b", "scn-c"):
        with pytest.raises(HandoverRefused) as refused:
            handover.receiver.require_step(SCOPE, receiver, run_id="run-1")
        assert refused.value.code == "sfx.handover.withdrawn"
    handover.receiver.require_step(SCOPE, "scn-b", run_id="run-2")
    # The finished effect stays on record; nothing undid it.
    assert _receipt(handover).effects[0].effect_ref == "ledger-7"
    assert handover.withdraw() == reached


def test_only_a_person_withdraws(world: World) -> None:
    handover = linked(world)
    handover.publish()

    with pytest.raises(HandoverRefused) as refused:
        handover.publisher.withdraw(SCOPE, "scn-a", "invoice", KEY, reason="x", withdrawn_by=SYSTEM)
    assert refused.value.code == "sfx.handover.not_a_person"


def test_without_a_confirmed_link_nothing_is_handed_over(world: World) -> None:
    handover = linked(world)
    specify(world, "scn-c", outputs=("invoice",))
    confirm(world, "scn-c", offers=(offer("invoice"),))
    handover.publish()

    _stops(handover, "sfx.handover.no_link", receiver="scn-c")
    specify(world, "scn-b", outputs=("invoice",), version=2)
    _stops(handover, "sfx.handover.no_link")
    assert read_receipt(world.records, SCOPE, "scn-c", "scn-a", "invoice", KEY) is None


def test_a_result_of_another_tenant_is_refused(world: World) -> None:
    handover = linked(world)
    published = handover.publish()

    for scope in (FOREIGN, SfxScope(SCOPE.tenant_id, "another-workspace")):
        with pytest.raises(HandoverRefused) as refused:
            handover.receiver.deliver(scope, published, "scn-b", by=SYSTEM)
        assert refused.value.code == "sfx.handover.other_tenant"


def test_a_result_that_is_not_stored_is_refused(world: World) -> None:
    handover = linked(world)
    forged = dict(handover.publish())
    forged.update(version=7)
    forged.pop("canonical_digest")

    with pytest.raises(HandoverRefused) as refused:
        handover.receiver.deliver(SCOPE, ScenarioResult.sealed(**forged), "scn-b", by=SYSTEM)
    assert refused.value.code == "sfx.handover.unknown_result"
