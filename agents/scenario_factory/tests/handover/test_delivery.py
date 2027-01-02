# © Artur Czarnecki. All rights reserved.

"""SFP-S16-04: a result that arrives starts the receiver once, through the real starter and platform queue."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from agents.scenario_factory.handover import HandoverRefused, ResultReceiver
from agents.scenario_factory.tests.blueprint.support import evidence, principal
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, T0, plan
from agents.scenario_factory.tests.deployment.support import World as Deployed
from agents.scenario_factory.tests.handover.support import SYSTEM, Handover
from agents.scenario_factory.tests.links.support import confirm, offer, specify, use
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, open_scenario
from agents.scenario_factory.tests.register.support import World as Register

pytestmark = pytest.mark.unit

EVENT = "sfx.result.scn-a.invoice"


class _Register(Register):
    """The register helpers over the records of the deployment world."""

    def __init__(self, deployed: Deployed) -> None:
        self.records = deployed.backend.records
        self.content = deployed.backend.content


@pytest.fixture
def setup(tmp_path: Path) -> Iterator[tuple[Handover, Deployed, ResultReceiver]]:
    platform = Platform("memory", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    deployed = Deployed(tmp_path, backend)
    deployed.service.deploy(SCOPE, deployed.order(start=plan(event_types=(EVENT,))), deployed_by=PERSON)
    register = _Register(deployed)
    register.records.open_scenario(SCOPE, work_item_id="wi-1", principal_id="user-1", at=T0)
    specify(register, "scn-a", outputs=("invoice",), scope=SCOPE)
    specify(register, SCENARIO, outputs=("invoice",), scope=SCOPE)
    person = {"approver": evidence(tenant_id=SCOPE.tenant_id), "principal": principal(tenant_id=SCOPE.tenant_id)}
    confirm(register, "scn-a", offers=(offer("invoice"),), scope=SCOPE, **person)
    confirm(register, SCENARIO, uses=(use("scn-a", "invoice"),), scope=SCOPE, **person)
    handover = Handover(register, now=T0)
    receiver = ResultReceiver(
        records=register.records, content=handover.content, clock=handover.clock, starter=deployed.starter
    )
    yield handover, deployed, receiver
    platform.close()


def test_a_repeated_result_has_no_second_effect(setup: tuple[Handover, Deployed, ResultReceiver]) -> None:
    handover, deployed, receiver = setup
    result = handover.publisher.publish(
        SCOPE,
        "scn-a",
        "invoice",
        "order-1",
        body=b"synthetic",
        media_type="text/plain",
        data_origin="SYNTHETIC",
        simulated=True,
        published_by=SYSTEM,
    )

    first = receiver.deliver(SCOPE, result, SCENARIO, by=SYSTEM, deployment_id=DEPLOYMENT)
    second = receiver.deliver(SCOPE, result, SCENARIO, by=SYSTEM, deployment_id=DEPLOYMENT)

    assert first.start is not None and first.start.status == "STARTED"
    assert second.start is not None and second.start.status == "DUPLICATE"
    assert len(deployed.queue.job_ids) == 1
    assert (first.receipt.repeated, second.receipt.repeated) == (0, 1)


def test_a_withdrawn_or_late_result_starts_nothing(setup: tuple[Handover, Deployed, ResultReceiver]) -> None:
    handover, deployed, receiver = setup
    with pytest.raises(HandoverRefused):
        receiver.take(SCOPE, SCENARIO, "scn-a", "invoice", "order-1", run_id="r", step_id="s", by=SYSTEM, needed_by=T0)
    handover.later(5)
    result = handover.publisher.publish(
        SCOPE,
        "scn-a",
        "invoice",
        "order-1",
        body=b"synthetic",
        media_type="text/plain",
        data_origin="SYNTHETIC",
        simulated=True,
        published_by=SYSTEM,
    )

    late = receiver.deliver(SCOPE, result, SCENARIO, by=SYSTEM, deployment_id=DEPLOYMENT)
    handover.publisher.withdraw(SCOPE, "scn-a", "invoice", "order-1", reason="wrong", withdrawn_by=PERSON)
    withdrawn = receiver.deliver(SCOPE, result, SCENARIO, by=SYSTEM, deployment_id=DEPLOYMENT)

    assert (late.receipt.outcome, late.start) == ("LATE", None)
    assert (withdrawn.receipt.outcome, withdrawn.start) == ("WITHDRAWN", None)
    assert deployed.queue.job_ids == set()


def test_a_result_asked_for_without_a_deadline_is_not_late(
    setup: tuple[Handover, Deployed, ResultReceiver],
) -> None:
    handover, deployed, receiver = setup
    with pytest.raises(HandoverRefused):
        receiver.take(SCOPE, SCENARIO, "scn-a", "invoice", "order-1", run_id="r", step_id="s", by=SYSTEM)
    result = handover.publisher.publish(
        SCOPE,
        "scn-a",
        "invoice",
        "order-1",
        body=b"synthetic",
        media_type="text/plain",
        data_origin="SYNTHETIC",
        simulated=True,
        published_by=SYSTEM,
    )

    delivery = receiver.deliver(SCOPE, result, SCENARIO, by=SYSTEM, deployment_id=DEPLOYMENT)

    assert delivery.receipt.outcome == "ACCEPTED"
    assert len(deployed.queue.job_ids) == 1
