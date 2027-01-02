# © Artur Czarnecki. All rights reserved.

"""Two linked synthetic scenarios: ``scn-a`` offers an invoice, ``scn-b`` uses it (tests only)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.handover import ResultPublisher, ResultReceiver, ScenarioResult
from agents.scenario_factory.tests.links.support import confirm, offer, specify, use
from agents.scenario_factory.tests.register.support import AT, AUTHOR, SCOPE, World

SYSTEM = PrincipalRef(principal_id="runner-1", actor_kind="SYSTEM")
KEY = "order-1"


@dataclass
class Handover:
    world: World
    now: datetime = AT

    def __post_init__(self) -> None:
        self.content = ObjectStorageArtifactContentStore(self.world.content)
        self.publisher = ResultPublisher(records=self.world.records, content=self.content, clock=self.clock)
        self.receiver = ResultReceiver(records=self.world.records, content=self.content, clock=self.clock)

    def clock(self) -> datetime:
        return self.now

    def later(self, minutes: int) -> datetime:
        self.now = self.now + timedelta(minutes=minutes)
        return self.now

    def publish(
        self, source: str = "scn-a", key: str = KEY, body: bytes = b"synthetic invoice", **changes: Any
    ) -> ScenarioResult:
        arguments: dict[str, Any] = {
            "body": body,
            "media_type": "text/plain",
            "data_origin": "SYNTHETIC",
            "simulated": True,
            "published_by": SYSTEM,
            **changes,
        }
        return self.publisher.publish(SCOPE, source, "invoice", key, **arguments)

    def take(
        self, receiver: str = "scn-b", source: str = "scn-a", step: str = "post", run: str = "run-1", **changes: Any
    ) -> tuple[ScenarioResult, bytes]:
        return self.receiver.take(
            SCOPE, receiver, source, "invoice", KEY, run_id=run, step_id=step, by=SYSTEM, **changes
        )

    def withdraw(self, source: str = "scn-a", reason: str = "wrong amount") -> Any:
        return self.publisher.withdraw(SCOPE, source, "invoice", KEY, reason=reason, withdrawn_by=AUTHOR)


def linked(world: World, *scenarios: str) -> Handover:
    """A chain: each scenario offers ``invoice`` and uses the one of the scenario before it."""
    chain = scenarios or ("scn-a", "scn-b")
    for number, scenario_id in enumerate(chain):
        specify(world, scenario_id, outputs=("invoice",))
        uses = (use(chain[number - 1], "invoice"),) if number else ()
        confirm(world, scenario_id, offers=(offer("invoice"),), uses=uses)
    return Handover(world)


Factory = Callable[..., Handover]
