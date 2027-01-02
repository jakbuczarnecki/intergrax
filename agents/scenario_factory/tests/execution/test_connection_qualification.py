# © Artur Czarnecki. All rights reserved.

"""SFP-S9-03 and SFP-S16-01: a passed qualification run is stored; register and reuse need nothing else."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from agents.scenario_factory.contracts.base import ArtifactVersionRef
from agents.scenario_factory.execution.connection_egress import ConnectionRefused
from agents.scenario_factory.execution.connection_qualification import (
    qualification_artifact_id,
    qualify_connection,
)
from agents.scenario_factory.execution.connection_records import ConnectionQualification
from agents.scenario_factory.execution.read_only_connection import ReadOnlyRequest, ReadOnlySession
from agents.scenario_factory.persistence import SfxScope, SfxScopeViolation
from agents.scenario_factory.register import RegisterRefused
from agents.scenario_factory.tests.execution.connection_support import (
    HOST,
    SECRET_REF,
    TOKEN,
    Bench,
    System,
    serving,
)
from agents.scenario_factory.tests.register.support import AT, CONNECTION, FOREIGN, SCOPE, World
from agents.scenario_factory.tests.resolution.support import AUTHOR

pytestmark = pytest.mark.unit


class _Qualified:
    def __init__(self, root: Path, system: System, port: int) -> None:
        self.world = World(root)
        self.system = system
        self.bench = Bench(system, port)
        self.world.connections.change(credential_ref=SECRET_REF, validated_secret_free_config=self.bench.config())
        self.world.scenario(SCOPE, "alpha")
        self.inventory = self.world.inventory(SCOPE, "alpha")

    def run(
        self,
        scope: SfxScope = SCOPE,
        scenario_id: str = "alpha",
        inventory_ref: ArtifactVersionRef | None = None,
        **changes: object,
    ) -> ReadOnlySession:
        request = {
            "system_id": "erp",
            "operation_ids": ("read_orders",),
            "connection_ref": CONNECTION,
            **changes,
        }
        return qualify_connection(
            self.world.records,
            scope,
            scenario_id=scenario_id,
            inventory_ref=inventory_ref or self.inventory.artifact_ref(),
            request=ReadOnlyRequest.model_validate(request),
            platform=self.bench.platform(connections=self.world.connections),
            actor=AUTHOR,
            at=AT,
        )

    def stored(self, scope: SfxScope = SCOPE) -> ConnectionQualification | None:
        artifact_id = qualification_artifact_id("alpha", "erp", CONNECTION)
        return self.world.records.current(scope, artifact_id, ConnectionQualification)


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[_Qualified]:
    system = System()
    with serving(system) as port:
        built = _Qualified(tmp_path, system, port)
        yield built
        built.world.close()


def test_a_passed_run_is_stored_with_its_evidence(bench: _Qualified) -> None:
    session = bench.run()

    record = bench.stored()
    assert record is not None and record == session.qualification
    assert record.inventory_ref == bench.inventory.artifact_ref()
    assert [item.path for item in record.refused_writes] == ["/customers", "/orders"]
    assert record.endpoint.startswith(f"http://{HOST}")
    assert TOKEN not in record.model_dump_json()


def test_a_repeated_run_keeps_the_record_and_a_changed_one_makes_a_new_version(bench: _Qualified) -> None:
    first = bench.run().qualification

    assert bench.run().qualification == first
    assert bench.run(operation_ids=("read_invoices", "read_orders")).qualification.version == 2


@pytest.mark.parametrize("failure", ["write_accepted", "unreadable", "incomplete_probe"])
def test_a_failed_or_unfinished_run_stores_nothing(bench: _Qualified, failure: str) -> None:
    original = bench.system.answer

    def answer(method: str, target: str, authorization: str) -> tuple[int, bytes]:
        if failure == "write_accepted" and method == "POST":
            return 201, b"{}"
        if failure == "unreadable" and method == "GET":
            return 500, b"{}"
        if failure == "incomplete_probe" and method == "POST" and target.endswith("/orders"):
            return 500, b"{}"
        return original(method, target, authorization)

    bench.system.answer = answer  # type: ignore[method-assign]

    with pytest.raises(ConnectionRefused):
        bench.run()

    assert bench.stored() is None
    assert bench.world.register().scenarios[0].integrations == ()


def test_a_foreign_run_stores_nothing(bench: _Qualified) -> None:
    other = bench.world.inventory(SCOPE, "beta")
    attempts = (
        lambda: bench.run(scope=FOREIGN),
        lambda: bench.run(inventory_ref=other.artifact_ref()),
        lambda: bench.run(connection_ref="connection-of-nobody"),
    )

    for attempt in attempts:
        with pytest.raises((ConnectionRefused, SfxScopeViolation)):
            attempt()

    assert bench.stored() is None and bench.stored(FOREIGN) is None


def test_no_generic_door_writes_a_qualification(bench: _Qualified) -> None:
    session = bench.run()
    forged = ConnectionQualification.sealed(
        **{**session.qualification.model_dump(exclude={"canonical_digest"}), "version": 2}
    )

    with pytest.raises(SfxScopeViolation):
        bench.world.records.append(SCOPE, forged)


def test_the_register_and_the_reuse_work_from_the_stored_record_alone(bench: _Qualified) -> None:
    bench.run()
    calls = len(bench.system.requests)
    record = bench.stored()
    assert record is not None
    bench.world.scenario(SCOPE, "beta")

    (alpha,) = [item for item in bench.world.register().scenarios if item.scenario_id == "alpha"]
    use = bench.world.reuse().declare(SCOPE, bench.world.order(record), actor=AUTHOR, at=AT)
    with pytest.raises(RegisterRefused):
        bench.world.reuse().require_use(SCOPE, "beta", "alpha", "erp", ("read_orders",))
    bench.world.approve(use)
    bench.world.reuse().require_use(SCOPE, "beta", "alpha", "erp", ("read_orders",))
    (beta,) = [item for item in bench.world.register().scenarios if item.scenario_id == "beta"]

    assert [(item.system_id, item.basis, item.approved) for item in alpha.integrations] == [
        ("erp", "QUALIFIED_HERE", True)
    ]
    assert [(item.basis, item.approved, item.connection_state) for item in beta.integrations] == [
        ("REUSED", True, "ACTIVE")
    ]
    assert len(bench.system.requests) == calls


def test_a_superseded_inventory_is_refused(bench: _Qualified) -> None:
    newer = type(bench.inventory).sealed(**{**bench.inventory.model_dump(exclude={"canonical_digest"}), "version": 2})
    bench.world.put(SCOPE, newer)

    with pytest.raises(ConnectionRefused) as refused:
        bench.run()

    assert refused.value.code == "sfx.connection.inventory_superseded"
    assert bench.stored() is None
