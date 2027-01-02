# © Artur Czarnecki. All rights reserved.

"""SFP-S13-08: a customer opened by the operation can work without any manual step."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.scenario_factory.customer import CustomerLimits, CustomerMember, CustomerRefused

from .support import ADMIN, APPROVER, HOME, TENANT, VIEWER, Crash, Customer, order, person

pytestmark = pytest.mark.unit


def _refused(code: str, call) -> None:
    with pytest.raises(CustomerRefused) as refused:
        call()
    assert refused.value.code == code


def test_an_opened_customer_works_without_a_manual_step(tmp_path: Path) -> None:
    customer = Customer(tmp_path)
    customer.open()

    members = customer.memberships_of((ADMIN, APPROVER, VIEWER))
    assert len(members) == 6 and {status for _, _, status in members} == {"active"}
    customer.work()
    request = customer.request()
    assert customer.approve(request).approved_artifact_digest == request.canonical_digest


def test_a_repeated_opening_changes_nothing(tmp_path: Path) -> None:
    customer = Customer(tmp_path)
    profile = customer.open()
    writes, state = customer.fuse.writes, customer.memberships_of((ADMIN, APPROVER, VIEWER))

    assert customer.open() == profile
    assert (customer.fuse.writes, customer.memberships_of((ADMIN, APPROVER, VIEWER))) == (writes, state)


def test_an_opening_that_crashes_between_any_two_writes_ends_in_the_same_state(tmp_path: Path) -> None:
    whole = Customer(tmp_path / "whole")
    profile = whole.open()
    writes = whole.fuse.writes
    assert writes > 5
    for step in range(writes):
        customer = Customer(tmp_path / str(step))
        customer.fuse.left = step
        with pytest.raises(Crash):
            customer.open()
        customer.fuse.left = None
        assert customer.open().order == profile.order
        assert customer.memberships_of((ADMIN, APPROVER, VIEWER)) == whole.memberships_of((ADMIN, APPROVER, VIEWER))
        assert customer.records.current_version_number(HOME, profile.artifact_id) == 1


def test_another_order_foreign_tenant_and_a_machine_are_refused(tmp_path: Path) -> None:
    customer = Customer(tmp_path)
    customer.open()
    writes = customer.fuse.writes

    _refused("sfx.customer.differs", lambda: customer.open(limits=CustomerLimits(retention_days=1, max_processings=1)))
    _refused(
        "sfx.customer.foreign_tenant",
        lambda: customer.opening.open("tenant-b", order(), opened_by=person(ADMIN)),
    )
    machine = person(ADMIN).model_copy(update={"actor_kind": "SYSTEM"})
    _refused("sfx.customer.not_a_person", lambda: customer.opening.open(TENANT, order(), opened_by=machine))
    assert customer.fuse.writes == writes


@pytest.mark.parametrize(
    "members",
    [
        (CustomerMember(principal_id=ADMIN, role="admin", approves=True),),
        (
            CustomerMember(principal_id=ADMIN, role="member", approves=True),
            CustomerMember(principal_id=APPROVER, role="member", approves=True),
        ),
    ],
)
def test_an_order_nobody_could_work_under_is_refused(members: tuple[CustomerMember, ...]) -> None:
    with pytest.raises(ValidationError):
        order(members=members)


def test_the_limits_of_the_opening_hold_at_intake(tmp_path: Path) -> None:
    customer = Customer(tmp_path)
    ref, record = customer.processing()
    _refused("sfx.customer.not_open", lambda: customer.opening.register_processing(HOME, ref, record))
    customer.open()

    long_ref, long_record = customer.processing("processing:long", days=91)
    _refused("sfx.customer.retention", lambda: customer.opening.register_processing(HOME, long_ref, long_record))
    customer.opening.register_processing(HOME, ref, record)
    second_ref, second = customer.processing("processing:2")
    _refused("sfx.customer.limit", lambda: customer.opening.register_processing(HOME, second_ref, second))


def test_only_register_processing_registers_a_processing_record() -> None:
    """The opening limits cannot be passed by calling the data plane directly."""
    root = Path(__file__).resolve().parents[4]
    trees = (root / "agents" / "scenario_factory", root / "applications" / "scenario_studio_application")
    callers = {
        (path.relative_to(root).as_posix(), ast.unparse(node.value))
        for tree in trees
        for path in tree.rglob("*.py")
        if "tests" not in path.relative_to(root).parts
        for node in ast.walk(ast.parse(path.read_text("utf-8")))
        if isinstance(node, ast.Attribute) and node.attr == "register"
    }
    # The data plane has one caller; the others are the suspension board and the task registry.
    assert callers == {
        ("agents/scenario_factory/customer/opening.py", "self._plane"),
        ("agents/scenario_factory/deployment/service.py", "self._board"),
        ("agents/scenario_factory/deployment/worker.py", "registry"),
    }
