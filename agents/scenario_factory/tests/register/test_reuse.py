# © Artur Czarnecki. All rights reserved.

"""SFP-S16-01: reuse of an approved integration is for the same use only, with own scope and approval."""

from __future__ import annotations

from typing import Any

import pytest

from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.register import RegisterRefused
from agents.scenario_factory.tests.register.support import AT, AUTHOR, FOREIGN, SCOPE, World

pytestmark = pytest.mark.unit


def _sources(world: World) -> None:
    world.scenario(SCOPE, "alpha")
    world.state(SCOPE, "beta")


def _code(world: World, order: object) -> str:
    with pytest.raises(RegisterRefused) as refused:
        world.reuse().declare(SCOPE, order, actor=AUTHOR, at=AT)  # type: ignore[arg-type]
    return refused.value.code


def test_a_second_scenario_reuses_without_a_new_qualification_after_its_own_approval(world: World) -> None:
    _sources(world)
    qualification = world.qualified(SCOPE, "alpha", ("read_invoices", "read_orders"))
    reuse = world.reuse()
    use = reuse.declare(SCOPE, world.order(qualification), actor=AUTHOR, at=AT)

    with pytest.raises(RegisterRefused) as refused:
        reuse.require_use(SCOPE, "beta", "alpha", "erp", ("read_orders",))
    assert refused.value.code == "sfx.register.use_not_approved"
    beta = next(item for item in world.register().scenarios if item.scenario_id == "beta")
    assert beta.integrations[0].approved is False

    world.approve(use)

    assert reuse.require_use(SCOPE, "beta", "alpha", "erp", ("read_orders",)) == use
    register = world.register()
    beta = next(item for item in register.scenarios if item.scenario_id == "beta")
    (used,) = beta.integrations
    assert (used.basis, used.reused_from_scenario_id, used.approved) == ("REUSED", "alpha", True)
    assert used.operation_ids == ("read_orders",) and register.complete
    assert world.records.current_version_number(SCOPE, qualification.artifact_id) == 1


def test_the_declared_scope_is_a_wall_against_wider_use(world: World) -> None:
    _sources(world)
    qualification = world.qualified(SCOPE, "alpha", ("read_invoices", "read_orders"))
    reuse = world.reuse()
    world.approve(reuse.declare(SCOPE, world.order(qualification), actor=AUTHOR, at=AT))

    for operations in (("read_invoices",), ("read_orders", "update_order"), ()):
        with pytest.raises(RegisterRefused) as refused:
            reuse.require_use(SCOPE, "beta", "alpha", "erp", operations)
        assert refused.value.code == "sfx.register.qualification_required"


@pytest.mark.parametrize(
    "changes",
    [
        {"operation_ids": ("read_invoices",)},
        {"operation_ids": ("update_order",)},
        {"operation_ids": ()},
        {"system_id": "crm"},
        {"data_origin": "CUSTOMER"},
    ],
)
def test_a_wider_or_other_use_needs_qualification_again(world: World, changes: dict[str, Any]) -> None:
    _sources(world)
    qualification = world.qualified(SCOPE, "alpha")

    assert _code(world, world.order(qualification, **changes)) == "sfx.register.qualification_required"


@pytest.mark.parametrize("kind", [{"product": "Other ERP"}, {"classification": "RESTRICTED"}])
def test_another_system_or_data_class_is_another_use(world: World, kind: dict[str, Any]) -> None:
    _sources(world)
    qualification = world.qualified(SCOPE, "alpha")
    own = world.inventory(SCOPE, "beta", **kind)

    assert _code(world, world.order(qualification, inventory=own)) == "sfx.register.qualification_required"


def test_a_changed_or_inactive_connection_is_not_reused(world: World) -> None:
    _sources(world)
    qualification = world.qualified(SCOPE, "alpha")
    order = world.order(qualification)
    world.connections.change(configuration_version=2)
    assert _code(world, order) == "sfx.register.qualification_required"
    world.connections.change(configuration_version=1, administrative_status="revoked")
    assert _code(world, order) == "sfx.register.connection_inactive"
    world.connections.items.clear()
    assert _code(world, order) == "sfx.register.connection_unknown"


def test_an_unapproved_source_scenario_is_not_reused(world: World) -> None:
    world.state(SCOPE, "alpha", "BLUEPRINTED")
    qualification = world.qualified(SCOPE, "alpha")

    assert _code(world, world.order(qualification)) == "sfx.register.source_not_approved"


def test_a_scenario_does_not_reuse_itself(world: World) -> None:
    _sources(world)
    qualification = world.qualified(SCOPE, "alpha")

    assert _code(world, world.order(qualification, source_scenario_id="beta")) == "sfx.register.same_scenario"


def test_the_qualification_of_another_customer_reads_like_none(world: World) -> None:
    _sources(world)
    world.scenario(FOREIGN, "hidden")
    foreign = world.qualified(FOREIGN, "hidden")

    with pytest.raises(RegisterRefused) as refused:
        world.reuse().declare(SCOPE, world.order(foreign), actor=AUTHOR, at=AT)

    assert refused.value.code == "sfx.register.integration_unknown"
    assert "hidden" not in str(refused.value) and "tenant-other" not in str(refused.value)


def test_whoever_declared_the_use_does_not_approve_it(world: World) -> None:
    _sources(world)
    qualification = world.qualified(SCOPE, "alpha")
    use = world.reuse().declare(SCOPE, world.order(qualification), actor=AUTHOR, at=AT)

    with pytest.raises(ApprovalError) as refused:
        world.approve(use, AUTHOR.principal_id)

    assert refused.value.code == "sfx.approval.self_approval"


def test_an_approval_without_a_decision_is_not_counted(world: World) -> None:
    _sources(world)
    qualification = world.qualified(SCOPE, "alpha")
    use = world.reuse().declare(SCOPE, world.order(qualification), actor=AUTHOR, at=AT)
    approval = world.approve(use)
    forged = type(approval).sealed(
        **{**approval.model_dump(exclude={"canonical_digest"}), "version": 2, "binding_id": "binding-forged"}
    )
    world.records.append_envelope(SCOPE, forged)

    register = world.register()

    beta = next(item for item in register.scenarios if item.scenario_id == "beta")
    assert beta.integrations[0].approved is False
    assert "sfx.register.approval_not_backed" in {gap.code for gap in register.gaps}
