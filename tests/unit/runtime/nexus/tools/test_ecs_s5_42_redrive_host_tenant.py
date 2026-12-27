# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42 F4: a sanctioned physical redrive of a run of another tenant meets both host tenant checks."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.runtime.external_operations.sqlite_tool_life_durable_stores import (
    SqliteToolLifeDurableStoresBundle,
)
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolHostTenantViolationError
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.providers.http.bundle import register_http_tools
from intergrax.tools.providers.http.qualification_composition import (
    register_tool_life_http_class_b_qualification_tools,
)
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from tests.unit.runtime.nexus.tools.test_ecs_s5_42_d6_real_redrive_admission import (
    _composition,
    _Rig,
)
from tests.unit.runtime.nexus.tools.test_ecs_s5_42_p38_tool_outlives_invoker import _BlockingTool, _rows

pytestmark = [pytest.mark.unit, pytest.mark.gate]

__all__ = ["_composition"]

_REASON = "tool_host_tenant_mismatch"


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[_Rig]:
    value = _Rig(InMemoryIdempotencyStore(), SqliteToolLifeDurableStoresBundle(db_path=tmp_path / "f4.db"))
    # The same registry, wired for a host of another tenant than the redriven run.
    wiring = ToolWiringContext(tenant_id="another-host-tenant")
    value.registry = ToolRegistry()
    register_http_tools(value.registry, wiring)
    register_tool_life_http_class_b_qualification_tools(value.registry, wiring)
    try:
        yield value
    finally:
        value.teardown()


def _assert_refused_without_effect(rig: _Rig, *, ledger_untouched: bool) -> None:
    tool = _BlockingTool(rig.release, ("raise",))
    rows, record = _rows(rig.ledger), rig.record()

    with pytest.raises(ToolHostTenantViolationError) as refused:
        rig.redrive(rig.invoker(tool))

    assert refused.value.reason == _REASON
    assert tool.calls == 0
    assert rig.record() == record
    if ledger_untouched:
        assert _rows(rig.ledger) == rows


def test_redrive_of_another_tenants_run_is_refused_before_any_claim_or_record(rig: _Rig) -> None:
    _assert_refused_without_effect(rig, ledger_untouched=True)


def test_the_check_before_submit_refuses_the_redrive_on_its_own(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first check (attempt authorization) is neutralised; the check in ``_execute_once`` must still refuse."""
    monkeypatch.setattr(RuntimeToolInvoker, "_require_current_attempt_authorization", lambda self, **kwargs: None)
    _assert_refused_without_effect(rig, ledger_untouched=False)
