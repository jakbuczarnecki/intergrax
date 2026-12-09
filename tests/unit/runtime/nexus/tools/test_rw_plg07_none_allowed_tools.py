# © Artur Czarnecki. All rights reserved.

"""PLG-07: a missing allow-list on a fail-closed posture must not widen tool authority."""

from __future__ import annotations

import pytest
from intergrax.runtime.nexus.tools.tool_access_policy import ToolAccessPolicy
from intergrax.runtime.nexus.tools.tool_runtime import tool_invocation_plan_from_capability_payload

pytestmark = pytest.mark.unit

_DECLARED = "registry.contracted.tool"
_EXTRA = "runtime.self.granted.extra"


def _plan():
    return tool_invocation_plan_from_capability_payload({"tool_ids": [_DECLARED, _EXTRA], "use_tools": True})


def test_none_allowed_tools_fail_closed_refuses_undeclared_tools() -> None:
    bounded = ToolAccessPolicy.apply(_plan(), allowed_tools=None, fail_closed=True)

    assert bounded.tool_ids == ()
    assert bounded.use_tools is False


def test_none_allowed_tools_fail_closed_is_bounded_by_declared_contract() -> None:
    bounded = ToolAccessPolicy.apply(
        _plan(),
        allowed_tools=None,
        fail_closed=True,
        declared_tool_ids=(_DECLARED,),
    )

    assert bounded.tool_ids == (_DECLARED,)


def test_none_allowed_tools_non_fail_closed_keeps_lab_behavior() -> None:
    bounded = ToolAccessPolicy.apply(_plan(), allowed_tools=None)

    assert set(bounded.tool_ids) == {_DECLARED, _EXTRA}
    assert ToolAccessPolicy.is_tool_allowed(_EXTRA, None) is True


def test_is_tool_allowed_none_fail_closed() -> None:
    assert ToolAccessPolicy.is_tool_allowed(_EXTRA, None, fail_closed=True) is False
    assert ToolAccessPolicy.is_tool_allowed(_DECLARED, None, fail_closed=True, declared_tool_ids=(_DECLARED,)) is True
