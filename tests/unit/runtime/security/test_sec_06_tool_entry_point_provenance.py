# © Artur Czarnecki. All rights reserved.

"""SEC-06 (OD-PDC-SCOPE-07): tool selection and invocation pattern entry points require provenance.

The distributions are real and published on ``sys.path``; no refusal node stubs the import path.
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.core.plugins.discovery import (
    EP_TOOL_INVOCATION_PATTERNS,
    EP_TOOL_SELECTION_STRATEGIES,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.runtime.nexus.config_types import ToolInvocationMode, ToolSelectionMode
from intergrax.runtime.nexus.tools.plan_context_invocation import run_tools_context
from intergrax.runtime.nexus.tools.tool_invocation_pattern import resolve_invocation_pattern
from intergrax.runtime.nexus.tools.tool_loop import run_bounded_tool_loop
from intergrax.runtime.nexus.tools.tool_selection import ToolSelectionContext, resolve_selection_strategy
from intergrax.tools.registry import ToolRegistry
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope
from tests.support.entry_point_distribution import publish_entry_point_distribution

pytestmark = [pytest.mark.unit]

_PLUGIN_ID = "sec06"

_STRATEGY_SOURCE = """class Plugin:
    strategy_id = "sec06"

    def select_tool_ids(self, ctx):
        return ()
"""

_PATTERN_SOURCE = """class Plugin:
    pattern_id = "sec06"

    def execute(self, **kwargs):
        return None
"""


def _publish(site: Path, monkeypatch: pytest.MonkeyPatch, *, group: str, source: str) -> str:
    module = f"sec06_tool_{uuid.uuid4().hex}"
    publish_entry_point_distribution(site, group=group, name=_PLUGIN_ID, module=module, source=source)
    monkeypatch.syspath_prepend(str(site))
    reset_entry_point_spec_cache_for_tests()
    return module


@pytest.fixture
def strategy_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    module = _publish(tmp_path, monkeypatch, group=EP_TOOL_SELECTION_STRATEGIES, source=_STRATEGY_SOURCE)
    yield module
    reset_entry_point_spec_cache_for_tests()
    sys.modules.pop(module, None)


@pytest.fixture
def pattern_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    module = _publish(tmp_path, monkeypatch, group=EP_TOOL_INVOCATION_PATTERNS, source=_PATTERN_SOURCE)
    yield module
    reset_entry_point_spec_cache_for_tests()
    sys.modules.pop(module, None)


def _posture_keywords(posture: str) -> dict[str, bool]:
    """Keywords a caller on ``posture`` passes; ``default`` passes none."""
    if posture == "default":
        return {}
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06.tool")
    update = (
        {"execution_mode": ExecutionMode.STRICT}
        if posture == "strict"
        else {"application_profile": ApplicationProfile.PRODUCT}
    )
    return {"require_plugin_provenance": wiring_fails_closed(env.model_copy(update=update))}


def _selection_context() -> ToolSelectionContext:
    return ToolSelectionContext(registry=ToolRegistry(), query="sec06")


@pytest.mark.parametrize("posture", ["strict", "product", "default"])
def test_unattested_selection_strategy_is_refused_before_import(strategy_module: str, posture: str) -> None:
    with pytest.raises(SecurityConfigurationError) as refused:
        resolve_selection_strategy(
            ToolSelectionMode.STATIC,
            _selection_context(),
            entry_point_strategy_id=_PLUGIN_ID,
            **_posture_keywords(posture),
        )

    assert refused.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert strategy_module not in sys.modules


def test_lab_control_loads_the_selection_strategy(strategy_module: str) -> None:
    strategy = resolve_selection_strategy(
        ToolSelectionMode.STATIC,
        _selection_context(),
        entry_point_strategy_id=_PLUGIN_ID,
        require_plugin_provenance=False,
    )

    assert strategy_module in sys.modules
    assert type(strategy).__module__ == strategy_module


@pytest.mark.parametrize("posture", ["strict", "product", "default"])
def test_unattested_invocation_pattern_is_refused_before_import(pattern_module: str, posture: str) -> None:
    with pytest.raises(SecurityConfigurationError) as refused:
        resolve_invocation_pattern(
            mode=None,
            max_iterations=1,
            entry_point_pattern_id=_PLUGIN_ID,
            **_posture_keywords(posture),
        )

    assert refused.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert pattern_module not in sys.modules


def test_lab_control_loads_the_invocation_pattern(pattern_module: str) -> None:
    pattern = resolve_invocation_pattern(
        mode=None,
        max_iterations=1,
        entry_point_pattern_id=_PLUGIN_ID,
        require_plugin_provenance=False,
    )

    assert pattern_module in sys.modules
    assert pattern.pattern_id == _PLUGIN_ID


class _Forwarded(Exception):
    pass


@pytest.mark.asyncio
async def test_planner_context_passes_both_config_fields_to_selection() -> None:
    admission = object.__new__(PluginProvenanceAdmission)
    state = build_runtime_state_for_tests(run_id="sec06_selection")
    state.context.config.tools_mode = "auto"
    state.context.config.tool_invoker = object()
    state.context.config.tool_planner = object()
    state.context.config.plugin_provenance = admission
    state.context.config.require_plugin_provenance = False
    base = "intergrax.runtime.nexus.tools.plan_context_invocation"

    with (
        patch(f"{base}.resolve_tool_planner_input", return_value=[]),
        patch(f"{base}.resolve_tool_registry", return_value=ToolRegistry()),
        patch(f"{base}.resolve_selection_strategy", side_effect=_Forwarded) as resolve,
        pytest.raises(_Forwarded),
        canonical_governed_execution_scope("sec06_selection"),
    ):
        await run_tools_context(state)

    assert resolve.call_args.kwargs["plugin_provenance"] is admission
    assert resolve.call_args.kwargs["require_plugin_provenance"] is False


def test_tool_loop_passes_both_config_fields_to_pattern_resolution() -> None:
    admission = object.__new__(PluginProvenanceAdmission)
    state = build_runtime_state_for_tests(run_id="sec06_pattern")
    state.context.config.plugin_provenance = admission
    state.context.config.require_plugin_provenance = False

    with (
        patch("intergrax.runtime.nexus.tools.tool_loop.resolve_invocation_pattern", side_effect=_Forwarded) as resolve,
        pytest.raises(_Forwarded),
    ):
        run_bounded_tool_loop(
            state=state,
            invoker=object(),  # type: ignore[arg-type]
            tool_planner=object(),  # type: ignore[arg-type]
            planner_input="sec06",
            allowed_tool_ids=None,
            max_iterations=1,
            invocation_mode=ToolInvocationMode.SINGLE_PASS,
        )

    assert resolve.call_args.kwargs["plugin_provenance"] is admission
    assert resolve.call_args.kwargs["require_plugin_provenance"] is False
