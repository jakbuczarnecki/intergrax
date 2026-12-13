# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP4: the GraphExecutor router site is pinned on its symbol and call, not on a bare line number.

The registry row for ``GraphExecutor.__init__`` / ``StrategyExecutionRouter`` takes its line from the source
(``anchored_call_line``). These tests show what that keeps and what it still refuses.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tests.qualification.trace_x import _trace_x_p4_production_composition_registry as registry
from tests.qualification.trace_x._trace_x_p4_production_composition_types import ProductionCompositionSiteKind
from tests.qualification.trace_x._trace_x_p4_support import (
    compare_production_composition_sites_to_registry,
    discovered_production_composition_site_keys,
)

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_PATH = "intergrax/runtime/nexus/execution/graph_executor.py"
_SCOPE = "GraphExecutor.__init__"
_CALLEE = "StrategyExecutionRouter"
_SOURCE = (
    "class GraphExecutor:\n"
    "    def __init__(self):\n"
    "        self._x = 1\n"
    "        self._strategy_router = StrategyExecutionRouter(agent_executor=None)\n"
    "\n"
    "    def other(self):\n"
    "        return 1\n"
)


def _write(root: Path, text: str) -> None:
    target = root / _PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
def fake_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(registry, "_REPO_ROOT", tmp_path)
    return tmp_path


def test_registered_line_is_the_discovered_line_of_the_router_site() -> None:
    row = next(
        r
        for r in registry.PRODUCTION_COMPOSITION_SITE_REGISTRY
        if r.path == _PATH and r.site_kind == ProductionCompositionSiteKind.STRATEGY_EXECUTION_ROUTER_INSTANTIATION
    )
    assert row.line_number != registry.UNRESOLVED_ANCHOR_LINE
    assert row.key in discovered_production_composition_site_keys()


def test_unrelated_edits_above_the_call_move_the_resolved_line_with_it(fake_root: Path) -> None:
    _write(fake_root, _SOURCE)
    assert registry.anchored_call_line(_PATH, _SCOPE, _CALLEE) == 4
    _write(fake_root, "# a\n# b\n# c\n" + _SOURCE)
    assert registry.anchored_call_line(_PATH, _SCOPE, _CALLEE) == 7


@pytest.mark.parametrize(
    "mutated",
    [
        # the call moved to another method
        _SOURCE.replace("self._strategy_router = StrategyExecutionRouter(agent_executor=None)", "pass").replace(
            "        return 1\n", "        return StrategyExecutionRouter(agent_executor=None)\n"
        ),
        # a second call of the same callee appeared in the method
        _SOURCE.replace("        self._x = 1\n", "        self._x = StrategyExecutionRouter(agent_executor=None)\n"),
        # the call is gone
        _SOURCE.replace("StrategyExecutionRouter(agent_executor=None)", "object()"),
        # the symbol is gone
        _SOURCE.replace("class GraphExecutor", "class Renamed"),
    ],
    ids=["moved-to-other-method", "second-call", "call-removed", "class-renamed"],
)
def test_a_changed_site_does_not_resolve(fake_root: Path, mutated: str) -> None:
    _write(fake_root, mutated)
    assert registry.anchored_call_line(_PATH, _SCOPE, _CALLEE) == registry.UNRESOLVED_ANCHOR_LINE


def test_missing_file_does_not_resolve(fake_root: Path) -> None:
    assert registry.anchored_call_line(_PATH, _SCOPE, _CALLEE) == registry.UNRESOLVED_ANCHOR_LINE


def test_an_unresolved_anchor_turns_the_registry_parity_red() -> None:
    rows = tuple(
        replace(r, line_number=registry.UNRESOLVED_ANCHOR_LINE)
        if r.path == _PATH and r.site_kind == ProductionCompositionSiteKind.STRATEGY_EXECUTION_ROUTER_INSTANTIATION
        else r
        for r in registry.PRODUCTION_COMPOSITION_SITE_REGISTRY
    )
    result = compare_production_composition_sites_to_registry(discovered_production_composition_site_keys(), rows)
    assert not result.ok
    assert result.unknown
    assert result.orphan


_ORCH_PATH = "intergrax/runtime/execution/orchestration.py"
_ORCH_SOURCE = (
    "async def execute_root_task(task):\n"
    "    router = StrategyExecutionRouter[\n"
    "        A,\n"
    "        B,\n"
    "    ](\n"
    "        orchestration_executor=None,\n"
    "    )\n"
    "    return router\n"
)


def test_registered_orchestration_site_is_the_discovered_line() -> None:
    row = next(
        r
        for r in registry.PRODUCTION_COMPOSITION_SITE_REGISTRY
        if r.path == _ORCH_PATH and r.site_kind == ProductionCompositionSiteKind.STRATEGY_EXECUTION_ROUTER_INSTANTIATION
    )
    assert row.line_number != registry.UNRESOLVED_ANCHOR_LINE
    assert row.key in discovered_production_composition_site_keys()


def test_module_level_function_and_subscripted_callee_resolve_and_follow_edits(fake_root: Path) -> None:
    target = fake_root / _ORCH_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_ORCH_SOURCE, encoding="utf-8", newline="\n")
    assert registry.anchored_call_line(_ORCH_PATH, "execute_root_task", _CALLEE) == 2
    target.write_text("# x\n# y\n" + _ORCH_SOURCE, encoding="utf-8", newline="\n")
    assert registry.anchored_call_line(_ORCH_PATH, "execute_root_task", _CALLEE) == 4
    target.write_text(_ORCH_SOURCE.replace("execute_root_task", "renamed"), encoding="utf-8", newline="\n")
    assert registry.anchored_call_line(_ORCH_PATH, "execute_root_task", _CALLEE) == registry.UNRESOLVED_ANCHOR_LINE


_LAB_PATH = "intergrax/runtime/execution/lab_reference_agent_runtime.py"
_LAB_ANCHORS = {
    "build_lab_agent_runtime_config": "RuntimeConfig",
    "build_stub_agent_runtime_context": "RuntimeConfig",
}


def test_registered_lab_runtime_config_sites_are_anchored_and_discovered() -> None:
    """ECS-S2-01-RP5: the two lab RuntimeConfig sites follow import-only edits of their file."""
    rows = [
        r
        for r in registry.PRODUCTION_COMPOSITION_SITE_REGISTRY
        if r.path == _LAB_PATH and r.site_kind == ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW
    ]
    assert sorted(r.line_number for r in rows) == sorted(
        registry.anchored_call_line(_LAB_PATH, scope, callee) for scope, callee in _LAB_ANCHORS.items()
    )
    assert all(r.line_number != registry.UNRESOLVED_ANCHOR_LINE for r in rows)
    assert all(r.key in discovered_production_composition_site_keys() for r in rows)


@pytest.mark.parametrize("scope", sorted(_LAB_ANCHORS))
def test_a_lab_site_whose_function_is_renamed_does_not_resolve(fake_root: Path, scope: str) -> None:
    target = fake_root / _LAB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    source = f"def {scope}(request):\n    return RuntimeConfig(llm_adapter=None)\n"
    target.write_text(source, encoding="utf-8", newline="\n")
    assert registry.anchored_call_line(_LAB_PATH, scope, "RuntimeConfig") == 2
    target.write_text(source.replace(scope, "renamed"), encoding="utf-8", newline="\n")
    assert registry.anchored_call_line(_LAB_PATH, scope, "RuntimeConfig") == registry.UNRESOLVED_ANCHOR_LINE
