# © Artur Czarnecki. All rights reserved.

"""TOOL-ENG-24 — invocation pattern entry-point loader tests."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence

import pytest
from intergrax.core.plugins.discovery import reset_entry_point_spec_cache_for_tests
from intergrax.runtime.nexus.config_types import ToolInvocationMode
from intergrax.runtime.nexus.tools.tool_invocation_pattern import resolve_invocation_pattern
from intergrax.runtime.nexus.tools.tool_invocation_registry import (
    list_tool_invocation_pattern_ids,
    load_tool_invocation_pattern,
)
from intergrax.tools.core.tool_plan import ToolCallPlan
from intergrax.tools.invocation_pattern.contracts import (
    ToolInvocationInvokerPort,
    ToolInvocationPatternContext,
    ToolInvocationPatternResult,
    ToolInvocationPlannerPort,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset_entry_point_spec_cache() -> None:
    reset_entry_point_spec_cache_for_tests()
    yield
    reset_entry_point_spec_cache_for_tests()


class _EntryPoint:
    def __init__(self, name: str, value: str, group: str) -> None:
        self.name = name
        self.value = value
        self.group = group


class _EntryPoints:
    def __init__(self, entries: list[_EntryPoint]) -> None:
        self._entries = entries

    def select(self, *, group: str) -> list[_EntryPoint]:
        return [entry for entry in self._entries if entry.group == group]


class _CustomPattern:
    @property
    def pattern_id(self) -> str:
        return "custom_pattern"

    def execute(
        self,
        *,
        context: ToolInvocationPatternContext,
        invoker: ToolInvocationInvokerPort,
        planner: ToolInvocationPlannerPort,
        plan: ToolCallPlan | None,
        allowed_tool_ids: Sequence[str] | None,
        max_iterations: int,
        planner_input: object,
    ) -> ToolInvocationPatternResult:
        _ = context, invoker, planner, plan, allowed_tool_ids, max_iterations, planner_input
        return ToolInvocationPatternResult(
            pattern_id="custom_pattern",
            stop_reason="empty_tool_calls",
        )


def _patch_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = _EntryPoints(
        [
            _EntryPoint(
                "custom_pattern",
                f"{__name__}:_CustomPattern",
                "intergrax.tool_invocation_patterns",
            )
        ]
    )
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: entries)


def test_entry_point_pattern_load(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_entry_points(monkeypatch)
    loaded = load_tool_invocation_pattern("custom_pattern", require_plugin_provenance=False)
    assert loaded is not None
    assert loaded.pattern_id == "custom_pattern"


def test_resolve_invocation_pattern_prefers_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_entry_points(monkeypatch)
    resolved = resolve_invocation_pattern(
        mode=ToolInvocationMode.SINGLE_PASS,
        max_iterations=1,
        entry_point_pattern_id="custom_pattern",
        require_plugin_provenance=False,
    )
    assert resolved.pattern_id == "custom_pattern"


def test_load_tool_invocation_pattern_lazy_lookup_skips_unrelated_entry_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = _EntryPoints(
        [
            _EntryPoint(
                "a_pattern",
                f"{__name__}:_CustomPattern",
                "intergrax.tool_invocation_patterns",
            ),
            _EntryPoint(
                "z_pattern",
                f"{__name__}:_CustomPattern",
                "intergrax.tool_invocation_patterns",
            ),
        ]
    )
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: entries)
    load_calls: list[str] = []

    def _tracking_load(value: str) -> object:
        from intergrax.core.plugins.discovery import load_entry_point_value

        load_calls.append(value)
        return load_entry_point_value(value)

    monkeypatch.setattr(
        "intergrax.tools.invocation_pattern.registry.load_entry_point_value",
        _tracking_load,
    )

    loaded = load_tool_invocation_pattern("z_pattern", require_plugin_provenance=False)

    assert loaded is not None
    assert loaded.pattern_id == "custom_pattern"
    assert load_calls == [f"{__name__}:_CustomPattern"]
    assert list_tool_invocation_pattern_ids() == ("a_pattern", "z_pattern")


def test_load_tool_invocation_pattern_reuses_cached_entry_point_specs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = _EntryPoints(
        [
            _EntryPoint(
                "a_pattern",
                f"{__name__}:_CustomPattern",
                "intergrax.tool_invocation_patterns",
            ),
            _EntryPoint(
                "z_pattern",
                f"{__name__}:_CustomPattern",
                "intergrax.tool_invocation_patterns",
            ),
        ]
    )
    scan_calls = 0

    def _entry_points() -> _EntryPoints:
        nonlocal scan_calls
        scan_calls += 1
        return entries

    monkeypatch.setattr(importlib.metadata, "entry_points", _entry_points)

    load_tool_invocation_pattern("a_pattern", require_plugin_provenance=False)
    load_tool_invocation_pattern("z_pattern", require_plugin_provenance=False)
    list_tool_invocation_pattern_ids()

    assert scan_calls == 1


def test_load_tool_invocation_pattern_unknown_id_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_entry_points(monkeypatch)
    assert load_tool_invocation_pattern("missing_pattern") is None


def test_resolve_invocation_pattern_explicit_missing_id_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_entry_points(monkeypatch)
    from intergrax.tools.invocation_pattern.errors import ToolInvocationPatternResolutionError

    with pytest.raises(ToolInvocationPatternResolutionError, match="missing.custom.pattern"):
        resolve_invocation_pattern(
            mode=ToolInvocationMode.SINGLE_PASS,
            max_iterations=1,
            entry_point_pattern_id="missing.custom.pattern",
        )


def test_resolve_invocation_pattern_none_id_still_uses_mode_default() -> None:
    from intergrax.runtime.nexus.tools.patterns.single_pass import SinglePassPattern

    resolved = resolve_invocation_pattern(
        mode=ToolInvocationMode.SINGLE_PASS,
        max_iterations=1,
        entry_point_pattern_id=None,
    )
    assert isinstance(resolved, SinglePassPattern)
