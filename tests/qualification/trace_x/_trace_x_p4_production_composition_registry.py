# © Artur Czarnecki. All rights reserved.

"""Explicit TRACE-X-P4-R5 sanctioned production composition site registry."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final

from tests.qualification.trace_x._trace_x_p4_production_composition_types import (
    ProductionCompositionSiteClassification,
    ProductionCompositionSiteKind,
    RegisteredProductionCompositionSite,
)

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
UNRESOLVED_ANCHOR_LINE: Final[int] = -1


def _call_callee_name(node: ast.Call) -> str | None:
    """Same callee reading as the discovery (``_ast_call_callee_root_name``), including ``Name[...](...)``."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Subscript):
        inner = func.value
        if isinstance(inner, ast.Name):
            return inner.id
        if isinstance(inner, ast.Attribute):
            return inner.attr
    return None


def anchored_call_line(path: str, scope: str, callee: str) -> int:
    """Line of the one call to ``callee`` inside the function ``scope`` of ``path``.

    ``scope`` is ``Class.method`` or a module-level ``function``. A site pinned this way follows unrelated edits
    of its file but not a change of what the site is: the call must stay inside that function and be the only
    call of that callee there. When the file, the function or the call is missing, or the call is no longer
    unique, the result is ``UNRESOLVED_ANCHOR_LINE``, which no discovered site has, so the registry parity gate
    is red (it never resolves to a guess).
    """
    class_name, dot, method_name = scope.partition(".")
    try:
        tree = ast.parse((_REPO_ROOT / path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return UNRESOLVED_ANCHOR_LINE
    if dot:
        members = [
            member
            for cls in tree.body
            if isinstance(cls, ast.ClassDef) and cls.name == class_name
            for member in cls.body
        ]
    else:
        method_name = class_name
        members = list(tree.body)
    functions = [
        member
        for member in members
        if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef) and member.name == method_name
    ]
    if len(functions) != 1:
        return UNRESOLVED_ANCHOR_LINE
    calls = [n for n in ast.walk(functions[0]) if isinstance(n, ast.Call) and _call_callee_name(n) == callee]
    return calls[0].lineno if len(calls) == 1 else UNRESOLVED_ANCHOR_LINE


PRODUCTION_COMPOSITION_SITE_REGISTRY: Final[tuple[RegisteredProductionCompositionSite, ...]] = (
    RegisteredProductionCompositionSite(
        path="intergrax/applications/_shared/acp_runtime_session_hooks.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW,
        line_number=48,
        classification=ProductionCompositionSiteClassification.DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME,
        composition_anchor="ACP session hook RuntimeConfig (not materialize_runtime_config bridge)",
        inference_executor_supplied=False,
        p4_wrap_applied=False,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/applications/_shared/runtime_config_bridge.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW,
        # Anchored on the call inside materialize_runtime_config, not on a bare line.
        line_number=anchored_call_line(
            "intergrax/applications/_shared/runtime_config_bridge.py",
            "materialize_runtime_config",
            "RuntimeConfig",
        ),
        classification=ProductionCompositionSiteClassification.SANCTIONED_PRODUCTION_ROOT,
        composition_anchor="materialize_runtime_config initial RuntimeConfig",
        inference_executor_supplied=False,
        p4_wrap_applied=None,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q10_sanctioned_runtime_config_llm_adapter_wrap_propagation",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/applications/_shared/runtime_config_bridge.py",
        site_kind=ProductionCompositionSiteKind.SANCTIONED_LLM_ADAPTER_P4_WRAP,
        # Anchored on the call inside materialize_runtime_config, not on a bare line.
        line_number=anchored_call_line(
            "intergrax/applications/_shared/runtime_config_bridge.py",
            "materialize_runtime_config",
            "wrap_model_call_runtime_evidence",
        ),
        classification=ProductionCompositionSiteClassification.SANCTIONED_PRODUCTION_ROOT,
        composition_anchor="materialize_runtime_config canonical P4 wrap assignment",
        inference_executor_supplied=False,
        p4_wrap_applied=True,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q10_sanctioned_runtime_config_llm_adapter_wrap_propagation",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/execution/host_task.py",
        site_kind=ProductionCompositionSiteKind.STRATEGY_EXECUTION_ROUTER_INSTANTIATION,
        # Anchored on the symbol and the call, not on a bare line.
        line_number=anchored_call_line(
            "intergrax/runtime/execution/host_task.py",
            "build_host_task_strategy_router",
            "StrategyExecutionRouter",
        ),
        classification=ProductionCompositionSiteClassification.SANCTIONED_PRODUCTION_ROUTER,
        composition_anchor="build_host_task_strategy_router",
        inference_executor_supplied=False,
        p4_wrap_applied=None,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q06_inference_executor_unreachable_from_sanctioned_routers",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/execution/lab_reference_agent_runtime.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW,
        # Anchored on the symbol and the call, not on a bare line (ECS-S2-01 RP5).
        line_number=anchored_call_line(
            "intergrax/runtime/execution/lab_reference_agent_runtime.py",
            "build_lab_agent_runtime_config",
            "RuntimeConfig",
        ),
        classification=ProductionCompositionSiteClassification.DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME,
        composition_anchor="lab reference agent runtime",
        inference_executor_supplied=False,
        p4_wrap_applied=False,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/execution/lab_reference_agent_runtime.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW,
        # Anchored on the symbol and the call, not on a bare line (ECS-S2-01 RP5).
        line_number=anchored_call_line(
            "intergrax/runtime/execution/lab_reference_agent_runtime.py",
            "build_stub_agent_runtime_context",
            "RuntimeConfig",
        ),
        classification=ProductionCompositionSiteClassification.DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME,
        composition_anchor="Tier-1 reference stub RuntimeConfig (consolidated Tier-2 agent and authoring stubs)",
        inference_executor_supplied=False,
        p4_wrap_applied=False,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/execution/orchestration.py",
        site_kind=ProductionCompositionSiteKind.STRATEGY_EXECUTION_ROUTER_INSTANTIATION,
        # Anchored on the symbol and the call, not on a bare line (ECS-S2-01 RP4).
        line_number=anchored_call_line(
            "intergrax/runtime/execution/orchestration.py", "execute_root_task", "StrategyExecutionRouter"
        ),
        classification=ProductionCompositionSiteClassification.SANCTIONED_PRODUCTION_ROUTER,
        composition_anchor="root orchestration StrategyExecutionRouter",
        inference_executor_supplied=False,
        p4_wrap_applied=None,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q06_inference_executor_unreachable_from_sanctioned_routers",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW,
        # Anchored on the symbol and the call, not on a bare line.
        line_number=anchored_call_line(
            "intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
            "CatalogDeclarativeToolInvoker._runtime_state",
            "RuntimeConfig",
        ),
        classification=ProductionCompositionSiteClassification.DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME,
        composition_anchor="catalog dispatch LLM stub RuntimeConfig",
        inference_executor_supplied=False,
        p4_wrap_applied=False,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/nexus/context/context_manager.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW,
        # Anchored on the call inside build_agent_context_async: the after-hook write order moved the line.
        line_number=anchored_call_line(
            "intergrax/runtime/nexus/context/context_manager.py",
            "ContextManager.build_agent_context_async",
            "RuntimeConfig",
        ),
        classification=ProductionCompositionSiteClassification.DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME,
        composition_anchor="context manager non-strict RuntimeConfig assembly",
        inference_executor_supplied=False,
        p4_wrap_applied=False,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/nexus/context/uaep_assemble.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW,
        line_number=anchored_call_line(
            "intergrax/runtime/nexus/context/uaep_assemble.py", "assemble_uaep_session_messages", "RuntimeConfig"
        ),
        classification=ProductionCompositionSiteClassification.DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME,
        composition_anchor="UAEP assemble RuntimeConfig production_mode=False",
        inference_executor_supplied=False,
        p4_wrap_applied=False,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/nexus/execution/graph_executor.py",
        site_kind=ProductionCompositionSiteKind.STRATEGY_EXECUTION_ROUTER_INSTANTIATION,
        # Anchored on the symbol and the call, not on a bare line: the file changes often (ECS-S2-01 RP4).
        line_number=anchored_call_line(
            "intergrax/runtime/nexus/execution/graph_executor.py", "GraphExecutor.__init__", "StrategyExecutionRouter"
        ),
        classification=ProductionCompositionSiteClassification.SANCTIONED_PRODUCTION_ROUTER,
        composition_anchor="GraphExecutor StrategyExecutionRouter",
        inference_executor_supplied=False,
        p4_wrap_applied=None,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q06_inference_executor_unreachable_from_sanctioned_routers",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_CONFIG_LLM_ADAPTER_KW,
        line_number=148,
        classification=ProductionCompositionSiteClassification.DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME,
        composition_anchor="catalog tool invoker LLM stub RuntimeConfig",
        inference_executor_supplied=False,
        p4_wrap_applied=False,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/governance/governed_inference_composition.py",
        site_kind=ProductionCompositionSiteKind.GOVERNED_INFERENCE_EXECUTOR_FACTORY_DEF,
        line_number=27,
        classification=ProductionCompositionSiteClassification.INTERNAL_FACTORY_NO_PRODUCTION_CALLER,
        composition_anchor="build_governed_inference_executor factory definition",
        inference_executor_supplied=False,
        p4_wrap_applied=None,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
    RegisteredProductionCompositionSite(
        path="intergrax/runtime/governance/governed_inference_composition.py",
        site_kind=ProductionCompositionSiteKind.RUNTIME_INFERENCE_EXECUTOR_INSTANTIATION,
        line_number=40,
        classification=ProductionCompositionSiteClassification.INTERNAL_FACTORY_NO_PRODUCTION_CALLER,
        composition_anchor="InferenceExecutor construction inside governed inference factory",
        inference_executor_supplied=False,
        p4_wrap_applied=None,
        evidence_nodeid="test_trace_x_p4_r5_closed_world.py::test_txp4r5_q04_production_composition_registry_parity",
    ),
)

__all__ = ["PRODUCTION_COMPOSITION_SITE_REGISTRY"]
