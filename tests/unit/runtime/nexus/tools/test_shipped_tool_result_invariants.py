# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""IIS W5-03: invariants declared by shipped tools, checked on the real invocation path."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile, PolicyRulesProfile
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.queueing.contracts.task_queue import TaskHandle
from intergrax.runtime.architecture.online_evaluation_registry import InMemoryOnlineEvaluationRegistry
from intergrax.runtime.governance.active_governed_execution_task import (
    bind_governed_execution_task,
    reset_governed_execution_task,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.runtime.workspace.shadow_workspace import ShadowWorkspace
from intergrax.tools.execution_models import ToolExecutionRequest, ToolExecutionResult
from intergrax.tools.providers.cache.bundle import register_cache_tools
from intergrax.tools.providers.cache.contracts import CacheGetInput
from intergrax.tools.providers.eval.bundle import register_eval_tools
from intergrax.tools.providers.eval.contracts import EvalSummarizeReleaseInput
from intergrax.tools.providers.filesystem.bundle import register_filesystem_tools
from intergrax.tools.providers.filesystem.contracts import (
    FilesystemGlobInput,
    FilesystemListInput,
    FilesystemReadTextInput,
    FilesystemWriteTextInput,
)
from intergrax.tools.providers.health.bundle import register_health_tools
from intergrax.tools.providers.health.contracts import HealthCheckProfileInput
from intergrax.tools.providers.message_bus.bundle import register_message_bus_tools
from intergrax.tools.providers.message_bus.contracts import MessageBusEnqueueInput
from intergrax.tools.providers.security.bundle import register_security_tools
from intergrax.tools.providers.security.contracts import SecurityFindingOutput, SecuritySummarizeFindingsInput
from intergrax.tools.providers.workspace.bundle import register_workspace_tools
from intergrax.tools.providers.workspace.contracts import WorkspaceSearchInput
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel
from testing_support.builder import (
    build_runtime_state_for_tests,
    build_task_for_tests,
    canonical_governed_execution_scope,
)

pytestmark = pytest.mark.unit

_RUN = "invariant_run"
_TENANT = "test-tenant"
_SIDE_EFFECT_TOOLS = ("filesystem.write_text", "message_bus.enqueue")


class _Cache:
    def __init__(self, values: dict[str, bytes]) -> None:
        self._values = values

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self._values.get(key)


class _Bus:
    def enqueue(self, request: Any) -> TaskHandle:
        return TaskHandle(task_id="task-1", provider="fake", tenant_id=request.tenant_id)


class _Executor:
    """The real handler, with an optional change of its output afterwards."""

    def __init__(self, registry: ToolRegistry, tamper: Callable[[Any], Any] | None) -> None:
        self._inner = RegistryToolExecutor(registry)
        self._tamper = tamper

    def execute(self, request: ToolExecutionRequest[BaseModel]) -> BaseModel:
        out = self._inner.execute(request)
        return out if self._tamper is None else self._tamper(out)


@pytest.fixture
def wiring(tmp_path: Path) -> ToolWiringContext:
    (tmp_path / "a.txt").write_text("", encoding="utf-8")
    (tmp_path / "b.txt").write_text("zażółć", encoding="utf-8")
    workspace = ShadowWorkspace.create(tmp_path / "ws", tenant_id=_TENANT, task_id="task-1")
    workspace.write_text("src/main.py", "return 42\nreturn 42\n")
    return ToolWiringContext(
        tenant_id=_TENANT,
        read_allowlist_roots=frozenset({str(tmp_path)}),
        shadow_workspace=workspace,
        integration_profile=IntegrationProfile(),
        key_value_cache=_Cache({"empty": b"", "full": b"x"}),
        evaluation_registry=InMemoryOnlineEvaluationRegistry(),
        message_bus=_Bus(),
    )


def _invoke(
    wiring: ToolWiringContext,
    tool_id: str,
    params: BaseModel,
    tamper: Callable[[Any], Any] | None = None,
) -> ToolExecutionResult[BaseModel]:
    registry = ToolRegistry()
    for register in (
        register_cache_tools,
        register_eval_tools,
        register_filesystem_tools,
        register_health_tools,
        register_message_bus_tools,
        register_security_tools,
        register_workspace_tools,
    ):
        register(registry, wiring)
    invoker = RuntimeToolInvoker(registry=registry, executor=_Executor(registry, tamper))
    state = build_runtime_state_for_tests(run_id=_RUN)
    policy = ApplicationEnvironmentProfile.lab_defaults(profile_id="invariants-test").model_copy(
        update={
            "policy_rules": PolicyRulesProfile(
                inline_rules=[
                    {
                        "rule_id": f"{name}.allow",
                        "handler_id": "deny_tool",
                        "resource_kind": "tool",
                        "resource_id": name,
                        "action": "allow",
                    }
                    for name in _SIDE_EFFECT_TOOLS
                ],
                policy_enforcement_mode="enforce",
            ),
        },
    )
    cfg = replace(state.context.config, policy_bundle=wire_policy_bundle(policy))
    state = replace(state, context=replace(state.context, config=cfg))
    request = ToolExecutionRequest(run_id=_RUN, step_id="step-1", tool_id=tool_id, input=params)
    task_token = bind_governed_execution_task(build_task_for_tests(tenant_id=_TENANT, user_id="u1"))
    try:
        with canonical_governed_execution_scope(_RUN, governance_tenant_id=_TENANT, governance_principal_id="u1"):
            return invoker.invoke(state=state, agent_id="agent", request=request)
    finally:
        reset_governed_execution_task(task_token)


def _findings(*severities: str) -> SecuritySummarizeFindingsInput:
    return SecuritySummarizeFindingsInput(findings=[SecurityFindingOutput(severity=s) for s in severities])


def _with(**changes: Any) -> Callable[[Any], Any]:
    return lambda out: out.model_copy(update=changes)


_Case = tuple[str, Callable[[Path], BaseModel]]

_SECURITY: _Case = ("security.summarize_findings", lambda _: _findings(" Critical ", "high", ""))
_HEALTH: _Case = ("health.check_profile", lambda _: HealthCheckProfileInput())
_LIST: _Case = ("filesystem.list", lambda root: FilesystemListInput(path=str(root), limit=2))
_GLOB: _Case = ("filesystem.glob", lambda root: FilesystemGlobInput(root=str(root), pattern="*.txt", limit=1))
_READ: _Case = ("filesystem.read_text", lambda root: FilesystemReadTextInput(path=str(root / "b.txt")))
_WRITE: _Case = (
    "filesystem.write_text",
    lambda root: FilesystemWriteTextInput(path=str(root / "c.txt"), content="ż"),
)
_CACHE: _Case = ("cache.get", lambda _: CacheGetInput(tenant_id=_TENANT, key=" full "))
_SEARCH: _Case = ("workspace.search", lambda _: WorkspaceSearchInput(query="return", max_matches=2))
_EVAL: _Case = ("eval.summarize_release", lambda _: EvalSummarizeReleaseInput(release_id=" r1 "))
_BUS: _Case = (
    "message_bus.enqueue",
    lambda _: MessageBusEnqueueInput(tenant_id=_TENANT, run_id="r", task_name="t", payload_base64="eA=="),
)

_EDGES: tuple[_Case, ...] = (
    _SECURITY,
    ("security.summarize_findings", lambda _: _findings()),
    _HEALTH,
    _LIST,
    _GLOB,
    ("filesystem.glob", lambda root: FilesystemGlobInput(root=str(root), pattern="*.none")),
    _READ,
    ("filesystem.read_text", lambda root: FilesystemReadTextInput(path=str(root / "a.txt"), max_bytes=1)),
    _WRITE,
    ("filesystem.write_text", lambda root: FilesystemWriteTextInput(path=str(root / "d.txt"), content="")),
    _CACHE,
    ("cache.get", lambda _: CacheGetInput(tenant_id=_TENANT, key="empty")),
    ("cache.get", lambda _: CacheGetInput(tenant_id=_TENANT, key="missing")),
    _SEARCH,
    ("workspace.search", lambda _: WorkspaceSearchInput(query="absent")),
    _EVAL,
    _BUS,
)


@pytest.mark.parametrize(("tool_id", "build"), _EDGES)
def test_legitimate_output_is_accepted(
    wiring: ToolWiringContext,
    tmp_path: Path,
    tool_id: str,
    build: Callable[[Path], BaseModel],
) -> None:
    result = _invoke(wiring, tool_id, build(tmp_path))

    assert result.success is True, result.error


@pytest.mark.parametrize(
    ("case", "tamper", "reason"),
    (
        (_SECURITY, _with(total=9), "findings_total_mismatch"),
        (_SECURITY, _with(high_count=0), "severity_count_mismatch"),
        (_HEALTH, _with(healthy_count=1), "health_count_mismatch"),
        (_LIST, _with(total=9), "entry_total_mismatch"),
        (_LIST, lambda out: out.model_copy(update={"entries": out.entries * 2, "total": 4}), "entry_limit_exceeded"),
        (_GLOB, _with(total=0), "path_total_mismatch"),
        (_GLOB, _with(paths=["a", "b"], total=2), "path_limit_exceeded"),
        (_READ, _with(truncated=True), "truncated_flag_mismatch"),
        (_READ, _with(text="x" * 70000), "text_exceeds_max_bytes"),
        (_WRITE, _with(size_bytes=1), "written_size_mismatch"),
        (_WRITE, _with(path=""), "path"),
        (_CACHE, _with(key="other"), "cache_key_mismatch"),
        (_CACHE, _with(found=False), "value_without_hit"),
        (_SEARCH, _with(match_count=1), "match_count_mismatch"),
        (
            _SEARCH,
            lambda out: out.model_copy(update={"matches": out.matches * 2, "match_count": 4}),
            "match_limit_exceeded",
        ),
        (_EVAL, _with(release_id="r2"), "release_id_mismatch"),
        (_EVAL, _with(observation_count=1), "observation_count_mismatch"),
        (_EVAL, _with(pass_rate=1.0), "pass_rate_mismatch"),
        (_BUS, _with(task_id=""), "task_id"),
    ),
)
def test_contradicting_output_is_rejected(
    wiring: ToolWiringContext,
    tmp_path: Path,
    case: _Case,
    tamper: Callable[[Any], Any],
    reason: str,
) -> None:
    tool_id, build = case

    result = _invoke(wiring, tool_id, build(tmp_path), tamper)

    assert result.success is False
    assert result.error is not None
    assert result.error.error_code == RuntimeErrorCode.QUALITY_ERROR
    assert reason in result.error.error_message
