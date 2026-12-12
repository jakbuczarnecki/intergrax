# © Artur Czarnecki. All rights reserved.

"""Subprocess Nexus MCP (catalog discovery) for TLX-TL11 physical qualification."""

from __future__ import annotations

import os
import socket
import sys
import time

if os.environ.get("TOOL_LIFE_X_TL11_MODE") == "unavailable":
    raise SystemExit(2)

import uvicorn
from fastapi import FastAPI
from intergrax.applications._shared.fastapi_mcp import couple_fastapi_with_mcp
from intergrax.applications._shared.mcp_identity_mode import McpIdentityMode
from intergrax.applications._shared.mcp_nexus_server import build_nexus_mcp_server
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.tools.core.contracts import ToolContract, ToolRiskLevel
from intergrax.tools.registry.runtime import RegisteredTool, ToolRegistry
from intergrax.tools.tool_executor import ToolHandler
from pydantic import BaseModel

_MODE = os.environ.get("TOOL_LIFE_X_TL11_MODE", "ok")
_REQUIRE_AUTH = os.environ.get("TOOL_LIFE_X_TL11_REQUIRE_AUTH", "") == "1"

# Faults are armed only after composition: composing the MCP server enumerates the registry once, and a fault
# armed earlier would hang or kill the process before it prints its port (R-P7-02 root cause).
_FAULTS_ARMED = False


class _In(BaseModel):
    query: str = "x"


class _Out(BaseModel):
    value: str = "ok"


def _catalog_handler() -> ToolHandler[_In, _Out]:
    async def _run(_input: _In, _ctx: object) -> _Out:
        raise AssertionError("catalog discovery qualification must not invoke business handlers")

    return _run


def _contract(tool_id: str) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        name=tool_id,
        description=f"TL11 qual tool {tool_id}",
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=False,
        risk_level=ToolRiskLevel.LOW,
        category="tl11-qual",
    )


class _StubHostExecution:
    async def execute(
        self,
        task: Task,
        *,
        run_id: object = None,
        attempt_id: object = None,
        execution_id: object = None,
        resume_checkpoint: object = None,
        restore_existing_execution: bool = False,
    ) -> TaskResult:
        return TaskResult(
            task_id=task.task_id or mint_task_id(),
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="tl11-stub",
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )


def _inject_catalog_dependency_fault(phase: str) -> None:
    """Fault injection at ToolRegistry read boundary (production mount unchanged)."""
    if not _FAULTS_ARMED:
        return
    if phase == "list":
        if _MODE == "hang_list":
            time.sleep(10_000)
        elif _MODE == "slow_list":
            time.sleep(2.5)
        elif _MODE == "crash_list":
            time.sleep(0.2)
            os._exit(7)
    elif phase == "describe":
        if _MODE == "hang_describe":
            time.sleep(10_000)
        elif _MODE == "crash_describe":
            time.sleep(0.15)
            os._exit(8)


def _arm_registry_read_faults() -> None:
    """Install the faults on the ToolRegistry read boundary AFTER the MCP server is composed.

    The engine serves the catalog from an allowlist-filtered copy (a plain ``ToolRegistry``), so a fault placed
    in a registry subclass would never fire (R-P7-02 root cause 2); patching the class methods covers the copy.
    """
    global _FAULTS_ARMED
    original_list = ToolRegistry.list
    original_get = ToolRegistry.get

    def _list(self: ToolRegistry) -> list[RegisteredTool]:
        _inject_catalog_dependency_fault("list")
        return original_list(self)

    def _get(self: ToolRegistry, tool_id: str) -> RegisteredTool:
        _inject_catalog_dependency_fault("describe")
        return original_get(self, tool_id)

    ToolRegistry.list = _list  # type: ignore[method-assign]
    ToolRegistry.get = _get  # type: ignore[method-assign]
    _FAULTS_ARMED = True


def main() -> None:
    if _MODE == "unavailable":
        sys.exit(2)
    if _MODE == "never_ready":
        time.sleep(60_000)
        return

    registry = ToolRegistry()
    registry.register(_contract("tl11.qual.one"), _catalog_handler())

    mcp = build_nexus_mcp_server(
        name="tool-life-x-tl11-catalog",
        host_execution=_StubHostExecution(),
        registry=AgentRegistry(),
        default_capability="tl11.qual.cap",
        tool_registry=registry,
        # qualification fixture without harness auth in the default mode: explicit local-development identity
        identity_mode=McpIdentityMode.LOCAL_DEV_EXPLICIT,
    )

    if _REQUIRE_AUTH:
        api = FastAPI()
        api.state.harness_auth = HarnessAuthState(
            require_api_key=True,
            resolved_api_key="tl11-qual-secret",
            api_key_principal_tenant_id="tl11-bound-tenant",
        )
        http_app = couple_fastapi_with_mcp(api, mcp, mount_path="/mcp")
    else:
        http_app = mcp.http_app(path="/")

    _arm_registry_read_faults()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    # Listen before announcing the port: early client connections wait in the backlog instead of being refused.
    sock.listen()
    print(port, flush=True)
    uvicorn.Server(uvicorn.Config(http_app, log_level="error")).run(sockets=[sock])


if __name__ == "__main__":
    main()
