# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from dataclasses import dataclass

from intergrax.contracts.frozen_exception import interpreter_settable


@interpreter_settable
@dataclass(frozen=True)
class ToolScopeViolationError(RuntimeError):
    """
    Raised when a tool execution attempt violates ToolScopePolicy.

    This is a hard ENGINE-level capability boundary breach.
    It must be treated as non-retryable.
    """

    run_id: str
    agent_id: str
    tool_id: str

    def __str__(self) -> str:
        return f"Tool '{self.tool_id}' is not allowed for agent '{self.agent_id}' (run_id={self.run_id})."


TOOL_HOST_TENANT_MISMATCH = "tool_host_tenant_mismatch"
TOOL_HOST_TENANT_RUN_MISSING = "tool_host_tenant_run_missing"


@interpreter_settable
@dataclass(frozen=True)
class ToolHostTenantViolationError(ToolScopeViolationError):
    """
    Raised when the run tenant is not the tenant the tool wiring is bound to.

    Not a capability decision: no agent grant or scope policy can reopen it.
    """

    reason: str

    def __str__(self) -> str:
        return f"Tool '{self.tool_id}' refused for agent '{self.agent_id}' (run_id={self.run_id}): {self.reason}"
