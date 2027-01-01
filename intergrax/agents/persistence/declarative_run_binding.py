# © Artur Czarnecki. All rights reserved.

"""Protocol for declarative tool invokers that accept run-scoped binding."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.execution_bound_declarative_tool_invocation import (
    ExecutionBoundDeclarativeToolInvoker,
)

# Version of the ``bind_run`` call shape. 2.0.0: the caller always passes ``canonical_identity``, so an
# implementation without that keyword fails at its first run. ``isinstance`` does not check signatures.
DECLARATIVE_RUN_BINDING_VERSION = "2.0.0"


@runtime_checkable
class DeclarativeToolInvokerWithRunBinding(ExecutionBoundDeclarativeToolInvoker, Protocol):
    """Session metadata binding only; execution identity is per-call on ``invoke`` (ADR3 M4)."""

    def bind_run(
        self,
        *,
        run_id: str = "",
        task_id: str = "",
        agent_id: str = "",
        tenant_id: str = "",
        user_id: str = "",
        canonical_identity: RequestIdentity | None = None,
    ) -> None: ...
