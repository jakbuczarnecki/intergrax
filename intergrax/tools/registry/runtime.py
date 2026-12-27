# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List  # noqa: UP035

from pydantic import BaseModel

from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.registry.provenance import ToolRuntimeActivationMetadata
from intergrax.tools.tool_executor import ToolHandler


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """
    Runtime binding between a formal ToolContract and its handler implementation.
    """

    contract: ToolContract
    handler: ToolHandler[BaseModel, BaseModel]
    activation: ToolRuntimeActivationMetadata | None = None
    # Tenant of a handler that holds no wiring context of its own (application-owned tools).
    wiring_tenant_id: str | None = None


class ToolRegistry:
    """
    Runtime-owned tool registry.

    - keyed strictly by tool_id
    - immutable contracts
    - handlers are execution-only (no enforcement)
    """

    def __init__(self) -> None:
        self._tools: Dict[str, RegisteredTool] = {}  # noqa: UP006

    def register(
        self,
        contract: ToolContract,
        handler: ToolHandler[BaseModel, BaseModel],
        *,
        activation: ToolRuntimeActivationMetadata | None = None,
        wiring_tenant_id: str | None = None,
    ) -> None:
        if contract.tool_id in self._tools:
            raise ValueError(f"Tool already registered: {contract.tool_id}")
        self._tools[contract.tool_id] = RegisteredTool(
            contract=contract,
            handler=handler,
            activation=activation,
            wiring_tenant_id=wiring_tenant_id,
        )

    def get(self, tool_id: str) -> RegisteredTool:
        try:
            return self._tools[tool_id]
        except KeyError as exc:
            raise KeyError(f"Tool not registered: {tool_id}") from exc

    def has(self, tool_id: str) -> bool:
        return tool_id in self._tools

    def activation_metadata(self, tool_id: str) -> ToolRuntimeActivationMetadata | None:
        registered = self._tools.get(tool_id)
        if registered is None:
            return None
        return registered.activation

    def list(self) -> List[RegisteredTool]:  # noqa: UP006
        return list(self._tools.values())

    def tool_ids(self) -> List[str]:  # noqa: UP006
        return sorted(self._tools)

    def unregister(self, tool_id: str) -> None:
        self._tools.pop(tool_id, None)
