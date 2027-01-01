# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum

from intergrax.tools.invocation_wiring_requirements import ToolInvocationWiringRequirements
from pydantic import BaseModel


class ToolRiskLevel(str, Enum):  # noqa: UP042 - str() of members is relied upon
    """Declared risk for governance, tracing, and planner filtering (§22)."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ToolIsolationRequirement(str, Enum):  # noqa: UP042 - str() of members is relied upon
    """Declarative sandbox isolation requirement for executable tools (P0-SAFETY-7A)."""

    NONE = "none"
    SANDBOX = "sandbox"


class SideEffectRetrySafety(str, Enum):  # noqa: UP042 - str() of members is relied upon
    """
      Positive retry authorization for side-effectful tools (TOOLS-05).

      ``NOT_RETRY_SAFE`` is the default — automatic runtime retry is forbidden
    until a tool contract explicitly proves retry safety.
    """

    NOT_RETRY_SAFE = "not_retry_safe"
    IDEMPOTENT = "idempotent"
    EXPLICITLY_RETRY_SAFE = "explicitly_retry_safe"


@dataclass(frozen=True, slots=True)
class ToolRetryPolicy:
    """
    Runtime-managed retry semantics for tool invocation (§22, §42.34).

    ``max_attempts=1`` means no retry (default). Agents MUST NOT implement
    their own retry loops for catalog tools.
    """

    max_attempts: int = 1
    backoff_ms: int = 0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("ToolRetryPolicy.max_attempts must be >= 1")
        if self.backoff_ms < 0:
            raise ValueError("ToolRetryPolicy.backoff_ms must be >= 0")


def typed_result_invariant[ArgsT: BaseModel, OutputT: BaseModel](
    args_model: type[ArgsT],
    output_model: type[OutputT],
    check: Callable[[ArgsT, OutputT], str | None],
) -> Callable[[BaseModel, BaseModel], str | None]:
    """A ``result_invariants`` entry for one tool's models; other models make the check fail to run."""

    def _typed(args: BaseModel, out: BaseModel) -> str | None:
        if not isinstance(args, args_model) or not isinstance(out, output_model):
            raise TypeError(f"result invariant expects {args_model.__name__} and {output_model.__name__}")
        return check(args, out)

    return _typed


@dataclass(frozen=True, slots=True)
class ToolContract:
    """
    Formal runtime contract for an atomic **tool** (LLM/MCP invocable operation).

    Skills (composable capability packs) are defined separately — see architecture §7.1.8.

    Enforced by Nexus runtime (registry + validation + trace + error mapping).
    Optional metadata fields (§7.1.6, Phase O.1) default for backward compatibility.
    """

    tool_id: str
    name: str
    description: str

    input_schema: type[BaseModel]
    output_schema: type[BaseModel]

    error_mapping: Mapping[type[Exception], str]

    side_effects: bool

    version: str = "1.0.0"
    description_short: str | None = None
    risk_level: ToolRiskLevel = ToolRiskLevel.LOW
    timeout_ms: int = 30_000
    retry_policy: ToolRetryPolicy = ToolRetryPolicy()
    side_effect_retry_safety: SideEffectRetrySafety = SideEffectRetrySafety.NOT_RETRY_SAFE
    injects_context: bool = False
    category: str = ""
    tags: tuple[str, ...] = ()
    isolation_requirement: ToolIsolationRequirement = ToolIsolationRequirement.NONE
    semantic_evidence_reference: str | None = None
    # Declared result checks. A result is "verified" only when at least one is declared and all pass.
    # Each invariant takes (input, output), is deterministic and returns a violation reason or None.
    result_invariants: tuple[Callable[[BaseModel, BaseModel], str | None], ...] = ()
    # Output fields that must carry a non-empty source or receipt reference.
    result_reference_fields: tuple[str, ...] = ()
    invocation_wiring_requirements: ToolInvocationWiringRequirements = field(
        default_factory=ToolInvocationWiringRequirements,
    )

    def __post_init__(self) -> None:
        if self.timeout_ms < 1:
            raise ValueError("ToolContract.timeout_ms must be >= 1")

    def llm_description(self, *, compact: bool = False) -> str:
        """Description exposed to LLM tool-selection surfaces (OpenAI, MCP)."""
        if compact and self.description_short:
            return self.description_short
        return self.description

    @property
    def requires_sandbox_isolation(self) -> bool:
        """True when runtime must enforce sandbox availability before execution."""
        return self.isolation_requirement is ToolIsolationRequirement.SANDBOX


def contract_requires_sandbox_isolation(contract: ToolContract) -> bool:
    """Contract-driven isolation check (not tool_id authority)."""
    return contract.requires_sandbox_isolation
