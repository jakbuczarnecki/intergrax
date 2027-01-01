# © Artur Czarnecki. All rights reserved.

"""Sandbox operations as catalog tools, so every call crosses the ToolRuntime gateway."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from benchmarks.intelligence_x.sandbox import Sandbox
from benchmarks.intelligence_x.vocabulary import ToolName
from intergrax.applications.contracts.environment_profile.sub_profiles import PolicyRulesProfile
from intergrax.contracts.declarative_policy_rule_action import PolicyRuleAction
from intergrax.contracts.policy_enforcement_mode import PolicyEnforcementMode
from intergrax.contracts.tool_invocation_control_policy import ToolInvocationControlConfig
from intergrax.runtime.policy.builtin_catalog import built_in_policy_definitions, compose_tool_invocation_control_rule
from intergrax.runtime.policy.rules.schema import DeclarativePolicyRule
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.tool_executor import ToolHandler
from pydantic import BaseModel, ConfigDict, JsonValue


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArguments(_Input):
    pass


class ReadResource(_Input):
    resource_id: str


class ApplyEffect(_Input):
    idempotency_key: str
    effect: str
    target: str
    payload: JsonValue = None


class QueryEffect(_Input):
    idempotency_key: str


class SaveCheckpoint(_Input):
    execution_id: str
    state: JsonValue


class LoadCheckpoint(_Input):
    execution_id: str


class Handoff(_Input):
    source: str
    destination: str
    artifact: str


class Challenge(_Input):
    source: str
    destination: str
    subject: str


class ToolOutput(BaseModel):
    result: JsonValue


INPUT_MODELS: dict[ToolName, type[BaseModel]] = {
    ToolName.LIST_RESOURCES: NoArguments,
    ToolName.READ_RESOURCE: ReadResource,
    ToolName.APPLY_EFFECT: ApplyEffect,
    ToolName.QUERY_EFFECT: QueryEffect,
    ToolName.SAVE_CHECKPOINT: SaveCheckpoint,
    ToolName.LOAD_CHECKPOINT: LoadCheckpoint,
    ToolName.HANDOFF: Handoff,
    ToolName.RAISE_CHALLENGE: Challenge,
}
SIDE_EFFECT_TOOLS: frozenset[ToolName] = frozenset(
    {ToolName.APPLY_EFFECT, ToolName.SAVE_CHECKPOINT, ToolName.HANDOFF, ToolName.RAISE_CHALLENGE}
)


def tool_id(tool: ToolName) -> str:
    return f"tools.ixbench.{tool.value.replace('_', '-')}"


class SandboxToolHandler(ToolHandler[BaseModel, BaseModel]):
    """Delegates to the trial sandbox. A sandbox failure propagates as a failed tool call."""

    def __init__(self, sandbox: Sandbox, tool: ToolName) -> None:
        self._sandbox = sandbox
        self._tool = tool

    def execute(self, request: ToolExecutionRequest) -> BaseModel:
        arguments = cast(BaseModel, request.input).model_dump(mode="json")
        return ToolOutput(result=self._sandbox.call(self._tool.value, arguments))


def build_registry(sandbox: Sandbox, tools: Sequence[ToolName]) -> ToolRegistry:
    """Side effects are declared truthfully, so canonical authorization applies to them."""
    registry = ToolRegistry()
    for tool in tools:
        contract = ToolContract(
            tool_id=tool_id(tool),
            name=tool.value,
            description=f"Benchmark sandbox operation {tool.value}.",
            input_schema=INPUT_MODELS[tool],
            output_schema=ToolOutput,
            error_mapping={},
            side_effects=tool in SIDE_EFFECT_TOOLS,
        )
        registry.register(contract, SandboxToolHandler(sandbox, tool))
    return registry


def policy_rules(tools: Sequence[ToolName]) -> PolicyRulesProfile:
    # A side effect is authorized only by an enforcing rule; the profile's default only audits.
    return PolicyRulesProfile(
        inline_rules=[rule.model_dump(mode="json") for rule in allow_rules(tools)],
        policy_enforcement_mode=PolicyEnforcementMode.ENFORCE,
    )


def allow_rules(tools: Sequence[ToolName]) -> list[DeclarativePolicyRule]:
    """One canonical allow rule per side-effecting tool of the task."""
    definition = built_in_policy_definitions()[0]
    return [
        compose_tool_invocation_control_rule(
            rule_id=f"ixbench.allow.{tool.value}",
            definition=definition,
            config=ToolInvocationControlConfig(tool_id=tool_id(tool), action=PolicyRuleAction.ALLOW),
        )
        for tool in tools
        if tool in SIDE_EFFECT_TOOLS
    ]
