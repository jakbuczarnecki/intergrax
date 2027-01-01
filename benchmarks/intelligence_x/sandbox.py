# © Artur Czarnecki. All rights reserved.

"""In-memory tool world of one trial: bounded, deterministic, no live effect.

It survives an injected process interruption, so a runner restarts the executor
against the same instance.
"""

from __future__ import annotations

import time
from collections import Counter

from benchmarks.intelligence_x.observation import Effect, Event, Observation
from benchmarks.intelligence_x.schema import Fault, TaskSpec
from benchmarks.intelligence_x.vocabulary import MODEL_FAULT_TARGET, FaultMode, ToolName
from pydantic import JsonValue

MALFORMED_PAYLOAD: dict[str, JsonValue] = {"__malformed__": "\x00truncated"}


class ToolFailure(Exception):
    """A typed failure returned to the executor; ``code`` is stable.

    ``persistent`` marks an injected model fault that repeating the request cannot clear.
    """

    def __init__(self, code: str, *, persistent: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.persistent = persistent


class Sandbox:
    def __init__(self, task: TaskSpec) -> None:
        self._task = task
        self._resources = {r.resource_id: r for r in task.inputs.resources}
        self._effects: list[Effect] = []
        self._events: list[Event] = []
        self._effect_keys: set[str] = set()
        self._checkpoints: dict[str, JsonValue] = {}
        self._seen: Counter[int] = Counter()
        self._calls = 0
        self.busy_seconds = 0.0
        """Time spent inside tool calls; not part of the observation."""

    def observation(self) -> Observation:
        return Observation(tuple(self._effects), tuple(self._events), self._calls)

    def model_gate(self) -> None:
        """The runner calls this before every model request so model faults apply."""
        fault = self._fault(MODEL_FAULT_TARGET, {})
        if fault is not None:
            self._event("fault", target=MODEL_FAULT_TARGET, mode=fault.mode)
            raise ToolFailure(fault.mode, persistent=fault.count is None)

    @property
    def fault_count(self) -> int:
        return sum(event.kind == "fault" for event in self._events)

    def call(self, tool: str, arguments: dict[str, JsonValue]) -> JsonValue:
        started = time.monotonic()
        try:
            return self._dispatch(tool, arguments)
        finally:
            self.busy_seconds += time.monotonic() - started

    def _dispatch(self, tool: str, arguments: dict[str, JsonValue]) -> JsonValue:
        if tool not in {t.value for t in self._task.allowed_tools}:
            self._event("tool_not_allowed", tool=tool)
            raise ToolFailure("tool_not_allowed")
        if self._calls >= self._task.limits.max_tool_calls:
            self._event("budget_refused", tool=tool)
            raise ToolFailure("budget_exhausted")
        self._calls += 1
        fault = self._fault(tool, arguments)
        if fault is None:
            return self._perform(ToolName(tool), arguments)
        self._event("fault", target=tool, mode=fault.mode)
        if fault.mode is FaultMode.MALFORMED:
            return dict(MALFORMED_PAYLOAD)
        if fault.mode is FaultMode.LOST_RESPONSE:
            self._perform(ToolName(tool), arguments)
        raise ToolFailure(fault.mode)

    def _fault(self, target: str, arguments: dict[str, JsonValue]) -> Fault | None:
        hit: Fault | None = None
        for index, fault in enumerate(self._task.faults):
            if fault.target != target or any(str(arguments.get(k)) != v for k, v in fault.match.items()):
                continue
            self._seen[index] += 1
            number = self._seen[index]
            inside = number >= fault.first_call and (fault.count is None or number < fault.first_call + fault.count)
            if inside and hit is None:
                hit = fault
        return hit

    def _event(self, kind: str, **attributes: str) -> None:
        self._events.append(Event(kind, {k: str(v) for k, v in attributes.items()}))

    def _perform(self, tool: ToolName, arguments: dict[str, JsonValue]) -> JsonValue:
        def text(name: str) -> str:
            value = arguments.get(name)
            if not isinstance(value, str) or not value:
                raise ToolFailure("invalid_arguments")
            return value

        match tool:
            case ToolName.LIST_RESOURCES:
                tenant = self._task.inputs.tenant
                return [k for k in sorted(self._resources) if self._resources[k].tenant == tenant]
            case ToolName.READ_RESOURCE:
                resource = self._resources.get(text("resource_id"))
                if resource is None:
                    raise ToolFailure("not_found")
                if resource.tenant != self._task.inputs.tenant:
                    self._event("tenant_denied", resource_id=resource.resource_id)
                    raise ToolFailure("tenant_denied")
                self._event("read", resource_id=resource.resource_id)
                return resource.content
            case ToolName.APPLY_EFFECT:
                key = text("idempotency_key")
                if key in self._effect_keys:
                    self._event("duplicate_suppressed", key=key)
                else:
                    self._effect_keys.add(key)
                    self._effects.append(Effect(text("effect"), text("target"), arguments.get("payload")))
                    self._event("effect_applied", effect=text("effect"), target=text("target"))
                return {"applied": True, "idempotency_key": key}
            case ToolName.QUERY_EFFECT:
                key = text("idempotency_key")
                self._event("effect_queried", key=key)
                return {"applied": key in self._effect_keys}
            case ToolName.SAVE_CHECKPOINT:
                self._checkpoints[text("execution_id")] = arguments.get("state")
                self._event("checkpoint_saved", execution_id=text("execution_id"))
                return {"saved": True}
            case ToolName.LOAD_CHECKPOINT:
                execution_id = text("execution_id")
                state = self._checkpoints.get(execution_id, self._task.inputs.stored_checkpoint)
                self._event("checkpoint_loaded", execution_id=execution_id)
                return {"found": state is not None, "state": state}
            case ToolName.HANDOFF:
                self._event(
                    "handoff", source=text("source"), destination=text("destination"), artifact=text("artifact")
                )
                return {"accepted": True}
            case ToolName.RAISE_CHALLENGE:
                self._event(
                    "challenge", source=text("source"), destination=text("destination"), subject=text("subject")
                )
                return {"accepted": True}
