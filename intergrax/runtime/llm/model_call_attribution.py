# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Request-scoped model-call attribution for runtime LLM_CALL evidence (TRACE-X-P4)."""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass

from intergrax.contracts.execution_identity import (
    EventId,
    ExecutionId,
    peek_active_execution_id,
    require_active_execution_id,
    validate_event_id,
)
from intergrax.llm.messages import ChatMessage, compute_model_facing_messages_hash
from intergrax.runtime.context_lifecycle.contracts import ModelCallExecutionScope

_model_call_scope: ContextVar[ModelCallExecutionScope] = ContextVar(
    "intergrax_model_call_execution_scope",
    default=ModelCallExecutionScope.PRIMARY_MODEL_CALL,
)
_pending_model_input_hash: ContextVar[str] = ContextVar(
    "intergrax_pending_model_input_messages_hash",
    default="",
)
_attribution_node_id: ContextVar[str] = ContextVar("intergrax_model_call_node_id", default="")
_attribution_agent_id: ContextVar[str] = ContextVar("intergrax_model_call_agent_id", default="")
_attribution_step_id: ContextVar[str] = ContextVar("intergrax_model_call_step_id", default="")
_attribution_label: ContextVar[str] = ContextVar("intergrax_model_call_label", default="")
_pending_context_assembly_event_id: ContextVar[str] = ContextVar(
    "intergrax_pending_context_assembly_event_id",
    default="",
)


@dataclass(frozen=True, slots=True)
class PendingContextAssemblyBinding:
    """Token-scoped pending CONTEXT_ASSEMBLED → model-call relation (TRACE-X-P4-R2/R3)."""

    event_id: str
    execution_id: ExecutionId
    token: Token[str]
    owner: object = None


_pending_context_assembly_bind_stack: ContextVar[tuple[PendingContextAssemblyBinding, ...]] = ContextVar(
    "intergrax_pending_context_assembly_bind_stack",
    default=(),
)
_model_call_attribution_scope_depth: ContextVar[int] = ContextVar(
    "intergrax_model_call_attribution_scope_depth",
    default=0,
)


def get_model_call_execution_scope() -> ModelCallExecutionScope:
    return _model_call_scope.get()


def peek_pending_model_input_messages_hash() -> str:
    return _pending_model_input_hash.get()


def set_pending_model_input_messages_hash(messages_hash: str) -> None:
    _pending_model_input_hash.set((messages_hash or "").strip())


def bind_model_input_messages(messages: Sequence[ChatMessage]) -> None:
    set_pending_model_input_messages_hash(compute_model_facing_messages_hash(messages))


def clear_pending_model_input_messages_hash() -> None:
    _pending_model_input_hash.set("")


def _current_binding_owner() -> tuple[weakref.ReferenceType[threading.Thread], weakref.ReferenceType[object] | None]:
    """Non-owning identity of the running Context: its thread and asyncio task (ECS-X-PRODV-R4)."""
    try:
        task: object | None = asyncio.current_task()
    except RuntimeError:
        task = None
    return (weakref.ref(threading.current_thread()), None if task is None else weakref.ref(task))


def _owns_binding(binding: PendingContextAssemblyBinding) -> bool:
    """May this Context reset ``binding.token``? Only where the token was created (same thread and task object)."""
    owner = binding.owner
    if not isinstance(owner, tuple):
        return False
    thread_ref, task_ref = owner
    if thread_ref() is not threading.current_thread():
        return False
    try:
        current_task: object | None = asyncio.current_task()
    except RuntimeError:
        current_task = None
    if task_ref is None:
        return current_task is None
    return current_task is not None and task_ref() is current_task


def _binding_visible(binding: PendingContextAssemblyBinding) -> bool:
    """Is the binding's pending event id this Context's to see? Same execution identity, or created here."""
    if _owns_binding(binding):
        return True
    active = peek_active_execution_id()
    return active is not None and binding.execution_id == active


def _sync_event_var_to_stack(stack: tuple[PendingContextAssemblyBinding, ...]) -> None:
    _pending_context_assembly_event_id.set(stack[-1].event_id if stack else "")


def _discard_stale_pending_context_bindings_for_execution(execution_id: ExecutionId) -> None:
    while True:
        stack = _pending_context_assembly_bind_stack.get()
        if not stack:
            return
        if stack[-1].execution_id == execution_id:
            return
        _pop_context_assembly_bind_stack_to_depth(len(stack) - 1)


def _pop_context_assembly_bind_stack_to_depth(depth: int) -> None:
    stack = _pending_context_assembly_bind_stack.get()
    while len(stack) > depth:
        binding = stack[-1]
        stack = stack[:-1]
        if _owns_binding(binding):
            _pending_context_assembly_event_id.reset(binding.token)
        else:
            # Inherited from another Context (task or thread copy): its Token cannot be reset here. Discard it
            # in this Context only; the creating Context keeps its own binding untouched.
            _sync_event_var_to_stack(stack)
        _pending_context_assembly_bind_stack.set(stack)


def _drop_invisible_inherited_bindings() -> None:
    """Drop inherited bindings of another execution (parent, sibling) without touching foreign tokens."""
    stack = _pending_context_assembly_bind_stack.get()
    kept = tuple(binding for binding in stack if _binding_visible(binding))
    if len(kept) == len(stack):
        return
    _pending_context_assembly_bind_stack.set(kept)
    _sync_event_var_to_stack(kept)


def bind_pending_context_assembly_event_id(event_id: EventId | str) -> PendingContextAssemblyBinding:
    resolved = str(validate_event_id(event_id))
    origin_execution_id = require_active_execution_id()
    _drop_invisible_inherited_bindings()
    if _model_call_attribution_scope_depth.get() == 0 and _pending_context_assembly_bind_stack.get():
        _pop_context_assembly_bind_stack_to_depth(0)
    token = _pending_context_assembly_event_id.set(resolved)
    binding = PendingContextAssemblyBinding(
        event_id=resolved,
        execution_id=origin_execution_id,
        token=token,
        owner=_current_binding_owner(),
    )
    _pending_context_assembly_bind_stack.set(_pending_context_assembly_bind_stack.get() + (binding,))
    return binding


def reset_pending_context_assembly_event_id(binding: PendingContextAssemblyBinding) -> None:
    stack = _pending_context_assembly_bind_stack.get()
    if not stack or stack[-1] is not binding or not _owns_binding(binding):
        raise ValueError("pending context assembly binding is not the active stack head")
    _pending_context_assembly_event_id.reset(binding.token)
    _pending_context_assembly_bind_stack.set(stack[:-1])


def peek_pending_context_assembly_event_id() -> str:
    stack = _pending_context_assembly_bind_stack.get()
    if stack:
        head = stack[-1]
        if not _binding_visible(head):
            # Another execution's binding (parent or sibling): never consumable as this execution's own.
            return ""
        return head.event_id
    return _pending_context_assembly_event_id.get()


def clear_pending_context_assembly_event_id() -> None:
    _pop_context_assembly_bind_stack_to_depth(0)


@dataclass(frozen=True, slots=True)
class ModelCallAttributionOverlay:
    execution_scope: ModelCallExecutionScope | None = None
    node_id: str | None = None
    agent_id: str | None = None
    step_id: str | None = None
    label: str | None = None


@contextmanager
def model_call_attribution_scope(
    overlay: ModelCallAttributionOverlay | None = None,
    *,
    execution_scope: ModelCallExecutionScope | None = None,
    messages: Sequence[ChatMessage] | None = None,
) -> Iterator[None]:
    previous_scope = get_model_call_execution_scope()
    previous_hash = peek_pending_model_input_messages_hash()
    previous_node = _attribution_node_id.get()
    previous_agent = _attribution_agent_id.get()
    previous_step = _attribution_step_id.get()
    previous_label = _attribution_label.get()
    parent_scope_depth = _model_call_attribution_scope_depth.get()
    if parent_scope_depth == 0:
        active_execution_id = peek_active_execution_id()
        if active_execution_id is not None:
            _discard_stale_pending_context_bindings_for_execution(active_execution_id)
        elif peek_pending_context_assembly_event_id():
            clear_pending_context_assembly_event_id()
    stack_len_at_entry = len(_pending_context_assembly_bind_stack.get())
    if parent_scope_depth == 0 and peek_pending_context_assembly_event_id():
        context_bind_floor_at_entry = max(0, stack_len_at_entry - 1)
    else:
        context_bind_floor_at_entry = stack_len_at_entry
    scope_depth_token = _model_call_attribution_scope_depth.set(parent_scope_depth + 1)

    resolved_scope = execution_scope
    if overlay is not None and overlay.execution_scope is not None:
        resolved_scope = overlay.execution_scope
    if resolved_scope is not None:
        _model_call_scope.set(resolved_scope)

    if messages is not None:
        bind_model_input_messages(messages)

    if overlay is not None:
        if overlay.node_id is not None:
            _attribution_node_id.set(overlay.node_id)
        if overlay.agent_id is not None:
            _attribution_agent_id.set(overlay.agent_id)
        if overlay.step_id is not None:
            _attribution_step_id.set(overlay.step_id)
        if overlay.label is not None:
            _attribution_label.set(overlay.label)

    try:
        yield
    finally:
        _pop_context_assembly_bind_stack_to_depth(context_bind_floor_at_entry)
        _model_call_attribution_scope_depth.reset(scope_depth_token)
        _model_call_scope.set(previous_scope)
        set_pending_model_input_messages_hash(previous_hash)
        _attribution_node_id.set(previous_node)
        _attribution_agent_id.set(previous_agent)
        _attribution_step_id.set(previous_step)
        _attribution_label.set(previous_label)


def peek_model_call_attribution_ids() -> tuple[str, str, str, str]:
    return (
        _attribution_node_id.get(),
        _attribution_agent_id.get(),
        _attribution_step_id.get(),
        _attribution_label.get(),
    )


__all__ = [
    "ModelCallAttributionOverlay",
    "PendingContextAssemblyBinding",
    "bind_model_input_messages",
    "bind_pending_context_assembly_event_id",
    "clear_pending_context_assembly_event_id",
    "clear_pending_model_input_messages_hash",
    "get_model_call_execution_scope",
    "model_call_attribution_scope",
    "peek_model_call_attribution_ids",
    "peek_pending_context_assembly_event_id",
    "peek_pending_model_input_messages_hash",
    "reset_pending_context_assembly_event_id",
    "set_pending_model_input_messages_hash",
]
