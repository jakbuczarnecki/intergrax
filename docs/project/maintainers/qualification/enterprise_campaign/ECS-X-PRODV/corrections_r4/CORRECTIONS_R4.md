# ECS-X-PRODV-R4: parallel delegated children and pending context-assembly bindings

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27).

## Cause (confirmed by reproduction)

`intergrax/runtime/llm/model_call_attribution.py` keeps pending CONTEXT_ASSEMBLED bindings in the ContextVar
`_pending_context_assembly_bind_stack`; each `PendingContextAssemblyBinding` holds the `Token` from
`_pending_context_assembly_event_id.set(...)`. An asyncio task runs in a copy of its creator's Context, so a child
task sees the parent's stack and tokens. `bind_pending_context_assembly_event_id`,
`clear_pending_context_assembly_event_id`, `_discard_stale_pending_context_bindings_for_execution` and the exit of
`model_call_attribution_scope` pop inherited bindings with `ContextVar.reset(token)`, legal only in the creating
Context: `ValueError: Token ... was created in a different Context` (old line 95). Besides the crash, a child saw
the parent's pending event id through `peek_pending_context_assembly_event_id` and could attribute a model call to it.

Other ContextVars in the module (`_model_call_scope`, hash, node/agent/step/label, scope depth): their tokens or
restores are created and used inside one `model_call_attribution_scope` frame of one task, so they are not affected.

## Fix

Only `model_call_attribution.py`. A binding records its owner (thread id and current asyncio task).

- Popping a binding the running Context does not own discards it in that Context only (stack entry removed, event
  var set to `""`); no foreign token is reset, and the creating Context keeps its binding.
- `bind_pending_context_assembly_event_id` first drops inherited bindings, so a child starts from an empty own stack.
- `peek_pending_context_assembly_event_id` returns `""` while the stack head is foreign, so a child never sees or
  consumes the parent's or a sibling's pending id, also after its own binding is reset.
- `reset_pending_context_assembly_event_id` raises the existing "not the active stack head" `ValueError` for a
  foreign binding. No `ValueError` is swallowed; same-Context behaviour and the strict head check are unchanged.

## Runs

Test file: `tests/unit/runtime/llm/test_ecs_x_prodv_r4_parallel_children_attribution.py` (10 tests: parent plus two
`asyncio.gather` tasks, child clear and scope exit, wrong-order and double reset, sequential children, nested
scopes, and real parallel delegated children through `NexusLoop` with the real `DefaultNexusContextEngine`;
the only test double is the stub agents and the fake LLM adapter at the edge).

- Red (product file reverted to development): 6 failed, 4 passed. The failures are the `different Context`
  `ValueError` (5, including the real engine run) and the child-reset case.
- Green (with the fix): 10 passed. Together with `tests/qualification/trace_x/test_trace_x_p4_model_context_attribution.py`,
  `test_trace_x_p4_r2_lifecycle.py`, `test_trace_x_p4_r3_abandoned_context.py`, `test_trace_x_p4_r2_qualification_gates.py`:
  53 passed, exit 0.

## Limits

- Ownership is task identity: a binding made in one `contextvars.Context.run` of the same task and thread is treated
  as owned by the whole task. Tasks and threads are the supported boundary.
- Each sibling's own assembly event is observed through the pending id after the real engine call; the stub agents
  make no model call, so the LLM_CALL linkage itself is covered by the existing TRACE-X-P4 tests only.
- Not run: broad tiers (CI).
