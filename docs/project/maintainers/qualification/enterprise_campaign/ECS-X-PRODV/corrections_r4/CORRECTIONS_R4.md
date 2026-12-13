# ECS-X-PRODV-R4: parallel delegated children and pending context-assembly bindings

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27).

## Cause (confirmed by reproduction)

`intergrax/runtime/llm/model_call_attribution.py` keeps pending CONTEXT_ASSEMBLED bindings in the ContextVar
`_pending_context_assembly_bind_stack`; each `PendingContextAssemblyBinding` holds the `Token` from
`_pending_context_assembly_event_id.set(...)`. An asyncio task (and `asyncio.to_thread`) runs in a copy of its
creator's Context, so it sees the creator's stack and tokens. `bind_pending_context_assembly_event_id`,
`clear_pending_context_assembly_event_id`, `_discard_stale_pending_context_bindings_for_execution` and the exit of
`model_call_attribution_scope` pop inherited bindings with `ContextVar.reset(token)`, legal only in the creating
Context: `ValueError: Token ... was created in a different Context`. Besides the crash, a delegated child saw the
parent's pending event id and could attribute a model call to it.

Other ContextVars in the module (`_model_call_scope`, hash, node/agent/step/label, scope depth): their tokens or
restores are created and used inside one `model_call_attribution_scope` frame of one task, so they are not affected.

## Two separate questions

1. May this Context reset the token? Only where it was created. A binding records a non-owning owner
   (`weakref` to the creating thread object and to the creating asyncio task, or `None` task). `_owns_binding`
   compares objects, never ids, so a reused thread or task id cannot be "owned", and a finished task is not kept
   alive by the frozen record (test `test_a_binding_holds_no_strong_reference_to_its_task`).
2. Is the pending event id this execution's to see? That is execution identity (`binding.execution_id`).
   `_binding_visible`: created here, or `binding.execution_id == peek_active_execution_id()`.

Which execution id a delegated parallel child has (established with the real `NexusLoop` and engine, asserted in
`test_real_parallel_delegated_children_with_the_real_context_engine`): each child has its OWN ExecutionId, distinct
from the parent and from its sibling; run id and attempt id are the same for all three. So the execution id alone
separates parent and siblings; no further identity (node id, attempt) is needed or used.

## Fix (only `model_call_attribution.py`)

- `peek_pending_context_assembly_event_id`: head binding visible (rule 2) returns its event id, otherwise `""`.
- Scope entry: unchanged logic (discard stale bindings of another execution); popping a binding the Context does
  not own discards it in that Context only and re-syncs the event var to the new head, never resetting a foreign
  token and never raising. Scope exit uses the same pop.
- `bind_pending_context_assembly_event_id` first drops inherited bindings of another execution (not visible).
- `reset_pending_context_assembly_event_id` on a binding not owned raises the existing "not the active stack head"
  error (strict head check kept). No `ValueError` is swallowed.

## Behaviour on development for the same execution (helper thread or task)

Measured with the new tests against the development version of the module:

- Parent bound inside a `model_call_attribution_scope`, helper via `to_thread` or `create_task` enters a scope:
  sees the event id, exits without error (same as now).
- Parent bound outside any scope (depth 0), helper enters a scope: sees the event id, but the scope EXIT raised
  `ValueError: Token ... was created in a different Context`. Now it sees the same id and exits cleanly.
- `InferenceExecutor.execute` (`asyncio.to_thread(_invoke)`): the adapter sees the execution's event id on
  development and now; the test guards it (it fails against the first version of this PR, which hid the id).

So for the same execution the visible value is unchanged; the only change is that the exit no longer raises.
Parent and sibling executions: value changed from "the parent's id" to `""`, and the crash is gone.

## Runs

Test file `tests/unit/runtime/llm/test_ecs_x_prodv_r4_parallel_children_attribution.py` (17 tests): parent plus two
`asyncio.gather` children, clear, scope exit, wrong-order and double reset, sequential children, nested scopes,
`to_thread` and `create_task` in the same execution (inside and outside a scope), a child with another execution
identity, weak owner reference, `InferenceExecutor` with a fake adapter at the edge, and real parallel delegated
children through `NexusLoop` with the real `DefaultNexusContextEngine`.

- Red (module from `origin/development`): exit 1, 9 failed, 8 passed.
- Green: new file exit 0 (17 passed); `tests/qualification/trace_x/test_trace_x_p4_model_context_attribution.py`,
  `test_trace_x_p4_r2_lifecycle.py`, `test_trace_x_p4_r3_abandoned_context.py`,
  `test_trace_x_p4_r2_qualification_gates.py`: exit 0 (43 passed); `tests/qualification/governance/strategy/`
  `test_gr10_r4_*`, `test_gr10_r5_*`, `test_gr10_r6_*` inference files: exit 0 (24 passed). No unit test of
  `inference.py` exists under `tests/unit`; these are the existing tests that reference `InferenceExecutor`.

## Limits

- Owner identity is thread plus task; a `contextvars.Context.run` inside one task and thread counts as the same owner.
- A same-execution binding made in a parent and popped in a helper is discarded in the helper's Context copy only.
- The stub agents make no model call, so the LLM_CALL linkage itself is covered by the existing TRACE-X-P4 tests.
- Not run: broad tiers (CI).
