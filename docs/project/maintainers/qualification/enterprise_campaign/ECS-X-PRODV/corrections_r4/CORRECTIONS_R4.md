# ECS-X-PRODV-R4: parallel delegated children and pending context-assembly bindings

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27).

## Defect and who fixed it

Two parallel delegated children failed in `intergrax/runtime/llm/model_call_attribution.py` with
`ValueError: Token ... was created in a different Context`: an asyncio task copies the parent's ContextVars,
including `_pending_context_assembly_bind_stack` with the parent's `Token`s, and the child popped them with
`ContextVar.reset(token)`, legal only in the creating Context.

That crash is fixed on development by PR #1769 (AFS-W2-08-P35): `_restore_pending_context_assembly_event_id` sets
`token.old_value` instead of resetting a foreign token. It is the only mechanism kept. This PR was reproduced first
(red on the pre-#1769 module) and then rebased onto #1769; its own owner-field and weakref mechanism was dropped.

## What this PR adds

1. A real wrong result that remained on development: `peek_pending_context_assembly_event_id` returned the pending
   id of ANOTHER execution. A delegated child has its own ExecutionId (same run and attempt as the parent; asserted
   in the real-engine test), but inherits the parent's binding stack and the raw event var. Outside a scope (the
   path `llm_call_recording.py:61` can reach), the child saw the parent's id before its own context assembly, and
   after resetting its own binding the parent's id came back. Rule, on top of the development code and based only on
   `binding.execution_id`: when the stack head belongs to an execution other than the active one, peek returns `""`.
   Same execution (helper `to_thread`, `create_task`, `InferenceExecutor`) is unchanged and still sees its event.
   No owner field, no thread or task identity, no weakref.
2. Tests (`tests/unit/runtime/llm/test_ecs_x_prodv_r4_parallel_children_attribution.py`, 14): lowest level (parent
   plus two `asyncio.gather` children, each in its own execution, sees `""` before and after its own binding), a child
   with another execution identity, real parallel delegated children through `NexusLoop` with the real
   `DefaultNexusContextEngine` (distinct execution ids; nothing inherited visible; distinct own events), same
   execution `to_thread` and `create_task` inside and outside a scope (sees the event, clean exit, parent binding
   intact), `InferenceExecutor` with a fake adapter at the edge (its `to_thread` model call keeps the event), wrong
   order and double reset in one Context still raise, sequential children and nested scopes unchanged.
   Not duplicated from #1769 (`tests/unit/runtime/nexus/test_p35_parallel_context_binding.py`): the clear-in-child
   and parent-state-survives case and the per-node model-call attribution are covered there.

## What the earlier commits of this PR proposed and why it was dropped

Owner field (weakref to thread and task) deciding whether a Context may reset a token, a visibility rule combining
ownership and execution id, dropping inherited bindings in `bind`, and a raise on explicit reset of a foreign binding.
#1769 solves the token problem with one smaller mechanism, so the second one would be duplicate. Tests that asserted
only that mechanism (foreign explicit reset raises, weakref of finished tasks) were removed.

## Runs

- Red (module from `origin/development`, new file): exit 1, 3 failed (parallel tasks inheriting the parent id, real
  parallel children, other-execution child), 11 passed.
- Green: new file exit 0 (14 passed); `test_p35_parallel_context_binding.py` exit 0 (5 passed); the four trace_x P4 files exit 0 (43 passed).

## Limits

- The rule compares execution ids; two Contexts of the same execution share visibility by design.
- With no active execution id peek is unchanged (returns the raw value).
- The stub agents make no model call; LLM_CALL linkage is covered by #1769 and the TRACE-X-P4 tests.
- Not run: broad tiers (CI).
