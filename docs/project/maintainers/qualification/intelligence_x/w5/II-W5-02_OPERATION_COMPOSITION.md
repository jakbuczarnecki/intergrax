# II-W5-02 Intelligent tool operation composition

Obligation II-OPR-03.11. Base `01ab92b34b`. Phase A candidate: tests written, not run.

## Rules

| Rule | Where | Wired to a host |
|---|---|---|
| Only neighbouring read-only calls run in parallel; a call with side effects runs alone, in the requested order | `tool_loop.execute_planned_tool_calls` | `parallel_batch`, `parallel_semantic_batch` |
| Batch width: `max_parallel_tool_calls`; call count: `max_tool_calls_per_round` | same | same |
| Each operation is one `RuntimeToolInvoker.invoke` with its own budget charge and idempotency key | `tool_loop._invoke_admitted` | batch and chain |
| A chain step may depend only on an earlier step; duplicate `step_id` is refused | `ToolChainSpec` validator | `deterministic_chain` |
| Unknown tool, unknown field, missing required input, undeclared source field: refused before the first step | `tool_chain_mapper.validate_chain` | `deterministic_chain` |
| Chain steps must be in the resolved allow-list, when one exists; chain length is bounded by `max_tool_calls_per_round` | `DeterministicChainPattern.execute` | `deterministic_chain` |
| A value taken from a predecessor is validated against the target input schema when the step is built | `build_chain_step_input` | `deterministic_chain` |

## Decisions

- Refusal (governance, policy, scope, approval pause) propagates unchanged. No call that has not
  started is started afterwards. Read-only calls already running in the same group finish and keep
  their traces. Calls that ran before the refusal are not undone.
- A call that returns a failure (not a refusal) does not stop a batch: batch inputs were fixed
  before the round and do not depend on each other.
- A chain stops at the first unsuccessful step, so a result `rejected` by II-W5-03 never feeds a
  dependent step.
- `not_verified` results do feed dependent steps: most tools declare no result check. The verdict
  stays in the `intergrax.diag.tools.result_verification` trace.
- Chain steps do not use alternative tools: dependants read the declared output of the named tool.
- A propagated value that fails the target schema raises; earlier receipts stay in
  `state.tool_traces`.

## Deadline and budget

No new timer, executor, scheduler or ledger. The chain now charges through
`record_tool_call_and_enforce` like the batch path (before this change it did not). Refusal of new
work after the deadline in `consumption.py` comes with II-W5-07 and is not on this base.

## Phase B

- `tests/unit/runtime/nexus/tools/test_iis_w5_02_operation_composition.py`
- `test_deterministic_chain_pattern.py`, `test_parallel_batch_pattern.py`,
  `test_tool_invocation_pattern.py`, `test_tools_pattern_telemetry.py`,
  `test_declarative_hitl_tool_loop_grant_resolution.py` in the same directory
