Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# II-HW-H - configured delegation policy and stop reconstruction

IIS-W4-02, IIS-W6-08. State: candidate prepared in phase A. Tests are written and not run.

## Done

- W4-02: `McpServerCompositionDeps`, `compose_application_mcp_server`, `build_nexus_mcp_server`,
  `build_production_agent_capability_runtime` and both production process composition functions accept
  `runtime_config`. With one, its execution authority policy is resolved by the canonical resolver and
  given to the catalog and delegated child ports. Without one, `authority_policy=None` is passed, so the
  port keeps its default strict policy. A missing policy plugin fails composition.
- W6-08: `GET <task prefix>/{task_id}/status` adds `stop` for a run that did not complete: recorded
  reason, parent chain (cause first) and limitations, from `reconstruct_stop`. The reader is the canonical
  one over the host's own diagnostic persistence and configured overrides; no new reader or store.
  Without a reader, run identity, readable history, a recorded reason, or with history of another tenant
  the block says `reconstructable: false` and why. A caller of another tenant still gets `not_found` and
  nothing is read. Reading only.
- This path was chosen over `nexus_loop.py`: it is where a host reports a stopped run, it already scopes
  handles by tenant, and `intergrax/runtime` needs no import from `intergrax/applications`.

## Limits

- No shipped host supplies a `runtime_config` to these functions yet: the application `mcp/server.py`
  modules, the production lifecycle modules and `applications/legal_application` are outside this package.
  The MCP host mount takes ready-made deps from its caller.
- A supplied `delegated_subtask_child_execution` port keeps its own policy.
- A host without diagnostic persistence (no document store) reports `reconstructable: false`.
- Since II-HW-J the terminal task event carries the stop reason, so non-progress, impossible, denied,
  budget-exhausted, cancelled, waiting and reconciliation stops are explained when the task records the
  reason or its state alone names it (cancelled, waiting for a human). A reason left behind by a later
  resume, retry, step or completion is not reported.
- The parent event is set for cancellation, rejection, escalation and approval request when the same
  publisher delivered that event. For the other stops no cause event is known and none is invented.
- A failed run takes the reason of its failed nodes' governance outcome (`GovernanceResolution.stop_reason`),
  in the first and in later graph passes. A repaired failure does not count. With several reasons the order
  is awaiting reconciliation (nothing may be repeated), denied (more budget would not help), budget
  exhausted, non-progress, impossible (least specific). The record is read only when the runtime answer
  mapping set `agent_decision`, so a `governance` key in agent output is ignored.
- A resolution that blocks execution and does not pause fails the node even with a valid answer. A
  dependent node does not start. A blocking interrupt pauses instead and reports waiting for a human.
- After a denial or a spent interrupt budget the node retry, the role exchange, the evaluator revise loop
  and the graph run do not repeat the work. A node stopped this way routes no agent messages.
- A mandatory escalation that neither pauses nor denies fails the node and is reported as impossible.
- A later graph pass with no recorded outcome, and a goal refusal, report no reason.
- Waiting for resources has no controlled stop reason and reports none.
- A run that failed with an exception has no run id on its handle and is not reconstructable.
- The status reads synchronously on each request for a stopped run.

## Phase B

- Run `tests/unit/applications/test_iis_hw_h_*.py` and the existing tests of harness task routes and
  wiring, MCP composition and production composition. The MCP cases need `fastmcp`, which is not installed
  in the phase A environment (those modules were compiled, not imported).
- Confirm on a real host that a denied run is reconstructed from its persisted events.
- No test builds the whole capability runtime with a configured policy.
- II-HW-J: run `tests/unit/runtime/human/test_iis_hw_j_stop_events.py`, `test_iis_w6_08_controlled_stop.py`
  and the existing Nexus orchestration tests; confirm on a real run that budget exhaustion and a
  reconciliation wait are reconstructed from persisted events.
- Bundle 11: run `tests/unit/runtime/nexus/execution/test_iis_hw_j_safe_stop_graph.py` with the team
  replacement, evaluator loop and agent message tests of the graph executor.
