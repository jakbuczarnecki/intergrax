# ECS-S5-42 FIXU: acquire registry leak and unbounded audit sink

This record sets no qualification status, no finding disposition and no `PASS`.

Source: sections C1 and C2 of the ECS-S5-34 WL-7 growth diagnosis. Start commit `8aa7a186d02c0af3630becbf86b6e496a07ebd00`.

## C1: finished acquire futures stayed registered

Wrong: `_acquire_registered` stored the future after `run_coroutine_threadsafe`. A coroutine that had already ended had removed its entry before the store, so the entry stayed until the boundary was discarded.

Changed: the future is stored only while the sequence is still in `_in_flight_acquire_handoffs`, checked under the same `_registry_lock`.

Shutdown in that window: the caller sees the closed lifecycle under the same lock and aborts with the future it holds, not with the dictionary entry. A snapshot taken by `begin_shutdown` finds no entry for an ended coroutine and only marks the handoff abandoned; the caller then releases. Release scheduling is still claimed once per handoff.

Same pattern elsewhere in the file: not found. `_pending_acquire_futures` is added and discarded by the caller thread only. `_pending_acquire_terminals` is raised before the done callback is attached. Release futures are added to `_pending_async_release_futures`, and stored on the attempt record, before the callback that removes them is attached.

## C2: unbounded in-memory audit sink

Changed:

- `build_agent_runtime_governance_boundary` and `apply_agent_runtime_governance_to_config` take an optional `audit_sink` (`GovernanceAuditSinkPort`).
- `InMemoryGovernanceAuditSink` keeps at most `capacity` events (default 10000), drops the oldest, counts them in `dropped_event_count` and logs one warning at the first drop, with the capacity only. `record` and `events` take a lock.

No host was switched to the durable sink.

### Readers

`InMemoryGovernanceAuditReadAdapter` is the only product reader of `.events`. `GovernanceAuditReadPort` returns a plain tuple, so it cannot say that events were dropped, and `GovernanceAuditInspectionAdapter` does not report `PARTIAL` for that reason. The port was not widened.

### Shipped hosts on the in-memory default

The boundary is built only on a fail-closed posture (`PRODUCT` profile or `STRICT` mode) with catalog tools enabled, or by the config bridge in `STRICT` mode. No shipped host passes a sink.

| Host (`applications/`) | Uses the default today | Document store at the composition point |
|---|---|---|
| attestation_demo | only if run `STRICT` (lab profile) | yes; a reference in-memory store unless one is injected |
| dispute_sim_application | yes (product profile) | optional argument, may be absent |
| governed_contractor_application | yes (product profile) | optional argument or process composition, may be absent |
| intergrax_assistant_application | only if run `STRICT` (lab profile) | none passed |
| lab_application | only if run `STRICT` (strict harness setting) | none passed |
| legal_application | yes (product profile) | optional; bound from durable persistence when there is one |
| local_workspace_application | yes (product profile) | yes, always resolved |
| poc_template_application | only if run `STRICT` (lab profile) | none passed |
| research_application | yes (product profile) | yes, from the process composition or the reference production persistence |

The table comes from reading the code; no host was started.

The harness host path builds the boundary in `build_declarative_invoker_for_application_host` (`declarative_tool_wiring.py`), which has no sink argument; the same holds for the UCA-6C composition and `runtime/execution/lab_reference_agent_runtime.py` (frozen). Switching a host needs that pass-through first, plus the retention and store-outage decision.

## Tests

- Red on the unchanged code: 9 of 9 new tests failed (3 for C1, 6 for C2). In the shutdown test the permit was already released once; it failed on the entry that stayed.
- Green after the change: changed modules and their direct tests, 97 passed.
- Unit test files that name a changed symbol: the 36 not already run above, 411 passed, 1 skipped.
- Existing tests changed: none.

New files: `tests/unit/runtime/resilience/test_dependency_attempt_boundary_acquire_registry.py`, `tests/unit/runtime/agent_governance/test_governance_audit_sink_capacity.py`.

## Limits

- The sink built by the factory is not exposed by the boundary, so for the default only the warning tells a host that events are gone.
- The default audit trail is still lost at restart, and now also beyond the capacity.
- Memory and handle growth were not measured again; no soak was run.
