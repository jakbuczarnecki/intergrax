# Signing commission and signer outcome - T-IGX-120-A and T-IGX-120-B

**Outcome: both tickets REFUSED. No `Approved:` line was written. Both stay `plan_pending`.**
No G6, IIAC or FRZ verdict is claimed.

## 1. Commission (transcription, IIAC Amendment 01 section 1.2)

The Operator's words, typed in Polish in the chat of the S1 implementer session on 2026-12-05.
The signer received them through the commissioning brief and did not read that chat itself.

- Question of that session: "Czy zlecasz nową, dedykowaną sesję signera do podpisania T-IGX-120-A i 120-B?"
  (Do you commission a new, dedicated signer session to sign T-IGX-120-A and 120-B?)
- Operator answer: "Zlecam signera" (I commission the signer)

| Field | Value |
|-------|-------|
| Scope | signature of `T-IGX-120-A` and `T-IGX-120-B` plan digests |
| Expires | none stated |
| Designated session | the dedicated signer session working on branch `sign-t-igx-120` |
| R-2 / R-3 statement | new session, dedicated to this signing task, not a continuation, not the implementer of either ticket (`process_enforced`) |

## 2. Subjects checked

Read on `origin/development` at `938d71c6699650856ff75f0e1e940e2ec4b38a63`.

| Ticket | Plan digest (recomputed, matches ticket and brief) |
|--------|----------------------------------------------------|
| `T-IGX-120-A` | `721ef044a4359c8c224ade3c7831a8293f7a6ad5eeb1bee30e22b9877af2353d` |
| `T-IGX-120-B` | `10eb739f5e2fd373e8f4896f88e15c80fc76a70a8f7534a1c66b6ef8e169ed3c` |

## 3. T-IGX-120-A - REFUSED (incomplete write set)

The design is acceptable: Tier-0/1 boundaries hold, stdlib `sqlite3` only, explicit path and tenant,
no in-memory fallback, fail-closed on bad limit, closed store and unreadable rows.

Blocking defect: the planned file `intergrax/runtime/governance/sqlite_execution_metrics_store.py`
is a new durable-state candidate for the STATE-X closed-world gate
(`tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py`). It needs an explicit entry in
`tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py`, which is outside the write set.
Witness: `assert_all_discovered_candidates_explicitly_classified()` passes on the base; with a one-line
placeholder at the planned path it fails with
`unclassified durable mechanisms: ['path:intergrax/runtime/governance/sqlite_execution_metrics_store.py']`.

To make it signable: add the classification file to the plan and write set, state the intended
classification, list the STATE-X test in the test contract, and record the new digest.

## 4. T-IGX-120-B - REFUSED (unspecified authorities and tenant binding)

1. `ReplayService` needs `ReplayEngine(run_store, trace_store, artifact_store)`
   (`intergrax/runtime/replay/replay_engine.py`). A trace adapter exists (`PersistedRunTraceEventStore`).
   A search of `intergrax/`, `applications/` and `agents/` found no production `RunRecordStore` and no
   production `ReplayArtifactStore`; implementations found are test fakes. The plan names only
   "a durable run trace store" and names no source or module for the other two. Filling them during
   implementation would be unplanned architecture, or the synthetic authority the plan itself excludes.
2. The 120-A store is bound to one tenant and `ExecutionMetricsStore` calls carry no tenant, while
   `GovernanceService.evaluate` takes a tenant per call. The plan passes one composed service through the
   host injection and does not say which tenant the store is bound to or how a different request tenant
   fails closed. As written, one tenant's history could be recorded and evaluated under another.
3. Dependency, not yet met: `T-IGX-119-A` (commit `804be7809`) is not on `origin/development`
   (rechecked at `8cc514cbb66a83b5c314ad9f2a201ccc1816f747`).

To make it signable: name the run-record and artifact authorities (with their paths in the write set, or a
prerequisite ticket), define tenant binding and the mismatch behaviour with a test, and record the new digest.

The values `ExecutionPolicyConfig()`, `history_window` 20 and the three policy actions were not a
ground for refusal; note that `ExecutionPolicyConfig()` sets no thresholds.
