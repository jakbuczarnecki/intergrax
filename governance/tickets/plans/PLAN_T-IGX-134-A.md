# PLAN T-IGX-134-A - Durable replay stores and fail-closed post-run governance in NexusLoop

## 1. Problem

`ReplayService` needs a `RunRecordStore` and a `ReplayArtifactStore`; only the contracts exist.
A host-built `NexusLoop` receives no governance service, so post-run governance never executes,
and no run record is written before it could evaluate.

## 2. Change

- `intergrax/runtime/replay/sqlite_replay_stores.py` (stdlib `sqlite3`): `SQLiteRunRecordStore`
  and `SQLiteReplayArtifactStore` implement the existing contracts and add a `save` method.
  Constructor takes an explicit database path and a non-empty tenant id; no default or in-memory
  path. A call for another tenant, an unknown run record, an unreadable row and use after
  `close()` raise.
- `intergrax/runtime/governance/post_run_governance_binding.py`: frozen `PostRunGovernanceBinding`
  holding a post-run governance service and a run record writer, both required.
- `NexusLoop` takes an optional `post_run_governance_binding`. At the existing post-run point
  (after trace finalization) it saves the run record, then invokes governance. A failure of the
  write or of the evaluation, including a BLOCK verdict raised by `BlockingPolicyAction`,
  propagates and fails the run. Supplying both the binding and `governance_service` is rejected.
- Pass the binding through `host_orchestration_loop_init_spec.py`,
  `host_orchestration_environment_spec_builder.py`,
  `environment_orchestration_materialization.py` and
  `intergrax/applications/_shared/harness_host_runtime.py`. Default `None` keeps current behaviour.
- Classify the new durable module in
  `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py` as
  `outside_state_x`, `canonical_truth=False`, owner stage `PLATFORM-EXTENSION`.

## 3. Tests (RED to GREEN)

- `tests/unit/runtime/replay/test_sqlite_replay_stores.py`: readback after reopen, foreign tenant,
  unknown run, closed store, in-memory path rejected.
- `tests/unit/runtime/nexus/test_nexus_loop_post_run_governance_binding.py`: a host-materialized
  loop invokes governance post-run; a BLOCK verdict changes the run outcome; the run record is
  readable from the durable store before evaluation; a failing store write fails the run and
  governance is not invoked.
- STATE-X closed-world gate `tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py`.

## 4. Known limits

- UAEP post-run governance stays unarmed: the binding is not passed to `AgentEngine`/UAEP, whose
  call precedes trace finalization.
- Persisted traces yield no replay steps.
- `ExecutionPolicyConfig()` sets no thresholds.
- The terminal runtime event is published before the post-run verdict.
- The loop writes no artifact metadata; the artifact store serves an empty list for a run.

## 5. Out of scope

Host composition (T-IGX-120-B), retention, schema migration, new dependencies. `intergrax/`
imports nothing from `agents/` or `applications/` at repository root.
