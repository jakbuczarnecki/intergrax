# ECS-S2-01-RP7 re-pin 7: REPLAY-X rows, COMPAT-X pins - record (2026-12-14)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S2-01).
- Base: first measured at `eb6cc42ef97953ab57c356db8e6dbd34581ef6a6` (AHS-W1-03 #1947), then merged with `development` at `66f8bfc484e4bf03d9fc65fecaad59bd34d1ba7e` (AHS-W2-02 #1959, merge commit, no rebase). The qualification head of the RP7 rows is `66f8bfc48` (it contains both causing changes). Later `development` (#1962 and after) is not chased; those paths are a residual.
- Previous re-pin: `REPIN_6.md` (base `20d1d3815909`). Older records are not edited.
- Produced by the implementer. It is not an independent verification, no PASS or acceptance is claimed and no qualification status changes. The goal tool had no goal id in this session, so `igx_goal test-claim`/`test-record` were not usable; runs are recorded in section 6.

## 1. Method

The rows come from the gate's own functions (`latest_change_commits`, `row_head_freshness_violations`, `rows_missing_for_changed_paths` in `_row_head_freshness.py`), not by hand. At `eb6cc42ef` the gate reported 70 paths (a first set of 70 rows was written). While the work ran, PR #1933 (AFS-W2-08-P53) rowed most of those paths at fresh heads and #1958 (P33) and #1959 (AHS-W2-02) changed more. After the merge the gate was recomputed: with all RP7 rows dropped 11 stale row heads and 2 unrowed paths came back. The 70 rows were replaced by rows for exactly those paths minus the pending one, so 57 of the 70 paths are covered by P53 and were dropped.

## 2. REPLAY-X rows

Module `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp7_prod_delta.py`, head `66f8bfc484e4`, 12 rows, two causing commits:

| Causing commit | Paths |
| --- | --- |
| `904cd7451` ECS-S5-42-P33 #1958 (8) | `agents/persistence/checkpoint_store.py`, `applications/_shared/profile_resolution/activation_store.py`, `applications/_shared/queue_worker_wiring.py`, `queueing/providers/document_store/colocated_worker.py`, `document_store_task_queue.py`, `task_row_lease.py`, `runtime/adaptive/agent_design_search/promotion_bridge.py`, `runtime/nexus/uaep/uaep_executor.py` |
| `66f8bfc48` AHS-W2-02 #1959 (4) | `agent_design_search/experience_strategy.py`, `lab_experience_composition.py`, `strategies.py`, `w2_search.py` |

Every row was written from the diff of the causing commit. The named witness of each row exists and was run once (section 6, `rp7-d2`: 293 passed, 1 failed for an unrelated reason fixed below). The rows do not claim `witness=PASS`. Paths without a witness test: none (no `NO WITNESS TEST` row in this module; the RP7 first set had 14 such rows, all covered by P53 now).

Gate change in scope (additive): `ECS_S2_01_RP7_QUALIFICATION_HEAD` joins the allowed heads in `_prod_delta_disposition.py`. `task_row_lease.py` is an EC-03 accepted path; its RP7 row would have been read as its EC-03-era row (`rp7-d2` red: `witness_not_pass`). The RP7 head was therefore added to `_ADDITIVE_HEADS` in `test_ec03_prod_delta_disposition.py` exactly like the RP5 and RP6 heads (the check itself is unchanged), plus a negative `test_ecs_s2_01_rp7_additive_row_does_not_hide_a_broken_or_missing_ec03_era_row` and a `rp7-head-is-not-authorized-for-a-settled-path` case. No other file lists the RP5/RP6 heads for this role (`git grep`).

Pending sets in `test_roadmap_replay_x_row_head_freshness.py`: `KNOWN_PENDING_RP4_UNROWED_PATHS` empty (P53); `KNOWN_PENDING_RP4_VIOLATIONS` keeps P53's single honest entry `postgresql/adapter.py` (its replay needs psycopg, not installed; I did not run it and did not remove it). Negatives: RP7 negative (dropping the rows returns exactly the 12 paths plus the pending path: 11 stale, 2 unrowed), stale RP7 head on `uaep_executor.py` is reported, RP6 negative literals re-derived with the gate functions at the merged tree (59 stale, 154 unrowed). The other P53 tests are unchanged.

Seeded mutation (ledger): `rp7-m3` removed the whole `uaep_executor.py` entry; `test_real_ledger_matches_the_exact_known_set` failed on `stale_row_head:intergrax/runtime/nexus/uaep/uaep_executor.py`. (`rp7-m1` was an invalid run: the edit left a syntax error, exit 4, import error; it is not evidence.)

## 3. COMPAT-X

Fresh-process measurement, identical at `eb6cc42ef` and at `66f8bfc48`: raw 7612, remainder 7611 (fingerprint `899fde033240addc32087adaad9e67fb804949d41aaa944f7f1e03913b40578a`), surfaces 2102, legacy-projected 2005, exclusions 5510, unclassified 0, `compat.shim` 522 (guard holds), candidate and surface sets identical between the two heads.

Pins moved: `_compat_x_semantic_identity_reconciliation.py` (`PDC_X_P7_REPIN_MEASURED_AT_SHA` = `66f8bfc48`, remainder, fingerprint, raw, surfaces, legacy, exclusions), `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`, `_KNOWN_GROUPS` in `test_compat_x_pdc_x_p7_repin_delta.py`. New candidates (3: `migration.mechanism` in `correlation_query_persistence.py` from #1943; `wire.persistence` in `static_gate.py` and `w2_search.py` from #1945) have a one-by-one classification in the fixture, groups `G-64fba7a67` and `G-c4dd28946`. Exclusion ids moved by line only after reading the statement at both lines: 13 at `eb6cc42ef` (agent_design_search `contracts.py`, `w2_search.py`, `uaep_executor.py`) and 7 more (+1 swapped removed id) at `66f8bfc48` in `uaep_executor.py` and `w2_search.py` (P33 added 30 lines). `test_compat_x_rp4_pin_negatives.py` needed no change; the invoker pins were re-keyed by #1935. Frozen sources: four files byte-identical to `c44eadcab`; `_compat_x_closed_world.py` differs only by `b7b6dce70` (checked by `git diff`).

Seeded mutation (pin): `rp7-m2` raised `ACCEPTED_CURRENT_HEAD_EXCLUSIONS` to 5511; `test_compat_x_pdc_x_p7_repin_delta.py` failed (2 failed, 23 passed): `exclusions 5510 != accepted current-head 5511`. Restored with `git restore`.

## 4. Persisted families (#1931)

`memory.trusted_experience` and `memory.experience_consent` were reported by the persisted R2-final drift check (`family_additions`). `r2_final_accepted_baseline_replay_05549f9.json` got the two family entries (from `current_family_fingerprints()`) and `_REPLAY_ACCEPTED_FAMILY_COUNT` is 31 (was 29); the fallback `r2_final_accepted_baseline.json` (28) is untouched. Legacy obligations (`_compat_x_legacy_obligations.py`, count 16) were not extended: the gates fix the count at 16 and report no obligation additions. Observation for audit: both stores adopt pre-version data in place (`user_version` 0 is read as 1; an unversioned payload is decoded without `schema_version`), which #1931 records at family level as an explicit legacy reader.

## 5. Row 52 (S2-F8-P46-D1)

Row 52 of `AFS_W2_08_P46_PROD_DELTA_ROWS` is `intergrax/applications/_shared/harness_host_runtime.py`. Its text in `_afs_w2_08_p46_prod_delta.py` now names the real witness node `test_strict_product_host_composes_and_exposes_the_durable_security_audit_trail` in `tests/unit/applications/test_harness_task_control_wiring.py` (added by #1923) and states that V2 S2-F8-P46-D1 found the file unpinned before it existed. The witness file path is unchanged.

## 6. Runs (real exit codes, `igx_bounded` logs in `.tmp/session/tasks/`)

| Name | Content | Exit | Result |
| --- | --- | --- | --- |
| rp7-cw | COMPAT-X measurement at `eb6cc42ef` | 0 | counters above |
| rp7-p1 | persisted families | 4 | refused (wrong file names), no test run |
| rp7-p2 | persisted families, before the fix | 1 | 2 failed (family drift, count 31 != 29), fixed |
| rp7-f1 | freshness file at `eb6cc42ef` | 0 | 15 passed (1028 s) |
| rp7-a | one run with too many files | 124 | timeout after 1800 s, superseded by c1-c6 |
| rp7-b | ec04 file | 4 | refused (nonexistent path, wrongly piped), superseded |
| rp7-c1 | deprecation_r5 and related | 1 | 51 passed, 1 failed: `test_r5_p0_closed_world_gate_passes_on_current_head` (expected red) |
| rp7-c2, c3, c4, c6 | COMPAT-X files | 0 | 168, 58, 47, 167 passed |
| rp7-c5 | ec04 and related | 1 | 79 passed, 1 failed: `test_ecs_s2_01_gate_passes_on_the_unseeded_tree` (expected red) |
| rp7-d1 | freshness file at the merged head with the RP7 rows | 0 | 15 passed (1151 s) |
| rp7-d2 | pin files, persisted, EC-03 file, 7 witness files | 1 | 293 passed, 1 failed (EC-03 era row, fixed in the commit `9f08e2c59`) |
| rp7-m2 | pin mutation | 1 | valid negative (section 3): 2 failed, 23 passed |
| rp7-m1 | ledger mutation | 4 | INVALID (syntax error), not evidence |
| rp7-m3 | ledger mutation | 1 | valid negative (section 2) |
| rp7-e1 | EC-03 file, pdc_x_p7_repin_delta, rp4_pin_negatives on the committed content `9f08e2c59` | 0 | 128 passed (208 s) |
| rp7-e2 | freshness file on the committed content `9f08e2c59` | 0 | 15 passed (1241 s) |

The c-runs were made at `eb6cc42ef`. The merge moved only: freshness, ledger rows, `uaep_executor.py`/`w2_search.py` exclusion lines. Groups c1-c6 (shim, persisted, event, trace) consume the candidate and surface sets and counters, which are identical at both heads (section 3), so they were not repeated; `rp7-d2` re-ran the pin, persisted-family and EC-03 files at the merged head.

## 7. Remaining reds and residual

- `test_ecs_s2_01_gate_passes_on_the_unseeded_tree` and `test_r5_p0_closed_world_gate_passes_on_current_head`: reserved Operator decision (`s2-01-compat-delta-20-members`). The 10 unexpected added shim paths measured at `66f8bfc48` are the same 10 as in `REPIN_6.md` section 3 (7 agent_design_search files, `root_execution_port.py`, `execution_usage_records.py`, `bundleless_policy_decisions.py`); nothing new. `COMPAT_EXACT_DELTA.json` and the gates are untouched.
- `postgresql/adapter.py`: P53's pending entry kept (replay needs psycopg).
- Residual for RP8 (not rowed, not re-measured): product changes merged to `development` after `66f8bfc48`: #1961 (AHS-W4-01), #1962 (P34), #1963 (AHS-W2-03), #1965 (AHS-W2-04), #1970 (P35), #1964 and the docs-only #1960, #1968, #1969. `git diff --name-only 66f8bfc48 origin/development -- intergrax agents applications` lists 28 paths: `contracts/{execution_intake,frozen_exception,idempotency_store}.py`, `distributed/providers/redis_idempotency_store.py`, `queueing/providers/document_store/colocated_worker.py`, `queueing/worker/{execution,ledger_claim_heartbeat}.py`, `rag/retrieval/retrieval_errors.py`, `runtime/adaptive/agent_design_search/{composition,events,experience_record,experiment_bridge,hooks,stage_lifecycle,static_gate,trials,w2_search,w2_store}.py`, `runtime/execution/suspended_operation/pause_required.py`, `runtime/nexus/errors/{declarative_policy_violation_error,output_validation_error,tool_scope_violation_error}.py`, `runtime/nexus/tools/{agent_governance_approval_pause_bridge,declarative_policy_hitl_bridge,mse_governed_continuation_hitl_bridge}.py`, `runtime/sandbox/isolation_errors.py`, `runtime/tools/{in_memory,sqlite}_idempotency_store.py`. COMPAT-X line pins in `uaep_executor.py`/`w2_search.py` may move again with them.
