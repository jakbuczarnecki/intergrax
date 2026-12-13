# ECS-S5-34-V: independent verification of DIST-SCALE-X fixes, native evidence and the TOOL-LIFE-X cancel delta

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 only.

## Reviewer identity

The reviewer is an AI session, not a person and not an external organisation. It is the `igx-implementer` sub-agent, model Sonnet 5.5 (`claude-sonnet-5-5`), running in the worktree `agent-a2d5cd236906572d7` on branch `ecs-s5-34-v`. It wrote none of the work under review and changed none of it. Whether an AI session counts as "independent" is an Operator decision (blocker B1/B2 of `EVIDENCE_CURRENCY_RECORD.md`); this record does not decide it.

Reviewed revision: `1fd30668fcd951c5e1f00094c9817dd16ac4d8e9` (`development` at the start of the review). This record sets no qualification status and decides neither EQOA-A2-001 nor EQOA-A2-002.

Short paths: D = `docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-34`, T = `tests/qualification/dist_scale_x`.

## Method and runs

Judged from code, tests and raw logs, not from the records' claims. Only the five allowed test files were run. No Docker, no vendor, no secret.

| Run | Exit | Result |
|---|---|---|
| `test_dist_scale_x_review_defects.py` (baseline) | 0 | 33 passed |
| `test_dist_scale_x_wl07_followup_defects.py` (baseline) | 0 | 44 passed |
| `test_dist_scale_x_l2_evidence_contract_gates.py` + `test_dist_scale_x_l1_catalog_integrity.py` (one invocation) | 0 | 28 passed |
| `test_postgresql_bounded_fetch.py` (`uv run --extra integrations-postgresql`) | 0 | 29 passed |
| 12 single-test mutation runs (table below) | 1 each, one survivor with 0 | see below |
| token-leak probe (`.tmp/`, not committed) | 0 | no leaked token on 5 exception paths |
| `sha256sum -c` on both evidence directories | 0 | all OK |
| `load_and_validate_manifest_file` on 13 + 10 manifests | 0 | 0 violations |

All mutations were restored with `git restore`; `git status --short` showed only this file before the commit.

## Part 1: F1-F15 of `INDEPENDENT_REVIEW_DIST_SCALE_X.md`

States: RESOLVED / CODE-ONLY (resolved in code, not physically proven: the missing run is named) / PARTLY / NOT RESOLVED.

| F | State | Basis (file:line) and what is missing |
|---|---|---|
| F1 | RESOLVED in code; locked-profile manifests never produced | `T/_p6_support.py:63` binds `environment_definition=P6_ENV_DEFINITION`; `T/evidence_manifest.py:190-300` validates and `write_manifest` (`:282`) refuses invalid manifests. M1 bites. No P6/WL-5/P1 record exists at the locked profile; that needs Docker `postgresql:16.6` + `rabbitmq:3.13`, Operator-frozen. |
| F2 | CODE-ONLY | `T/wl07_profile.py` `profile_violations` (workers, concurrency, hot-key, mix +-3%, tenants, intervals, WL-6 effect). M2a, M2b bite. Needs a run with RabbitMQ, Celery and PostgreSQL. Gaps: WL-6 duplicate effects invisible (`testing_support/dist_scale_x_wl6_state.py` `record_effect` is INSERT OR IGNORE); `fault_selected` uses process-randomised `hash()`; WL-3 compares task ids only. |
| F3 | CODE-ONLY | `T/wl07_monitoring.py` `combined_rss_bytes` returns None on any unmeasurable pid; `LatencyWindows` use every operation; `disposition_for` includes profile violations. M3a, M3b, M3c bite. Caveats: handle scope is the harness process only; slope is last minus first; floors are harness-chosen. Needs a WL-7 run on the locked topology. |
| F4 | RESOLVED (text) | `DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md` exists at `f3ae49ef4`, an ancestor of the reviewed revision. The two records `..._FINDING_DISPOSITION.md` and `..._NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md` are newer than that baseline; that is stated, not hidden. |
| F5 | NOT RESOLVED | Needs the locked Docker profile; only `run.log` form exists. Blocked by the Operator freeze. |
| F6 | PARTLY | 13 + 10 manifests are committed with SHA256SUMS; the full bundle is not, and publication is an Operator decision. |
| F7 | CODE-ONLY, weak assertion | `T/p5_network_unavailable.py` `run_pg_pause_scenario`. M5a bites; M5b (`recovered=True` always) SURVIVES (exit 0): the unit test never exercises a non-recovering store. Needs `docker pause`. |
| F8 | CODE-ONLY | Needs Docker and RabbitMQ. |
| F9 | PARTLY | Not re-reviewed beyond its unit test; no physical run needed. |
| F10 | CODE-ONLY | Saturation tested with a fake (`T/p5_resource_exhaustion.py:49-102`); the RabbitMQ path needs RabbitMQ. |
| F11 | RESOLVED | `T/selection.py:114` `run_selection_batch`: a batch with skipped targets is not a pass. M4 bites. |
| F12 | PARTLY | Delegation stays, duration is measured, the seed is a label only. |
| F13 | RESOLVED (text, spot-checked) | |
| F14 | RESOLVED (text) | Commit `9ac74ca38` exists and is cited in `DIST_SCALE_X_P5_PHYSICAL_PROVENANCE.md:48`. |
| F15 | RESOLVED (text, spot-checked) | |

### Mutation table (proof tests bite)

| # | F | Mutation | Single test | Result |
|---|---|---|---|---|
| M1 | F1 | delete line 63 in `T/_p6_support.py` | `test_p6_record_binds_p6_environment_and_validates` | red (`environment_definition does not match manifest`) |
| M2a | F2 | concurrency check `if False:` in `wl07_profile.py` | `test_wl07_run_without_concurrency_can_never_pass` | red |
| M2b | F2 | first `_SCHEDULE` entry WL-1 to WL-5 | `test_wl07_mix_matches_locked_profile` | red (35% vs 40%) |
| M3a | F3 | `combined_rss_bytes` skips unmeasurable pid | `test_combined_rss_is_never_a_partial_sum` | red |
| M3b | F3 | `disposition_for` drops `profile_violations` | `test_wl07_reduced_profile_can_never_pass` | red (3 failed) |
| M3c | F3 | `LatencyWindows.add` keeps one sample per window | `test_latency_windows_use_every_operation_not_one_sample` | red |
| M4 | F11 | skipped/not-passed check `if False:` | `test_batch_with_skipped_targets_is_not_a_pass` | red |
| M5a | F7 | `attempted=len(successes)` | `test_pg_pause_scenario_counts_every_write_and_checks_recovery` | red |
| M5b | F7 | `recovered=True` always | same | **green: assertion too weak** |

### New findings (fixes weakened or incompletely closed)

- **N1 (LOW)** `T/wl07_profile.py:536`: `metrics_for` calls `disposition_for(result, envelope_complete=...)` without `envelope_profile`. Probe: an 80 s run under the 1 h profile gives disposition FAIL from `profile_violations`, yet `metrics_for(..., envelope_profile=1H)` reports `soak_complete_envelope` = 1.0. In a real soak the duration meets the envelope, so it is latent. The pin test `test_wl07_metrics_pin_the_envelope_keys_the_locked_records_name` (`test_dist_scale_x_review_defects.py:584`) runs without a profile and does not cover it.
- **N2 (LOW)** F7 survivor M5b (above): `recovered` is not pinned by a negative case.
- **N3 (LOW)** `testing_support/dist_scale_x_wl6_state.py`: `record_effect` INSERT OR IGNORE hides duplicate WL-6 effects; `fault_selected` uses `hash()`, so the fault set differs across processes.
- **N4 (LOW)** `test_dist_scale_x_review_defects.py` AST gate `test_no_manifest_is_written_before_the_assertions_it_states`: the `_DISPOSITION_DERIVED` exemption lets WL-7 assert after the write. Sound only while the disposition is derived, which it is today.

## Part 2: native evidence

- `sha256sum -c`: `evidence_dist_physical_20261212` (19 files) and `evidence_dist_physical_20261213` (12 files) all OK.
- Every manifest (13 + 10) loads through `load_and_validate_manifest_file` with 0 violations. The 12-13 claim "10 of 10, `code_sha` `5c10fa9d45e0`" is confirmed.
- `code_sha`: `4cc2afcb9f38` (12-12) and `5c10fa9d45e0` (12-13) are ancestors of the reviewed revision.
- **E1 (MEDIUM, provenance)**: `wl02-p3-92fd56364304.json` (12-12) has `code_sha` `86b896c34370`, a pre-squash PR-branch commit, NOT an ancestor of `1fd30668f` or `development` (it was squashed into `16533be31`, #1655; reachable only via a local branch). The tree difference to the squash under T and `testing_support` is `_p2_support.py` only (+5/-3); `p3_task_load.py` is identical at the reviewed revision. The manifest therefore binds to a revision that cannot be checked out from `development`.
- **E2 (MEDIUM, locked-profile claim)**: manifests `wl02-p3-f7e057e1d86d` and `wl03-hot-06cf5f6971c4` (12-12, run `pgphys2`) carry the literal "docker compose postgresql:16.6 + rabbitmq:3.13-management" environment with NO out-of-profile label, although the run was native PostgreSQL 17.6 on Windows. The native record (line 51) discloses this and says they must not be cited, but they remain in the evidence directory and are digest-listed. All other WL-2/WL-3 manifests carry "ACTUAL RUN ENVIRONMENT (out of locked profile): native PostgreSQL 17.6". The P4/WL-5 manifests make no profile claim but also do not name the native server version. Nothing else claims the locked profile.
- **E3 (LOW)**: the native record (line 51) calls `wl02-p3-415fcdbb892f` the "non-pass pgphys4", but `pgphys4.log` shows "1 passed" and the manifest is PASS (hot share 0.8667). The failing run is pgphys3 (hot share 0.8909).
- Logs against `PHYSICAL_RERUN_20261213.md`: `dsx2.log` 16 passed in 723.34 s; `tlx2.log` 19 passed in 22.16 s. Both match. 12-12: `tlx.log` 1 failed (cancel test, `assert cancel_error is not None`), 18 passed; `pgphys1.log` "Unknown config option: cache_dir", no tests ran; `pgphys2.log` 16 passed, 1 skipped (RabbitMQ). All as the records say.
- The environment definitions embed the lock's default DSN `intergrax:intergrax@localhost:5434`, a documented default and not a secret.

## Part 3: TOOL-LIFE-X delta (commit `5c10fa9d4`, `intergrax/integrations/providers/relational_store/postgresql/adapter.py`)

- Design: per-fetch `_FetchCancelToken` objects in `_active_fetches` under `_cancel_lock`. `fetch_query_bounded` registers a token, and the `finally` closes the cursor, then `_end_bounded_fetch(token)` discards it and returns `token.requested`. `cancel_backend` flags every active token and calls `conn.cancel()` under the same lock (order unchanged). The fetch never holds the lock across connection calls, so no new lock-order cycle.
- Races: a cancel before a fetch starts does not flag the later fetch (probe: 5 rows returned). A cancel with two fetches active reaches both even when A ends first. A fetch B started after cancel of A is not cancelled while A still is.
- Token leaks: probe showed `_active_fetches` empty after a normal run, cursor creation raising, BEGIN raising, `cursor.close` raising and `KeyboardInterrupt` in cursor creation. Between registration and `try:` there are three annotated assignments; only an asynchronous exception there could leak a token, and a leaked token is benign (flagged, never read, the set grows by one), unlike the old stuck boolean.
- Contract: no other user of the removed attributes; `cancel_backend` is called by tests only. One inherent, unchanged limit: a physical `conn.cancel()` can reach a later statement on the same connection.
- Tests bite: T1 (`discard` to `clear` in `_end_bounded_fetch`) red in `test_cancel_reaches_fetch_b_after_fetch_a_ended`; T2 (`_begin_bounded_fetch` clears other tokens' flags) red in `test_fetch_b_started_after_cancel_of_a_is_not_canceled_and_a_still_is`; T3 (`cancel_backend` flags one token) red in `test_cancel_with_both_fetches_active_reaches_both_when_a_ends_first`.
- Verdict on the delta: F1 and F3 of `TOOL_LIFE_X_CANCEL_INDEPENDENT_VERDICT.md` RESOLVED for the fallible paths; the asynchronous-exception window is theoretical.

### Does ACCEPTED at `f3ae49ef4` still hold at `1fd30668f`?

Not established. Product files on or next to TOOL-LIFE-X paths changed between the two: `runtime/nexus/tools/invoker.py` (#1795, new `_record_physical_failure_terminal`; the inner `future.result()` path now also checks cooperative cancellation, a semantic change), `runtime/resilience/dependency_attempt_execution_boundary.py` (#1817, drain counters and ClosedError on shutdown cancel; touches the D-6/R-1 area), `runtime/execution/agent_runtime_context.py`, `applications/_shared/harness_host_runtime.py`, `runtime/tools/sqlite_idempotency_store.py` (#1755), `distributed/providers/redis_idempotency_store.py` (#1813), `canonical_tool_dispatch.py`, `tool_loop.py`, `tool_selection.py`, `plan_context_invocation.py`, `agent_governance/capability_resolver.py`. I read these diffs but could not re-run the TOOL-LIFE-X inventory (outside the allowed test list), so I make no claim that the 67-test F8 inventory or the L3 physical file still hold there. Not covered by any review: the idempotency-store changes, `agent_runtime_context`, `harness_host_runtime`, and the dependency-boundary drain semantics. The L3 physical file passed once at `5c10fa9d4` (19 of 19), which is before most of these changes.

## Part 4: acceptance criterion "each program has independent evidence bound to an exact revision"

| Program | Met now? | Exact blocker |
|---|---|---|
| TOOL-LIFE-X | Partly. Independent AI-session review ACCEPTED at `f3ae49ef4` (ancestor); cancel fix at `5c10fa9d4` reviewed here. Not bound at `1fd30668f` or the joint revision. | Input: the F8 inventory and the L3 physical file run once at the joint revision (B3); the delta paths listed above re-reviewed or re-tested. Owner: ECS-S6-01 executor; Operator for whether an AI session is "independent" (B1). Unblocked by the joint revision being fixed. |
| SKILL-X | Per the records: AI-session re-review ACCEPTED at `91a3b0bad` (ancestor of the reviewed revision), with residuals. This session did not re-review SKILL-X. | Same Operator decision (B2) and the currency run (B3) at the joint revision. |
| DIST-SCALE-X | No for the locked/WL-7 scope. Yes only for the scoped native harness evidence below. | Missing input: WL-2/3/6/7 and P5/P6 runs on the locked profile (Docker `postgresql:16.6` + `rabbitmq:3.13`, with Celery), blocked by the Operator freeze; the 14400 s soak is outside the scope set by AFS-W6-03. Owner: Operator (freeze, environment). Revision: the joint revision. |

## DIST-SCALE-X verdict

**ACCEPTED AT A SCOPED CEILING, with the named defects open.** It is not ACCEPTED in full and not accepted for the locked profile.

Inside the ceiling (verified here): the harness logic of F1, F2, F3 and F11 (mutations bite); manifest validity and digests of all 23 committed native manifests; the native PostgreSQL 17.6 runs of P4 G/H, WL-5, WL-2, WL-3 and the TOOL-LIFE-X L3 file at `5c10fa9d4` (19 of 19), each marked as out of the locked profile.

Outside the ceiling: every RabbitMQ, Celery and Docker target (F5, F7 and F8 physically, F10 on RabbitMQ); WL-7 at any duration, including the 14400 s soak (scoped out by AFS-W6-03); the locked profile; WL-6 duplicate-effect detection (N3); a physically proven F2/F3.

Conditions to keep it honest: E2 manifests must not be cited; E1 manifest binds to a non-ancestor revision and must be read with the diff note above; N1 and N2 should be fixed by their owner before any WL-7 run is relied on.

## Not decided here

A2-001 and A2-002 dispositions, whether an AI session is independent, qualification statuses, publication of the evidence bundle, and any frozen environment change are Operator decisions.
