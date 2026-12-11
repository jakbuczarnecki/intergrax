# ECS-S4-01 SCHED-01 recertification: independent audit (V-AUD, C-AUD, Q2)

**Specification:** `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S4-01.
**Audited record:** `RUN_RECORD.md`, `manifest.json`, `junit.xml`, `pytest_run.log`, `q_results.json` in this directory (PR #1439, commit `9aa135c3bfc69a47367d95f2b25c81a75215fb13`). The producer files are not edited by this audit.
**Accepted revision:** `e299006f2fc9844c1af693dc34e5e535e875d831` (`development`), tree `97332705ab3526ce35747eb50319527d6a00d0a5`.
**Overall verdict: ACCEPT.** SCHED-Q1..Q15 pass 15/15 on the accepted revision, including the four negatives. The findings below are non-blocking. The acceptance covers the accepted revision only, not the producer's run revision on its own (F-01).

## 1. Independence

The auditor is a separate agent session with its own context and worktree. It did not produce the run record, the evidence test of ECS-S4-01, the SCHED-01 catalog or tests, or the scheduler changes made since the run. Verdicts rest on the code, the specification and the auditor's own runs, not on the producer's statements. Limits: all agent sessions work under the same Git and GitHub identity, so independence is by session, not by account; a shared model family cannot be excluded.

## 2. Scope

SCHED-Q1..Q15 per `HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md`, as cataloged in `tests/qualification/sched_01/catalog.py`; the four negatives (duplicate resume, lost fencing, restart, idempotency); integrity of the producer's artifacts; validity of the run revision.

Not covered: recurrence (interval and cron chains, supported according to `BACKGROUND_TASKS.md` section B.2.1), human-timeout ledger actions beyond what the cited files run, the PostgreSQL store (its cases were skipped, infrastructure unavailable), multi-node deployment, and any Harness or freeze closure. The "no recurrence" limitation in the 2026 scope record is stale (F-07); this acceptance covers one-shot occurrences only.

## 3. Producer artifact checks

| Check | Result |
| --- | --- |
| Catalog ids | Exactly `SCHED-Q1`..`SCHED-Q15`; every node id names an existing test function |
| `manifest.json` SHA-256 of `junit.xml`, `pytest_run.log`, `q_results.json` | All three match the committed blobs |
| `q_results.json` against `junit.xml` | 40 test cases, no mismatch |
| Run revision `a3ca484201a870039925a07d756c21c3fc34400a` | Ancestor of `origin/development`; tree `e49a518328a4ce5de3cec26b458fc97cd7800cd3` |
| Product files changed by the producer commit | None (evidence files and one evidence test), so I-6 held paths are untouched |

Changes since the run revision up to the accepted revision that are relevant to SCHED (AFS-W3-11, commits `fcf3c77d1`, `d29c8335c`):

- `intergrax/runtime/long_running/scheduler.py` (durable "execution started" marker written before the ledger claim and the host hand-off)
- `intergrax/runtime/long_running/store.py`
- `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py`
- `intergrax/runtime/long_running/uncertain_reconciler.py`
- `intergrax/runtime/long_running/uncertain_store_support.py`
- `intergrax/runtime/long_running/wiring.py`
- `tests/unit/runtime/long_running/test_rw_recovery_started_marker.py` (new)
- `tests/unit/runtime/long_running/test_rw_recovery_uncertain_wiring.py` (new)

The catalog, the two `sched_01` test files and `test_pcm_scheduler_integrity.py` are unchanged. Other changed files in the import closure of the cited tests, none of them scheduling semantics by path: `contracts/evaluation_contracts.py`, `integrations/providers/llm_guardrail/_factory.py`, `runtime/events/schema_guard.py`, `runtime/governance/post_run_governance_binding.py`, `runtime/nexus/tools/investigation_proof.py`, `runtime/nexus/tools/tool_planning_service.py`, `tools/providers/notify/contracts.py` (all under `intergrax/`).

During the audit `development` advanced to `f7d6a142fa140d2d577aab13016550e7ebd02f9b`. That range changes no file under `intergrax/runtime/long_running/` and no SCHED test.

## 4. Auditor run (accepted revision)

Clean worktree (`git status` empty before the run), Python 3.12.11.

```text
uv run pytest -p no:xdist -q -rA --junitxml=<scratch>/audit_junit.xml tests/qualification/sched_01/test_sched_01_gates.py tests/qualification/sched_01/test_sched_01_qualification_batch.py tests/unit/runtime/long_running/test_pcm_scheduler_integrity.py tests/qualification/enterprise_campaign/s4_01/test_ecs_s4_01_recertification_evidence.py
exit code 0 - 45 passed in 38.94s
```

The fourth file was added to re-verify the artifact digests. The 40 nodes of the producer's run have the same outcomes (all passed). SHA-256: `audit_run.log` `42142ce74e6a6c5a61ac9dd9219e4dedd55d11ef14e6c92ad84ce4cabd6f3915`, `audit_junit.xml` `c8204e896feda033180d08f0e9c0228835b53aee52ecdc6b986f9e395a5ee326`. These two raw files are session artifacts and are not committed.

Supplementary run, because the scheduler changed after the producer's run:

```text
uv run pytest -p no:xdist -q tests/unit/runtime/long_running/test_ec_e2_scheduler_residuals.py tests/unit/runtime/long_running/test_rw_recovery_started_marker.py tests/unit/runtime/long_running/test_rw_recovery_uncertain_wiring.py
exit code 0 - 30 passed, 2 skipped (PostgreSQL qualification infrastructure unavailable)
```

## 5. Do the negatives test what they claim

The auditor removed one protection at a time in memory (no file changed) and ran the 20 catalog nodes. A control run passed 20/20.

| Protection removed | Catalog nodes that failed |
| --- | --- |
| Fence check on claim completion | `test_sched_q6_stale_fence_cannot_complete_a_reclaimed_schedule` |
| A RUNNING row becomes claimable | `test_atomic_due_claim_exactly_one_winner`, `test_active_claim_blocks_second_owner` |
| Claim atomicity (no immediate transaction, no status guard) | none (F-03) |
| Expired RUNNING returns to PENDING instead of UNCERTAIN | `test_expired_running_becomes_uncertain_no_second_resume` |
| One-resume-per-token ledger | none (F-04) |
| RUNNING claimable and ledger open together | the two claim nodes above and `test_sched_restart_after_failed_dispatch_does_not_execute_twice` |
| Resume mints a new run and attempt id | `test_sched_q8_scheduler_retry_preserves_checkpoint_identity`, `test_sched_q13_production_wiring_resumes_through_host_task_execution_port` |

Behaviour probes on the unmodified product (SQLite reference store):

- 100 rounds of 8 threads claiming one due row: each round had exactly one winner and no error. Supporting evidence only; the probe's ability to detect a race was not demonstrated.
- Failed dispatch, then lease expiry forced in both tables, then a new scheduler instance: 0 processed, 0 executed, schedule row `uncertain`.
- Two schedule rows naming one resume token: 1 execution, rows `completed` and `skipped`.

| Negative | Verdict |
| --- | --- |
| Duplicate resume (Q5) | Real for a second claim and a second tick; concurrency is not asserted (F-03) |
| Lost fencing (Q6) | Real through the stale-fence node; one older node tests something else (F-05) |
| Restart (Q9) | Expiry property proven at store level; the scheduler restart node proves only the live-lease case (F-02) |
| Idempotency (Q8) | Real for identity preservation across a handed-back claim; token-level idempotency is proven outside the catalog (F-04) |

## 6. Per-item verdict

| Item | Verdict | Basis |
| --- | --- | --- |
| SCHED-Q1 | PASS | Real scheduler and SQLite store; due row reaches the port with a resume checkpoint; fake only at the port and notifier |
| SCHED-Q2 | PASS | Row read back through a new store instance on the same database |
| SCHED-Q3 | PASS | Foreign-tenant schedule: tick returns 0, port not awaited |
| SCHED-Q4 | PASS | Same `schedule_id` across due scan, reopen, claim and completion |
| SCHED-Q5 | PASS | One claim, one resume; see F-03 |
| SCHED-Q6 | PASS | Stale fence raises `StaleClaimError`, current claim completes; see F-05 |
| SCHED-Q7 | PASS | Overdue one-shot fires once; the "not before due" half is asserted by Q11 |
| SCHED-Q8 | PASS | Redispatch carries the checkpoint's run and attempt id; no second dispatch |
| SCHED-Q9 | PASS | Expired RUNNING becomes UNCERTAIN and is not reclaimed; see F-02 |
| SCHED-Q10 | PASS | In-memory provider through `ScheduledResumePersistence` drives one dispatch |
| SCHED-Q11 | PASS | Nothing before due, one dispatch at due, explicit `now` |
| SCHED-Q12 | PASS | Cancelled pending row not dispatched; cancel of an active claim rejected |
| SCHED-Q13 | PASS | Drives `wire_long_running_scheduler_with_host_execution` with the real store; fakes only at the port and notifier. The outer host binding is exercised by two non-catalog nodes of the same file |
| SCHED-Q14 | PASS | Gate passes; auditor also checked the direct imports of the recurrence and uncertain modules (no vendor driver or broker); see F-06 |
| SCHED-Q15 | PASS | Substring gate plus the Q13 behaviour; see F-06 |

## 7. Findings

Severity scale: BLOCKER, HIGH, MEDIUM, LOW, INFO. No BLOCKER and no HIGH finding. No finding is corrected here.

| ID | Severity | Finding |
| --- | --- | --- |
| F-01 | MEDIUM | The producer's run is bound to `a3ca48420`; the scheduler, store and wiring changed afterwards (section 3), so that run is invalidated for the current product (Q6). Acceptance rests on the auditor's run on `e299006f2`. |
| F-02 | MEDIUM | `test_sched_restart_after_failed_dispatch_does_not_execute_twice` patches `SystemTimeProvider.utc_now` and passes a later `now`, but `claim_due` and `claim_action` read `datetime.now(UTC)` for lease expiry. The lease never expires in the test: it proves that a restarted scheduler leaves a live claim alone, not behaviour after expiry. No committed node restarts the scheduler after a real expiry; the auditor probe did and the product behaved correctly. |
| F-03 | MEDIUM | No catalog node runs claims concurrently. With atomicity removed all 20 nodes still pass, so the "atomic claim" wording of Q5 and Q6 is not guarded against regression. |
| F-04 | LOW | The catalog does not include a one-resume-per-token negative. It exists outside the catalog (`test_same_resume_token_scheduled_twice_executes_once`, passed in the supplementary run). |
| F-05 | LOW | `test_fenced_completion_rejected` completes the same claim twice; it rejects on row status, not on the fence. Its name and comment overstate it; Q6 is still covered by the stale-fence node. |
| F-06 | LOW | Q14 lists five scheduling files and omits `recurrence.py`, `recurrence_source.py`, `uncertain_reconciler.py` and `uncertain_store_support.py`; it checks direct imports only. Q15 is a substring check. The non-catalog `test_sched_01_frozen_scheduler_integrity_regression_paths` only checks the prefixes of its own literals and proves nothing. |
| F-07 | LOW | The scope record states recurrence is outside the contract; the product now supports recurrence (`BACKGROUND_TASKS.md`). SCHED-Q1..Q15 do not qualify it. |
| F-08 | LOW | `manifest.json` records no tree hash (Q5), and the recorded command shows `--junitxml=junit.xml` while the log shows the file was written under `.tmp/session/s4_01/`, so the command line is not exact (C-RUN). The digests themselves match. |
| F-09 | INFO | SCHED-Q evidence covers the SQLite reference store and one in-memory provider; PostgreSQL scheduling claims are not qualified by this item. |

## 8. Acceptance statement

On revision `e299006f2fc9844c1af693dc34e5e535e875d831`, SCHED-Q1..Q15 pass 15/15, the four negatives included, and the one-shot scope is accepted as the contract this item qualifies. This is the independent acceptance required by ECS-S4-01. It makes no Harness-final, freeze, FRZ or production-qualification claim.
