# ECS-S4-01 SCHED-01 current-revision recertification: run record (V-RUN, C-RUN)

**Revision:** `a3ca484201a870039925a07d756c21c3fc34400a` (`development`), clean checkout.
**Scope:** SCHED-Q1..Q15 per `HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md` (historical record at `3a9b58e6f`, not rewritten, Q1).
**Production files changed:** 0. Existing SCHED tests and gates reused (I-9).

## Run

```text
uv run pytest -p no:xdist -q tests/qualification/sched_01/test_sched_01_gates.py tests/qualification/sched_01/test_sched_01_qualification_batch.py tests/unit/runtime/long_running/test_pcm_scheduler_integrity.py -rA --junitxml=junit.xml
exit code 0 - 40 passed in 77.77s
```

Artifacts and SHA-256 digests: `manifest.json` (`junit.xml`, `pytest_run.log`, `q_results.json`). `q_results.json` maps each catalog node id (`tests/qualification/sched_01/catalog.py`) to its junit outcome.

Whole-layer run of `tests/qualification/sched_01/` is refused by the test-budget guard (Operator mode); the two files of that package were run by name, which covers every catalog node.

## Result: 15/15 PASS on this revision

Q1..Q15 all PASS, every catalog node passed (no skip, no missing). The four negatives:

| Negative | Item | Nodes |
| --- | --- | --- |
| duplicate resume | SCHED-Q5 | `test_atomic_due_claim_exactly_one_winner`, `test_two_schedulers_single_resume_call` |
| lost fencing | SCHED-Q6 | `test_fenced_completion_rejected`, `test_active_claim_blocks_second_owner`, `test_sched_q6_stale_fence_cannot_complete_a_reclaimed_schedule` |
| restart | SCHED-Q9 | `test_expired_running_becomes_uncertain_no_second_resume`, `test_sched_restart_after_failed_dispatch_does_not_execute_twice` |
| idempotency | SCHED-Q8 | `test_sched_q8_scheduler_retry_preserves_checkpoint_identity` (plus Q4 stable `schedule_id`) |

Additional passing context: Q13 production wiring through `HostTaskExecutionPort`; `test_sched_host_wiring_product_without_binding_fails_at_composition` (fail closed in product posture).

## Known-red classification

None in this run: 0 failed, 0 error, 0 skipped. Tracked debt of the historical record (`test_npsc42_orchestration_backend_access_confined_to_allowlist`, p0c6/lineage drift) is outside SCHED-Q1..Q15 and was not run here; no claim is made about it.

## New test

`tests/qualification/enterprise_campaign/s4_01/test_ecs_s4_01_recertification_evidence.py` covers the one uncovered criterion: catalog node ids resolve to real test functions, recorded results are 15/15 and match the catalog, and run artifacts match their digests.

## Independent acceptance: NOT RECORDED (BLOCKED, C-AUD, Q2)

The producer of this run cannot accept it. An independent auditor must, on revision `a3ca484201a870039925a07d756c21c3fc34400a` (or rerun on the then-current revision, Q5/Q6):

1. Rerun the command above from a clean checkout and compare exit code and per-node outcomes with `q_results.json`.
2. Confirm each of the 15 catalog entries asserts its criterion (in particular the four negatives, and that `SCHED-Q13` drives the real production wiring, with fakes only at external ports).
3. Confirm the one-shot scope limit (no cron/interval/calendar) is accepted as the frozen contract.
4. Record a V-AUD report: revision, scope, per-item verdict, independence statement.

This record claims no acceptance, closure or independence.
