# EC-21 / EC-22 evidence receipt (2026-12-07)

Evidence record only. It closes no roadmap row and grants no acceptance.

Base revision: `33c9ce076` plus the changes of ticket T-IGX-270-A. Windows, `uv run pytest -p no:xdist`.

Assessments below came from fresh read-only reviewer agents started by the implementing session. They are
advisory: acceptance still has to come from a reviewer that is not part of that session.

## EC-21 scheduler

| Run | Result |
|---|---|
| `tests/qualification/sched_01 tests/unit/runtime/long_running tests/unit/runtime/notifications` | 156 passed, 9 skipped (PostgreSQL and celery unavailable), 1 failed |
| Resume suites (npsc5e_r2, p0c6 terminal, p0c5 cancellation, task control governed resume), on `33c9ce076` | 107 passed |
| Same suites with the changes of this ticket, plus the layering gates (resume and `ebh` files) | all passed except the layering gate below; the nested "mandatory frozen suite" and subprocess regression tests (51) were not run |

Red tests, both present on the base revision and neither bearing on a SCHED question:

- `test_partial_results.py::test_build_task_progress_view_aggregates_checkpoints`: its fixture task id is not canonical.
- `test_ebh_4_r1_production_nexus_imports_outside_ee_are_zero`: `memory_builtin_qualification.py` and
  `runtime/task/worker_bootstrap.py` break the layering gate.

First advisory verdict: **REJECT**. Addressed after it, not yet re-assessed:

- High: a failing notifier left the claim to its lease and the due resume was lost. Fixed; the new gate fails without the fix.
- SCHED-Q8 now proves identity equality across a handed-back claim.
- SCHED-Q6 gained a stale-fence negative; SCHED-Q9 gained a restart-after-failed-dispatch negative.
- SCHED-Q4 now reopens, claims and completes; SCHED-Q14 denies more drivers and brokers.

Still open:

- SCHED-Q14 checks direct imports only; SCHED-Q15 is a substring check backed by the Q13 behaviour test.
- A host-resolved notification adapter wins over a task's `notify_channel`.
- The lower-level scheduler wiring still accepts no adapter.
- `HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md` pins an older revision and predates recurrence.

## EC-22 TRACE-X residuals

`TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1`: no binding requirement found unmet. The untested v1 to v2 intent
projection now has tests. Whether the adoption correlation is necessary could not be determined.

`TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1`: **was not met** on the base revision. The key-value store wrote the index
before the subject row, and a crash between them blocked the reconcile-before-pin retry. Fixed here, with a test
that fails without the fix; the fix needs independent confirmation. Still open: the candidate staging is built
before the store read (a literal deviation with no wrong durable result), and no test interleaves concurrent writers.

Integration runs: `tests/unit/applications/integrations` and the configured relational execution test passed
(redis cases skipped; 51 passed, 3 skipped with the v1 projection tests). A subset run still exits non-zero because the evidence-matrix guard in
`tests/unit/conftest.py` expects its whole test set.

Both residual rows live in a file outside the campaign mandate, so their status is unchanged.
