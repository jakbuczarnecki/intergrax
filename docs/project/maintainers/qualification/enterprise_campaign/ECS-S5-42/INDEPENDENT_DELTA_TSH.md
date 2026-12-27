# ECS-S5-42: independent delta check TSH (item ECS-S5-42-DV2)

AI session, not an external audit.

## Subject

`3e2fe65a6c..a19fbfdce38c9353923eee6413c3adf60652bded`: `intergrax/runtime/nexus/tools/invoker.py` (three product lines), tests, one COMPAT-X id. Follows `INDEPENDENT_DELTA_D01_TSG.md`; its other checks are not repeated.

## Verdicts

| Row | Verdict | Evidence |
|---|---|---|
| D2 | VERIFIED | A claimed redrive that raises an `Exception` settles `UNCERTAIN` on both stores; a later ordinary invoke is refused and runs no handler (authors' tests, probes P4 and P6, mutation M1). Limits: findings F1 and F2, which store no `NOT_STARTED` or completed failure |
| D1 | VERIFIED | Both overload types, both stores: claim released, `DEPENDENCY_ERROR` / `NOT_STARTED` returned, the same key runs once, also with 6 racing callers (P7, 25 rounds per case). Kept after a submit, an admission in doubt or a refusal (P8, P10, authors' tests, M4, M5) |
| TSD-4 | VERIFIED | The part left open (D1) is closed; the parts closed earlier still pass in the TSG and TSF files |

## Answers

1. **After a raise.** Always `UNCERTAIN` when the raise is an `Exception` and the settlement write succeeds. Output validation and the after-backend crash point also settle `UNCERTAIN`. A denial before the claim writes nothing (P5). A returned result is only a success or a replay of a stored row. `BaseException`, the crash branch with nothing submitted (by reading), and a failed settlement write leave the row `STARTED`: an ordinary invoke is refused while the lease lives, and an expired `STARTED` row becomes `UNCERTAIN` on claim (by reading); the exception is F2.
2. **Recovery.** Nothing legitimate is lost. Before, such a failure left `COMPLETED`, which a later redrive could only replay. Now the reconcile step removes the `UNCERTAIN` row and the redrive runs; with the real admission it reaches the handler again (`test_real_admission_failed_redrive_keeps_uncertain_and_is_admitted_again`). Where the durable record is no longer physical `NOT_STARTED`, the admission still refuses before the ledger (by reading, and the D6 file).
3. **D1.** Yes. A refusal after a failure that happened before any admission also releases (P9); a refusal after an authorization refusal keeps the claim (P10). A handler that raises an overload type after submit is `ABANDONED` / `UNCERTAIN` (P8). The code and certainty of the returned result are unchanged: the added line only sets a flag.
4. **Other settlements.** In the ordinary invoke the only change is in the overload handler; cancel, deadline, protected-work denial, suppressed start and authorization refusals settle as before. In the redrive, a denial before the claim is unchanged; a suppressed start, deadline or authorization refusal raised after the claim now settles `UNCERTAIN` also when this attempt admitted nothing, which is the intent of D2.
5. **Changed expectations.** No ADR, contract or other test found that requires the old state (text search over `docs`, `intergrax/contracts`, `governance`; the dependency-concurrency ADR says nothing on the ledger). The old node id `test_claimed_admission_reject_finalizes_not_started` appears only in historical junit and log files.
6. **COMPAT-X.** Yes: line 2675 at the base and 2676 at head are the same `s = out.model_dump_json()`.

## Findings

Neither is introduced by this change.

| Id | Severity | Where | Finding and reproducing input |
|---|---|---|---|
| F1 | MEDIUM | `runtime/tools/idempotency_pre_effect_coordinator.py:200-209`, `before_external_effect_sanctioned_physical_redrive` | The reconcile deletes the `UNCERTAIN` row in one transaction and the claim is a second one. Input: not-retry-safe write whose handler raised (row `UNCERTAIN`), redrive whose `claim` raises, then ordinary invoke of the same key: no row, the handler runs a second time and succeeds. Both stores; same with the base `invoker.py` (P1). An ordinary caller arriving between the two steps would claim the same way (by reading) |
| F2 | LOW | `invoker.py`, redrive, between claim and effect admission; `runtime/execution/suspended_operation/reentry_coordinator.py:353` | The new claim is `STARTED` without the effect flag, so the evidence of the earlier attempt is gone. Input: redrive interrupted by `KeyboardInterrupt` before admission (P3; a failing `start_claim_renewal` leaves the same row, P2), then `reconcile_abandoned_pre_effect_before_retry`: row deleted, ordinary invoke runs the handler again. Both stores. The full re-entry flow was not driven; no product caller of the redrive was found |

## Mutations (own; bytes restored after each, `git status --short` clean)

M1 to M5 ran the four ECS-S5-42 TSH, TSG, TSF and P37 files, D6, dependency admission, side-effect safety and F8 remediation (229 tests).

| Id | Mutation | Result |
|---|---|---|
| M1 | redrive `except` settles from `boundary.admitted_or_submitted` | killed, 15 failed |
| M2 | overload handler does not set `failed_on_error` | killed, 14 failed |
| M3 | only `DependencyConcurrencyExceededError` releases | killed, 6 failed |
| M4 | `releases_claim` ignores the admission in doubt | killed, 15 failed |
| M5 | `releases_claim` ignores a refusal | killed, 8 failed |
| M6 | redrive output validation settles `NOT_STARTED` | survived the 229; killed on P38, P39, TOOL-LIFE-X review defects and protected-work admission (1 failed, 65 passed) |

## Runs

| Run | Result |
|---|---|
| ECS-S5-42 TSH, TSG, TSF, P37, D6, P38, P39, P25, dependency admission, TOOL-LIFE-X review defects, side-effect safety, F8 remediation, protected-work admission, COMPAT-X repin delta | 324 passed |
| HARNESS-01 invoker reconfiguration lifecycle, swap-drain failure | 35 passed |
| Own probes at head (not committed) | 44 cases: first run 40 passed and 4 failed on a probe setup error (P10); P10 corrected and rerun, 4 passed |
| Probes P1 to P3 with the base `invoker.py` swapped in, then restored | 6 passed, same observations |

## Not run

Redis idempotency store; full suites, tiers, gate profiles, `prepush`; live process-loss tests; concurrency across processes.
