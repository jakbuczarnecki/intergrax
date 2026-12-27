# ECS-S5-34-TSD: delta check of the invoker certainty fixes at 5c928aa23

| Field | Value |
| --- | --- |
| Specification | `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 |
| Revision checked | `5c928aa23f90ae7fdb5649df16a9b84210777715` |
| Delta | `a506e17367..5c928aa23f` for `intergrax/runtime/nexus/tools` and its tests (commits `4a1bc1da47`, `5c928aa23f`) |
| Previous record | `INDEPENDENT_REVIEW_TOOL_SKILL_FINAL.md` (at `a506e17367`, commit `05445fa949`, branch `ecs-s5-34-ts`); not edited |
| Reviewer | Claude Code `igx-implementer` sub-agent (model `claude-sonnet-5-6`); the same session wrote the previous record; wrote neither commit and repaired no product code |
| Date | 2026-12-26 |
| **Verdict** | **TS-1 closed. TOOL-LIFE-X and SKILL-X: ACCEPTED WITH RESIDUALS at this revision, for the scope of this delta** |

**AI session review, not an external audit.** The reviewer is an AI session of the same vendor as the sessions that wrote the code and uses the same Git account.

All line numbers below are in `intergrax/runtime/nexus/tools/invoker.py`.

## 1. Is TS-1 closed?

Yes. A running handler that raises the boundary-closed error is now reported `UNCERTAIN`, with and without a dependency boundary. The worker sets `handler_entered` before `execute` (2219-2225) and the exhaustion classification requires it to be false for `NOT_STARTED` (1724-1726). My earlier TS-1 probe, rerun unchanged, now returns `UNCERTAIN`. Mutations N1, N3 and N5 (flag never set, flag ignored, context variable not set) are caught.

## 2. Certainty of every return and raise

**No return that reports `NOT_STARTED` after a handler was entered was found.**

| Path | Line | Evidence |
| --- | --- | --- |
| Cancel at loop top, admission denial, deadline before retry, cancel during backoff | 1454, 1461, 1473, 1498 | `certainty_without_effect()` (191); each site mutated, caught |
| Deadline when the backoff is zero or less | 1485 | Passes the same value. By reading unreachable (a non-positive parent budget returns at 1473 first); its mutation survives |
| Start suppressed, parent deadline after admission | 1558, 1567 | Mutated, caught |
| Concurrency refusal | 1599-1643 | `ABANDONED` for a side-effect write that may have started, else `certainty_without_effect()`; mutated, caught |
| Timeout | 1663 | `NOT_STARTED` only when `may_have_started` is false. It is set before submit for claimed calls; unclaimed calls always report `UNCERTAIN` |
| Wiring error | 1570-1593 | Default certainty, `UNCERTAIN` |
| Exhaustion | 1724-1726 | See question 1 |
| Returns before the first attempt | preparation and first admission | Nothing was entered; `NOT_STARTED` is correct |

A raise carries no certainty. A raise after an entered attempt (for example authorization refused before a retry) settles a claim as uncertain because `may_have_started` is set (by reading).

**`UNCERTAIN` where nothing was submitted does happen (TSD-1).** A wiring error, or a failure building the external operation, before submit returns `UNCERTAIN`; a keyed side-effect claim becomes `UNCERTAIN` and the retry is refused with `InvocationUncertaintyError`, with zero handler calls (probe). A call still queued when its wait expires is also `UNCERTAIN` though it never ran (probe). Neither is introduced by this delta.

## 3. Threads and context

- The boundary object is read from the context variable on the submitting thread (2219) and captured by the worker closure, so the pool thread marks the right invocation. The variable is reset around `_execute_once` (1509).
- Timeout or abandoned worker: the flag is set before the handler runs, and the timeout path relies on `may_have_started`, not on the flag. A queued, cancelled or expired worker never sets it.
- Nested invocation from inside a handler, through a second invoker: the pool thread starts with an empty variable, the nested call sets and resets its own, and the outer result stays correct (probe, two variants). Re-entry into the same invoker object was not probed; by reading it behaves the same, because the boundary and the variable token are per call.
- Sanctioned redrive (2418) calls `_execute_once` without setting the variable. It returns success or raises, and settles claims from `may_have_started`, so no certainty is derived from the missing flag (by reading).

## 4. Claim settlement and `ABANDONED`

Probed with a keyed idempotent write on the SQLite store, one handler entry, then cancel, parent deadline, start suppressed or a concurrency refusal: result `UNCERTAIN`, ledger `UNCERTAIN`, second call `InvocationUncertaintyError`, handler run once. The concurrency case is `ABANDONED`; the other three are a runtime error with `UNCERTAIN` (TSD-2). A cancel before the first attempt stays `NOT_STARTED` with a completed ledger row, as before.

Read-only tools: they take no claim; `must_abandon_after_retry_exhaustion` returns false for them, so their disposition is unchanged. Only the certainty changes, from `NOT_STARTED` to `UNCERTAIN` after an entered attempt.

## 5. Do the earlier verdicts hold?

Yes. Nothing needs revalidation.

- **TOOL-LIFE-X:** TS-1 leaves the residual list. R-2 (accepted by OPD-105), TS-2, TS-3 and TS-4 are unchanged. Mutations M1, M2, M6, M9, M10, M11 and M12 of the previous review are still caught. M5 is no longer caught (TSD-3).
- **SKILL-X:** the delta changes nothing under `intergrax/skills`; SK-1 to SK-4 are unchanged.
- The range `a506e17367..5c928aa23f` also changes four other product files (application security wiring, debug progress service and router, checkpoint resume validation). They are outside this item and were not reviewed.

## 6. Findings

| Id | Severity | Where | Scenario | Origin |
| --- | --- | --- | --- | --- |
| TSD-1 | LOW | 1570-1593, 1693-1726 | Keyed side-effect call fails before submit (wiring resolution, external operation build): reported `UNCERTAIN`, claim left uncertain, a safe retry is lost. Fails safe. | Before this delta (same code at `a506e17367`) |
| TSD-2 | INFO | 1558, 1567, 1599-1643 | After an entered attempt, cancel, deadline and suppression give `UNCERTAIN` without `ABANDONED`, a concurrency refusal gives `ABANDONED`. Ledger state is the same. By reading, a concurrency refusal after an attempt that was only durably admitted is also `ABANDONED`. | This delta |
| TSD-3 | INFO | 1485, 1702, 2225 | Test gaps. No test fails when `every_attempt_refused` is never cleared (M5, 252 tests pass): a non-refusal failure before the handler is no longer pinned to `UNCERTAIN`. Also surviving: the unreachable site at 1485, and setting the flag before the deadline check (no retry follows an expired attempt). The new tests do not assert ledger state for the new returns. | This delta |

No finding blocks acceptance.

## 7. Commands and results

All `uv run --no-sync pytest -p no:xdist -q`.

| Run | Result |
| --- | --- |
| `tests/unit/runtime/nexus/tools/`: `test_tool_life_x_*`, `test_runtime_tool_invoker_*`, `test_ecs_s5_42_*`, `test_ecs_s5_39_opp_no_rule_no_port.py`, `test_afs_w3_22_p23_autonomy_human_required.py` | 252 passed |
| Delta probes, `.tmp/session/s5-34-tsd/test_delta_probes.py` (not committed) | 10 passed |
| Previous probes, `.tmp/session/s5-34-ts/test_probes.py` | 8 passed |
| Delta mutations N1 to N6 and the call-site mutations (four invoker test files) | Caught: N1-N5 and seven of eight call sites. Survived: N6, call site 1485 |
| Previous mutations M1, M2, M5, M6, M9-M12 | Caught except M5; M5 also survives the 252-test set |

Every mutation was temporary. The product file was restored after each one and the tree is clean apart from this report.

## 8. Not run

- Redis idempotency store, live infrastructure, broad suites, gate profiles, CI.
- Tool gateways and other callers of the invoker (outside the delta; a text search found no `NOT_STARTED` literal in the two gateways).
- No baseline test run at `a506e17367`; "before this delta" rests on the diff.
