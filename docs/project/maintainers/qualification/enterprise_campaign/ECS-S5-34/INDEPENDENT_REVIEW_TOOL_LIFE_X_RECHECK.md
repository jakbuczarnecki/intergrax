# ECS-S5-34: independent exact-revision re-review of TOOL-LIFE-X

| Field | Value |
| --- | --- |
| Specification | `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 |
| Earlier report | [`INDEPENDENT_REVIEW_TOOL_LIFE_X.md`](INDEPENDENT_REVIEW_TOOL_LIFE_X.md) (NOT ACCEPTED at `889c64e6e51f`, D-1 to D-6); unchanged |
| Reviewer | Claude Code `igx-implementer` sub-agent `a216a24a66603307a` (model `claude-sonnet-5-5`), spawned by campaign session `e2af64ac-611b-49de-b899-7441f8a30597` |
| Reviewed revision | `f3ae49ef4170dfcb3452483bccac1096dfdc1bcf` (merge of PR #1605) |
| Scope | The six defects, regressions of that fix, the F8 inventory, the changed architecture gate |
| Date | 2026-12-11 |
| **Verdict** | **ACCEPTED** (two LOW defects remain, R-1 and R-2) |

## Verdict basis

TOOL-LIFE-X is accepted at the reviewed revision. D-1 to D-6 are closed in code as the earlier report
stated them, the pinned 67-test F8 inventory passes, and no probe produced an unsafe effect: no call
executed after it was reported as not started, and no running call was reported as succeeded or
not started. R-1 and R-2 are LOW, end in refusal or delayed exit and are not mandatory blockers, so
TL15 holds. 15 tests in dependent areas fail identically with and without the fix; they are listed
below and are not part of the TOOL-LIFE-X inventory or its TL14 zero-bypass gates.

## Defects D-1 to D-6

`invoker.py` is `intergrax/runtime/nexus/tools/invoker.py`. Evidence is from the reviewer's own throwaway
probes outside the repository (real `RuntimeToolInvoker`, with and without the dependency boundary),
not from the pull request's description or tests.

| ID | Result | Evidence at the reviewed revision |
| --- | --- | --- |
| D-1 | Closed | Default pool (24 workers) saturated by 24 hung calls; call 25 returned `TIMEOUT` and never executed after release, on both paths. Keyed variant: never executed, the key is held uncertain and a replay raises `InvocationUncertaintyError`. Code: `future.cancel()` plus the start gate in `_submit_physical_attempt`. |
| D-2 | Closed | Redrive with a wrong output type: `TypeError` raised, `on_post_claim_exception(effect_may_have_started=True)` called once, no commit. Coordinator and admission were stubbed. |
| D-3 | Closed, gate not weakened | The only semantic change is one owner path: `runtime/nexus/engine/runtime_context.py` (now a three-line re-export) to `runtime/execution/agent_runtime_context.py`, which constructs the invoker at line 402. The assertion is the same expression and both entries are still required. The rest is formatting. |
| D-4 | Closed | A failing `bind_future` left the operation `UNKNOWN`, never `RUNNING`, with the worker running or queued, on both paths. The permit stayed held while the worker ran and was released after it; a queued call did not execute. |
| D-5 | Closed | Keyless side-effect failure after submit is `ABANDONED`; a read stays `TOOL_ERROR`; a submit failure stays `TOOL_ERROR` with no execution. |
| D-6 | Closed for `close()` | With a hung worker `close()` raised `RuntimeToolInvokerShutdownTimeoutError` after 30.0 s (default bound) on both paths; a later `close()` completed. Process exit is a separate limit, R-2. |

## Regression checks

| Question | Observation |
| --- | --- |
| Keyless side-effect failures now `ABANDONED` | Also applies to exceptions listed in the contract `error_mapping`, wrong output type and a handler `TimeoutError`: the mapped code is replaced. This matches the keyed path, which already abandoned these, and TL5. Intended tightening, not a defect; consumers of the replaced mapped codes were not audited. |
| `close()` raising after 30 s | `close_harness_host_runtime` collects the error and still closes the other resources. Queued callers get `ABANDONED` (side effect) or `TOOL_ERROR` (read) and their calls do not execute. A new invocation after the failed close returns `TOOL_ERROR` and does not execute. See R-1. |
| Already running timed-out call | It cannot be stopped and applies its effect later, on both paths. The caller receives `UNCERTAIN` certainty: `TIMEOUT` for a read, `ABANDONED` for a non-idempotent write (keyless or keyed). No success or `NOT_STARTED` is claimed. |
| Queued call that never started | Reported `UNCERTAIN` (`ABANDONED` for a non-idempotent write) although nothing ran; a keyed call then needs reconciliation. Conservative, not a defect. |

## Remaining defects

| ID | Severity | Location | Defect |
| --- | --- | --- | --- |
| R-1 | LOW, introduced by the fix | `invoker.py:307-330` (`with_idempotency_store`) | The boundary is handed to the replacement and then `self.close()` runs. If a call is still running after the drain bound, `close()` raises: the replacement is dropped, the old invoker is shut down but stays installed (`idempotency_runtime_overlay.py:22-27` never assigns), and the boundary stays `OPEN` with its thread alive after every later `close()`. Reproduced with a 0.3 s bound. Needs a host-supplied store, an invoker without a coordinator and a call hung at that moment; before the fix the same state blocked until the call returned. Every later call fails closed. |
| R-2 | LOW, residual of D-6 | `invoker.py:247` (`ThreadPoolExecutor`) | `close()` is bounded, process exit is not: the interpreter still joins pool workers. Probe: after `close()` raised, exit stayed blocked 15.0 s, until the hung worker was released. A thread cannot be killed; bounding this needs process isolation or an external supervisor. |

## Commands and results

Windows, `uv`, Python 3.12, no `-n`, explicit files only, in the reviewer's own worktree at the reviewed revision.

1. F8 inventory, the 12 files of section 5 of `TOOL_LIFE_X_R4_FINAL_ROOT_CAUSE_AND_PARENT_ACCEPTANCE_EVIDENCE.md`,
   `uv run --extra mcp pytest <files> -q -p no:xdist`: **67 passed**.
2. The other test files that use the invoker or are named `test_tool_life*` (waves A-E, L3-R1 to R10, wiring,
   the new regression file, the U5, U2, side-effect-boundary and W4-R1 gates, provider and policy dependents),
   same command: **814 passed, 15 failed, 2 skipped**.
3. The 14 files holding those failures at the parent revision `ff9a472b3`, in a separate worktree:
   **15 failed, 85 passed**; the sorted failure lines are identical.

The 15 failures are pre-existing and not repaired here. In `tests/unit/`:

- `autonomous_work/`: `test_uca6c_r5_canonical_tool_runtime` (1), `test_uca6c_r5_r2_strict_governance_composition` (1).
- `runtime/architecture/`: `test_adr3_imp_05_qualification_gates` (2), `test_ee_b3_c_hitl_misuse_abuse` (1),
  `test_ee_final_enterprise_execution_engine_certification` (1, execution-core drift since revalidation).
- `runtime/tools/`: `test_idempotent_invoker` (1), `test_pcm_side_effect_coordination` (3).
- `tools/providers/`: confluence, jira, rag, sandbox and workspace runtime-invoker tests (1 each).

Several stop on `active execution identity required`; those do not exercise the behaviour they name.

## Not verified

- TL10 and the PostgreSQL part of TL13: not run (no Docker under the Operator freeze, `psycopg` not installed).
- `test_tool_life_x_l3_physical_postgresql_qualification.py` was left out; it has no passing result at this revision.
- `test_parallel_semantic_batch_pattern.py` does not collect (`langchain_core` not installed) and was left out.
- Clauses of TL1 to TL15 untouched by the fix were not re-derived from code; they rest on the earlier report and the runs above.
- G-A07 production activation is outside scope.

## Limits of independence

- The reviewer did not write the code, the fix or the earlier report and changed no product or test code.
- It is an AI model session; sessions of the same model family may have implemented the program or the fix.
- The spawning session supplied the revision, the earlier report and example regression questions, not a verdict.

## Effect on records

No product code, test, requirement or qualification status was changed. This file does not by itself close
`EQOA-A2-001` or `EQOA-A2-002`, and does not discharge currency blocker B3.
