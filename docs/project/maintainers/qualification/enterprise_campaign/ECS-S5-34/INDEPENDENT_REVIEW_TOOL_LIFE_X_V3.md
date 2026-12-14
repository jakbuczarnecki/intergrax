# ECS-S5-34-V3: independent re-verification of TOOL-LIFE-X at 202c4e8b8

| Field | Value |
| --- | --- |
| Specification | `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 |
| Last accepted record | [`INDEPENDENT_REVIEW_TOOL_LIFE_X_RECHECK.md`](INDEPENDENT_REVIEW_TOOL_LIFE_X_RECHECK.md) (ACCEPTED at `f3ae49ef4170dfcb3452483bccac1096dfdc1bcf`, residuals R-1, R-2); unchanged |
| Reviewed revision | `202c4e8b8c16e0e4d6d3c71981e16563f4fe5826` (`development` after PR #1861); `f3ae49ef` is an ancestor (`git merge-base --is-ancestor`, exit 0) |
| Reviewer | Claude Code `igx-implementer` sub-agent (model `claude-sonnet-5-5`), isolated worktree on branch `ecs-s5-34-v3`; the harness did not expose a host session id to the reviewer |
| Date | 2026-12-13 |
| **Verdict** | **ACCEPTED WITH RESIDUALS** (R-1 closed; R-2 unchanged, LOW; two new LOW observations; one test gap) |

## Verdict basis

The TOOL-LIFE-X acceptance still holds at `202c4e8b8`. Every run named in the order is green except
7 failures that fail identically at `f3ae49ef` (pre-existing, listed below). The lifecycle-affecting
changes since `f3ae49ef` are three: the shared terminal-classification helper in `invoker.py` (#1795), the
R-1 hand-back in `with_idempotency_store` (#1861), and the acquire/shutdown race closure in the dependency
attempt boundary (#1817). My own probes found no call that executed after it was reported as not started,
no running or uncertain effect reported as success or not started, no lost or duplicated claim in the
exercised paths, one owner for the boundary at every observed point, and bounded `close()`. R-1 is closed.
R-2 (process exit joins a hung worker) is unchanged. D-1 to D-6 are still closed. No mutation of a
lifecycle line in the invoker, the boundary error mapping or the SQLite migration lock survived; one
mutation of the boundary drain predicate did (T-1).

## Independence limits

- The reviewer wrote none of the code, the fixes or the earlier reports and changed no product code or test.
  Product files were edited only for mutations and restored with `git checkout`; `git status` was clean afterwards.
- It is an AI model session; sessions of the same model family may have implemented parts of the program
  or the earlier reports. The ordering session supplied the revision, the earlier record and a candidate
  file list, not a verdict. PR descriptions and test names were treated as claims.
- Probes are throwaway scripts under `.tmp/probes/` (not committed) using the real classes.

## Changed set and classification

`git diff --name-only f3ae49ef 202c4e8b` lists 208 files under `intergrax/` (and many docs, tests, governance
files outside this scope). I did not read every file. I filtered `intergrax/` hunks (whitespace ignored) for the
lifecycle vocabulary (deadline, retry, idempotency, uncertain, abandon, cancel, close, shutdown, permit,
boundary, unknown, timeout, lease, claim), read every hit in the files below and classified the rest by
reading their diff head. Files with no hit and no tool-surface role are not listed.

| File | Change | Lifecycle? | Reason |
| --- | --- | --- | --- |
| `runtime/nexus/tools/invoker.py` | #1795 `_record_physical_failure_terminal` merges three copies of the terminal classification; #1861 hand-back | Yes | Terminal classification (cancel, uncertain, failed) and swap ownership. Probed and mutated. |
| `runtime/resilience/dependency_attempt_execution_boundary.py` | #1817 `_active_acquire_calls`, `_pending_acquire_terminals`, mapping of shutdown cancellation to `...ClosedError`, drain waits for both | Yes | Permit ownership, close, drain. Tests and mutations run. |
| `runtime/tools/sqlite_idempotency_store.py` | #1755 schema migration under `BEGIN IMMEDIATE`; rest is typing and formatting | Yes (schema open only) | Claim and completion SQL is textually unchanged apart from line wrapping; the migration lock is mutation-tested. |
| `distributed/providers/redis_idempotency_store.py` | #1813 tenant part of the Redis key is escaped (`%`, `:`); rest is typing | Yes | Changes which key holds a claim for tenant ids containing `:` or `%` (F-2). Redis tests not runnable here. |
| `runtime/execution/agent_runtime_context.py` | imports hoisted to module level; provenance requires a non-blank `agent_id` | No | Invoker construction and ownership (`build_production_runtime_tool_invoker`, `tool_invoker_close_on_context_close`) unchanged; architecture gates for the file pass (10 passed). |
| `applications/_shared/harness_host_runtime.py` | security audit trail wiring (a plain dataclass), `policy_bundle` argument | No (PR 1852 part is covered below) | The audit wiring holds no thread or connection; `close_harness_host_runtime` is unchanged. |
| `applications/_shared/declarative_tool_wiring.py`, `scenario_runtime_baseline.py`, `runtime/nexus/agents/catalog_declarative_invoker.py`, `acp_uaep_shim.py`, local workspace `factory.py` and `model_runtime_proof/runtime.py` | PR 1852: policy bundle carried | No lifecycle; authorization | See the PR 1852 section. |
| `runtime/nexus/tools/canonical_tool_dispatch.py` | formatting only | No | Line wrapping of two messages. |
| `runtime/nexus/tools/tool_loop.py`, `tool_selection.py`, `plan_context_invocation.py` | pinned skill prompt instructions go through the Context Engine; `resolve_bound_skill_execution` | No | Prompt composition before tool selection; no invoker, deadline, retry or idempotency code. |
| `runtime/execution/runtime.py`, `deadline_scope.py`, `deadline_authority/projection.py`, `child.py` | cancellation-only protected-work admission bound when no deadline resolver exists; child budget narrowing; imports | Adjacent | The invoker only reads the bound port (`invoker.py:1599`) and refuses with `NOT_STARTED` at entry (`:364`), before the claim (`:1293`) and before submit (`:2186`); these call sites are unchanged. More roots now refuse a cancelled task before start, which is the safe direction. |
| `runtime/nexus/execution/graph_executor.py`, `nexus_loop.py`, `uaep/uaep_executor.py`, `retry/retry_engine.py`, `handoff/coordinator.py`, `posture_contract.py` | production posture checks, refusing sandbox stand-in | No | `retry_engine` retries agent routing, not tool calls; none touches deadline, idempotency or permits. |
| `queueing/providers/document_store/colocated_worker.py`, `applications/_shared/queue_active_work.py`, `fastapi_core/.../in_flight_adapter.py` | queue in-flight accounting moved and corrected | Adjacent (queue, not tool call) | Claim-slot hand-over in `_drain`; outside the tool invocation path. Not verified beyond the suites run. |
| `runtime/execution/budget/*`, `delegated_execution/*`, `compensation_side_effect.py`, `sqlite_decision_checkpoint_persistence.py`, PostgreSQL adapter, stage approval, memory stores, doctor | budget accounting, correlation, other persistence | Not TOOL-LIFE-X | Outside the invoker, the dependency boundary and the tool idempotency stores; not read in depth. |

## Results per safety property

Method: my own probes with the real `RuntimeToolInvoker`, `DependencyAttemptExecutionBoundary` and
`InMemoryIdempotencyStore` (real worker thread held on an `Event`), plus the test runs and mutations below.

| Property | Result |
| --- | --- |
| No call executes after it was reported as not started | Holds. Start gate `_start_within_deadline` and `future.cancel()` intact; mutation M3 (gate disabled) is caught by `test_d1_worker_picking_up_an_expired_attempt_does_not_execute`. The protected-work admission refusal happens before claim and submit. |
| No running or uncertain effect reported as success or not started | Holds. #1795 changes structure only: one helper in place of three copies, same order (cancel, then uncertain, then failed). The call on the cancellation path that the second copy lacked before is now shared: `_cooperative_cancellation_requested` is now also consulted when `future.result()` raises in the attached-boundary branch. That is the same classification the other two branches already used. Mutation M4 (always `mark_failed`) is caught by 2 F8 tests. |
| Idempotency claim neither lost nor duplicated | Holds for the exercised paths. SQLite claim SQL is unchanged and the migration lock is mutation-tested (M7). Redis key change: see F-2 (reading only). |
| Boundary and permits have exactly one owner | Holds. After a failed swap the old invoker owns the boundary (probe A, case B); after a successful retry the replacement owns it and the old reference is `None` (probe R). Mutations M1 and M2 (the two hand-back lines) are both caught. |
| Close is bounded | Holds: `close()` raised after the 0.3 s bound in all probes. Process exit is not bounded (R-2). |

## R-1: `with_idempotency_store` (fixed in #1861)

Probe `.tmp/probes/r1_probe.py`, exit 0, bound set to 0.3 s, one worker held on an `Event`:

| Case | Observation |
| --- | --- |
| A. Failed swap with a hung call | `RuntimeToolInvokerShutdownTimeoutError` after 0.3 s. The old invoker still holds the boundary; boundary lifecycle `OPEN`; an acquire and complete succeeds; no outstanding attempt or permit. After the worker returns, a later `invoker.close()` completes, the boundary reaches `CLOSED` and refuses a new acquire. Thread count equals the baseline (`['MainThread']`). |
| Retry after the failure | Once the worker returned, a second `with_idempotency_store` succeeded; the replacement owns the boundary, the old reference is `None`, the boundary works and `replacement.close()` closes it. |
| B. `replacement.close()` itself raises | The failed-swap `ShutdownTimeout` is replaced by the new exception (original kept as `__context__`). Ownership is already restored before that call, so the old invoker still owns and later closes the boundary; the replacement has no pool threads and no boundary reference. No leak. |
| C. Invoker without a boundary | Same raise; nothing new is owned by the replacement; later `close()` completes. |

The ownership assignment precedes `replacement.close()`, so no failure of that call can orphan the boundary.
Case B is only reachable by a replacement that has in-flight calls or a failing pool shutdown; a freshly built
replacement has neither. After a failed swap the old invoker stays installed with its pool shut down (queued
calls cancelled), so new submissions on it fail until it is closed; this is by code reading, not probed (see
Not verified). R-1 is closed.

## R-2: process exit joins a hung worker

Unchanged. `ThreadPoolExecutor()` is still at `invoker.py:247`. Probe `.tmp/probes/r2_probe.py`: after `close()`
raised, a worker held for 40 s kept the process alive for a total wall time of 49 s (control with a 0.1 s
worker: 10 s), so exit waited for the worker. Severity LOW, as before.

## D-1 to D-6

| ID | Result | Evidence |
| --- | --- | --- |
| D-1 | Closed | Start gate and `future.cancel()` present (`invoker.py:1954-1960`, `:2016-2024`, `:2097`); `test_d1_*` (2) pass; mutation M3 caught. |
| D-2 | Closed | `test_d2_redrive_output_validation_failure_settles_the_claim` passes (set e). |
| D-3 | Closed | Invoker construction is still in `runtime/execution/agent_runtime_context.py` (`:424`); `test_ee_final_arch_tool_side_effect_boundary.py` and the U3 closure test pass (10 passed). |
| D-4 | Closed | `bind_future` failure path unchanged (`invoker.py:2013-2018`); `test_d4_*` passes. |
| D-5 | Closed | `test_d5_keyless_side_effect_failure_after_submit_is_abandoned` passes; helper mutation M4 caught. |
| D-6 | Closed for `close()` | `test_d6_*` (2) pass; probe: `close()` raised after the bound. Process exit is R-2. |

## PR 1852: policy bundle in the declarative catalog invoker

1. Carried only when the port is composed: `declarative_tool_wiring.py:98-102` passes
   `policy_bundle if meaningful_side_effect_authorization is not None else None`. Mutation M8 (always pass the
   bundle) is caught by `test_non_strict_composition_without_the_port_drops_the_bundle_and_refuses_side_effect_tool`.
2. The ACP shim copies the bundle only when the invoker has one and the context has none
   (`acp_uaep_shim.py`). Mutation M9 (overwrite) is caught by `test_host_policy_bundle_never_overwrites_an_existing_bundle`.
3. No product caller newly runs a side effect without authorization that was refused before: the only product
   construction of `CatalogDeclarativeToolInvoker(` is the builder above (`git grep`). Residual: see F-1.
4. The three PR test files ran after its last commit: 44 passed with the PR 1861 files (run b+c).

## Findings

| ID | Severity | Finding |
| --- | --- | --- |
| F-1 | LOW | `CatalogDeclarativeToolInvoker.policy_bundle` is a public field. Built directly with a bundle and without the side-effect port (probe `.tmp/probes/pr1852_probe.py`, exit 0), a side-effecting tool that no rule names passes the declarative gate, and the canonical check returns silently when `production_mode` is false (`invoker.py:852-862`); without the bundle the same tool was refused with `not_configured` (also probed). Production mode still refuses without the port. Only the builder gates the bundle on the port, and no product code builds the object directly; the PR's own test records that the "no matching rule" default is an Operator decision. Recommendation: enforce the port in the dataclass or document the invariant. |
| F-2 | LOW (reading only) | `redis_idempotency_store._ledger_key` now escapes `%` and `:` in the tenant part. For tenant ids containing either character the key changes, so a claim or completed record written under the old key is invisible after the change (a re-execution is possible across the upgrade). Keys of other tenants are unchanged. The change closes a cross-tenant key ambiguity, so it is probably right; no migration or note was found. Not run: the `redis` package is not installed. |
| F-3 | LOW (test gap) | Mutation M5 survived: removing `_active_acquire_calls` and `_pending_acquire_terminals` from the `drain_and_close` idle predicate changes no test result in the two boundary test files (46 passed). The new counters guard a race that no deterministic test pins. |
| F-4 | INFO | #1861 replaces the `ShutdownTimeout` error with the replacement's own error if `replacement.close()` raises (cause kept as context). Safe for ownership. |
| R-2 | LOW, unchanged | See above. |
| Pre-existing | not repaired | 7 tests fail at both revisions (below). |

## Tests

Windows, `uv`, Python 3.12, explicit files, no `-n`. The first command of each set is the real exit code
of pytest (read from `.tmp/session/tasks/<name>.task.json` or run plainly).

| Set | Files | Result |
| --- | --- | --- |
| a | the 12 F8 files of section 5, `uv run --extra mcp pytest` | exit 0, **67 passed** (46.18 s) |
| b+c | the 3 PR 1852 files, `test_runtime_tool_invoker_swap_drain_failure.py`, harness_01 w2 r6 r1/r2/r3 invoker files, one run | exit 0, **44 passed** (7.12 s) |
| d | boundary and composition tests, 12 files of the earlier failure areas (the earlier record names 12 files, not 14), tool selection, plan context, HITL tool loop, tool loop integration, SQLite idempotency integration | first attempt exit 2 (collection error: `redis` not installed, so `test_redis_idempotency_store.py` was dropped and the set rerun once); rerun exit 1, **7 failed, 190 passed, 1 skipped** |
| d base | the 7 failing node ids at `f3ae49ef` in `D:/Projekty/_wt/intergrax/v3-base` (removed afterwards) | exit 1, **7 failed**, same ids |
| e | `test_tool_life_x_independent_review_defects.py`, `test_tool_life_x_c0_no_boundary_submit_failure_terminal.py`, terminal lifecycle invoker, swap drain failure, SQLite schema race, harness r2 | exit 0, **35 passed** |
| f | the two architecture gates for D-3 | exit 0, **10 passed** |

The 7 failures (identical at `f3ae49ef`, not on the repaired side; several stop on `active execution identity required`
or a not-configured side-effect authorization):
`test_uca6c_r5_canonical_tool_runtime::test_runtime_success_via_production_composition`,
`test_ee_final_enterprise_execution_engine_certification::test_ee_final_enterprise_no_execution_core_drift_since_revalidation`,
and one `*_via_runtime_invoker` or retrieve test each in confluence, jira, rag (`test_rag_retrieve_diagnostics_include_graph_trace_fields`),
sandbox and workspace. The earlier record listed 15 failures by area, not by node id. All 7 are in
areas on that list. The other 8 (`uca6c_r5_r2`, `adr3_imp_05` x2, `ee_b3_c`, `test_idempotent_invoker`, `pcm_side_effect_coordination` x3) pass now;
I did not attribute them to a commit.

## Mutations

Each applied, run, restored with `git checkout`.

| ID | Mutation | Tests | Result |
| --- | --- | --- | --- |
| M1 | #1861: drop `self._dependency_attempt_boundary = transferred_boundary` | swap drain + harness r2 | caught (1 failed) |
| M2 | #1861: drop `replacement._release_dependency_attempt_boundary_ownership()` | swap drain | caught (1 failed) |
| M3 | D-1: disable the start-deadline gate | 3 tool-life files | caught (1 failed) |
| M4 | #1795: helper always `mark_failed` | 3 files + F8 remediation | caught (2 failed) |
| M5 | #1817: drain predicate without the two new counters | boundary + composition | **survived** (46 passed) |
| M6 | #1817: re-raise the private `_AcquireAbandonedBeforeDelivery` | boundary + composition | caught (1 failed) |
| M7 | #1755: no `locked_schema_migration` | schema race + SQLite integration | caught (1 failed) |
| M8 | PR 1852: bundle carried without the port | 3 PR files | caught (1 failed) |
| M9 | PR 1852: shim overwrites an existing bundle | 3 PR files | caught (1 failed) |

## Not verified

- TL10 and the PostgreSQL part of TL13 (no Docker, no `psycopg`); `test_redis_idempotency_store.py` (no `redis` package). The Redis key change is read, not run.
- Behaviour of the old invoker after a failed swap for new calls (code reading only).
- The side-effect authorization port end to end with a real port; I ran the PR's tests and my own gate probe only.
- Races in the #1817 boundary change beyond the shipped tests (M5 shows they are not pinned).
- The 208-file changed set was classified by keyword filter and partial reading; budget, delegated execution, queue and persistence files were not read in depth.
- `igx_goal test-claim` and `test-record` were not used: this session has no goal record (`igx_goal status`: bad goal id).
- G-A07 production activation and the qualification replay are outside this review.

## Effect on records

This record changes no qualification status and no requirement; that stays with the Operator. No product code,
test, governance file or other record was changed. No file in the repository pins the file list of this
directory (`git grep` for the directory name and for glob or `iterdir` use found only prose links), so no pin was updated.
