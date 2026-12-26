# ECS-S5-34-TS: independent re-review of TOOL-LIFE-X and SKILL-X at a506e1736

| Field | Value |
| --- | --- |
| Specification | `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 |
| Reviewed revision | `a506e17367c579f60a3123702c3efc3cd94a66e7` |
| Deltas | TOOL-LIFE-X: `202c4e8b8c..a506e17367`; SKILL-X: `91a3b0bad3..a506e17367` |
| Previous records | [`INDEPENDENT_REVIEW_TOOL_LIFE_X_V3.md`](INDEPENDENT_REVIEW_TOOL_LIFE_X_V3.md), [`INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md`](INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md); not edited |
| Reviewer | Claude Code `igx-implementer` sub-agent (model `claude-sonnet-5-6`), started by an orchestrator session; wrote none of the code under review and changed no product code |
| Date | 2026-12-26 |
| **TOOL-LIFE-X verdict** | **ACCEPTED WITH RESIDUALS** |
| **SKILL-X verdict** | **ACCEPTED WITH RESIDUALS** |

**AI session, not an external audit.** OPD-116 counts this review for the internal acceptance of the final EC candidate only; it is no precedent for another revision.

**Limits of independence.** The reviewer is an AI session of the same vendor as the sessions that wrote the code, uses the same Git account, and read both previous reports. It is not a person or an external organisation.

`a506e17367` is not an ancestor of `origin/development` (`277d417a70` at review time). The verdicts concern `a506e17367` only. This record says nothing about DIST-SCALE-X, A2-001 or A2-002.

## 1. TOOL-LIFE-X

| Question | Answer at this revision |
| --- | --- |
| Can a call execute after it was reported as not started? | No such path found. After `close()` or a swap, admission is refused and no effect ran (probe; mutations M2, M6 caught). |
| Can a running or uncertain effect be reported as success or not started? | Not for a tool with declared side effects. One narrow exception for a tool without them: TS-1. |
| Can a claim be lost or taken twice? | No. With renewal forced to fail, the second caller got `InvocationUncertaintyError`, the first got `StaleClaimError`, one effect. With healthy renewal (lease 1 s, call 2.5 s; in-memory and SQLite) one effect, `COMPLETED`. |
| One owner of the boundary? | Yes for the single production caller of the swap (mutation M1 caught). See TS-2. |
| Is `close()` bounded? | `close()` raises after its bound with a hung worker. Process exit still waits (R-2). |
| Does cancellation reach every path? | Targeted tests pass; mutation M12 (interrupted wait classification) caught. No gap found by reading. |
| Fail closed on a missing rule or port? | Yes: a side-effecting tool with no applicable rule and no port is refused (M9 caught). |
| Tenant kept? | Yes: run tenant is set from state (M11 caught); cache, harness, HITL and memory tools take the wired tenant; records and secrets are confined to it; sandbox and CodeCraft refuse a foreign run tenant. |

**Earlier items.** D-1 to D-6: still closed (their tests pass). R-1: still closed. **R-2**: confirmed (hung tool, close raised, process exit at 51 s for a 40 s hang); it is the limitation accepted by OPD-105. **T-1: closed** (the V3 mutation is now caught by `test_dependency_attempt_boundary_drain_idle_predicate.py`). V3 F-1: the no-rule, no-port case is now refused. V3 F-2: a fail-closed legacy-key guard was added (read only; Redis not run).

**Provider delta.** No weakened check, tenant bound or error path found by reading. Stronger: tenant binding, secret values never returned, CodeCraft security scan without a scanner now fails.

## 2. SKILL-X

The skills delta is 7 files: a handoff operation store port, a bundle manifest guard, a thread-safe bootstrap, and secret-tool wording.

| Item | State |
| --- | --- |
| D7 | Open. A `SkillHandoffOperationStore` port exists; the default is still in memory. The port has `contains` and `record`, no atomic claim. |
| D8, D9 (OPD-106) | Unchanged: the lifecycle service is constructed only under `testing_support/`; the evidence sink defaults to `None`. |
| O1 (OPD-107) | Unchanged: no code change to catalog and installed skill pinning. |
| Generic prompts (OPD-108) | Unchanged in nature. Two secret-skill prompt files were reworded. |
| R7 | **Closed**: the closure note now says "D7 availability (not D7 durability) and the D9 mechanism". |
| R8 | Open: no `NOT_COMPOSED` mark exists; the closure note states this. |

## 3. Findings

| Id | Severity | Where | Failing scenario | Origin |
| --- | --- | --- | --- | --- |
| TS-1 | LOW | `intergrax/runtime/nexus/tools/invoker.py:1658-1688` | A tool with `side_effects=False` performs work in its handler and raises the public `DependencyAttemptExecutionBoundaryClosedError` (for example from a nested boundary). The result says `NOT_STARTED` although the handler ran. With `side_effects=True` the result is `UNCERTAIN` (safe). Proven by probe, with and without a boundary. Classification is by exception type only. | EC: `9c43199e99` (ECS-S5-42-P16, #1906). Also on `origin/development`. |
| TS-2 | INFO | `invoker.py:319-359`, `360-372` | A second `with_idempotency_store` on an already retired invoker returns a replacement with no dependency boundary (the production builder refuses `None`). The only caller is `runtime/nexus/agents/idempotency_runtime_overlay.py`. Concurrent swaps sharing one boundary: by reading only. | By reading, same at `202c4e8b8c`. |
| TS-3 | INFO | `invoker.py` retry loop | A dependency release failure after a successful execution can lead to a retry under a retry-safe contract. By reading only. | Release failure path exists at `202c4e8b8c`; the bounded-wait variant is new in the delta. |
| TS-4 | INFO | `tools/providers/records/service.py`, `tools/providers/platform/service.py` | Records and secrets written earlier under unprefixed keys are not visible to tenant-scoped contexts after upgrade. A migration note, not a bypass. | New in the reviewed delta. |
| SK-1 | LOW | `intergrax/skills/` | R8, unchanged. | Before the delta. |
| SK-2 | LOW | `intergrax/skills/handoff_operation_store.py`, `host_lifecycle.py:120-131` | D7: after a restart a default host does not recognise a replayed operation. Must be closed with D8/D9 before a host composes the lifecycle verbs (OPD-106 trigger). | Before the delta. |
| SK-3 | INFO | `intergrax/skills/registry/factory.py:34-58` | A bundle whose registration unregisters another bundle's skill passes the manifest guard silently (probe). Added and replaced skills are refused. | New guard of #2219 (`a49ce3dd0f`); not a regression. |
| SK-4 | INFO | `skills/execution_binding.py:134`, secret skill manifests and prompts | Manifest and prompt text changed without a version bump. A persisted manifest or instruction pin for these two skills should then mismatch and be refused. By reading only. | In the reviewed delta. |

No finding blocks acceptance.

## 4. Commands and results

All `uv run --no-sync pytest -p no:xdist -q`, one area per run.

| Files | Result |
| --- | --- |
| `tests/unit/runtime/nexus/tools/`: `test_tool_life_x_*`, `test_runtime_tool_invoker_*`, `test_ecs_s5_42_*`, `test_ecs_s5_39_opp_no_rule_no_port.py`, `test_afs_w3_22_p23_autonomy_human_required.py` | 234 passed |
| Boundary (`runtime/resilience/test_dependency_attempt_*`), ledger and claim tests in `runtime/tools/`, `queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py` | 186 passed, 1 `RuntimeWarning` (never-awaited coroutine) |
| `external_operations/test_tool_life_x_*`, `test_gate_a_*`, `qualification/harness_01/test_harness_01_w2_r6*`, `agents/test_runtime_context_lifecycle_r6b.py`, the R4 production-entry e2e | 186 passed |
| Architecture side-effect boundary and certification, platform unification, UCA-6C canonical tool runtime, protected-work admission, declarative invoker, claim coordination and replay | 61 passed |
| 20+ SKILL-X files under `tests/unit/skills/` (recheck and independent-review defects, batches B-E, host lifecycle, isolation, factory, pinning, resolver, gates) and `pdc_x/d1/test_d1_skill_lifecycle.py` | 241 passed |
| ME16 host wiring, ME15 composition e2e, skill adapter, boundary demo, PLG-07 gate, two prompt registry files | 32 passed |
| Provider tests: cache, codecraft, harness, hitl, platform, records, tenant binding, observability, jira, confluence, rag, sandbox, speech | 191 passed |
| Workspace tools plus 2 skill probes | 7 passed |
| Own probes `.tmp/session/s5-34-ts/test_probes.py` (not committed) | 8 passed |

The 7 tests that V3 recorded as failing at both revisions (UCA-6C, certification drift, confluence, jira, rag, sandbox, workspace) all pass here. No run of this review had a failing test.

**Mutations** (temporary, each file restored with `git restore`): M1 swap keeps boundary, M2 start gate off, M3 (T-1) drain predicate, M4 no renewal thread, M5 refusal always `NOT_STARTED`, M6 close does not stop admission, M9 no-rule refusal removed, M10 admission on first attempt only, M11 run tenant not overridden, M12 broken wait always failed: all caught. M7 and M8 remove one of two redundant SQLite guards and survive, as expected; removing both guards (expired-lease renewal; live-lease redrive) is caught.

## 5. Not run

- Redis idempotency store against a live server or a fake (no server, no `fakeredis`); renew, redrive Lua and legacy-key guard were read only (OPD-112).
- `test_redis_idempotency_ledger_live.py`, live infrastructure qualification (PostgreSQL, MCP host).
- Research and legal application composition tests that need `qdrant_client`.
- Broad suites, gate profiles, CI, qualification runs.
- No baseline run at `202c4e8b8c` or `origin/development`: nothing failed.
- Provider diffs were read for checks, tenant and error paths, not line by line.
