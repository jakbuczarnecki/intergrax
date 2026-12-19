# K1-F lane plan: test-suite hygiene and debt (AF-CLOSE)

This file is at the plan-mode path. Master plan section 5 names `agent-env/plans/af-close/K1-F.md`; the orchestrator may copy it there.

## Context

K1-F makes the G2.1 unit gate (`-m "gate and not no_ci"`) trustworthy: green, or every red dispositioned ENV/OUT with evidence. It also closes KR-13/14/15, KR-19/20, KR-26, KR-28, DEBT-04/05 (FIND-AF2-15) and the L3 PostgreSQL proof. Planning only; no code, no run. Read pin `development` `aabd3925c` (code read at `9f0a95836`, merged by `60a27cf3b`).

## Lane rules

- Implementation waits for GA.3 and `GO K1-F`. One ticket per batch (T-IGX-078+, numbers from the orchestrator), `Ref:` trailer, worktree `D:\Projekty\_wt\intergrax\<slug>`.
- One `uv run pytest` per batch under `D:/Projekty/_wt/_locks/pytest.lock` (check running pytest command lines, not the lock PID). A-F package modules need `--extra dev-unit-cert`.
- No skip, xfail, new `no_ci`, removed or weakened assertion. ENV only with evidence. The expected-red set only shrinks. No FRZ row is marked PASS.
- Test-side drift is fixed in the batch. A product defect is reported (`BLOCKED:`), not fixed, unless the batch names the product path.

## Baseline

**The optional gate measurement was not run** (the planning session was in plan mode). Figures below group `.tmp/session/af-g/gate-unit-4.log` (545 failed + 25 errors = 570 nodes, 24 groups; attributed to `bea81c492`, the log prints no SHA and almost no per-node messages). Post-K0.1 estimate 570 − 136 ≈ **434, static and unmeasured**; K0.1 claims at least 140 fixed (unverified), and newly gate-marked package tests add reds. B0 replaces these numbers.

| Lane | Groups (nodes) | Total |
|---|---|---|
| K0.1 (landed) | INV 136 | 136 |
| K1-A | B1 25, B2 10, B3 7, B4-PM 15, B4-TOOL 7, LKW 26, REL-HOST 32, ENG-ARCH 9 | 131 |
| K1-B | APP-ARCH 9, BND-GATES 14 | 23 |
| K1-C | APP-REG 37, APP-SEC 29 | 66 |
| K1-D | APP-TOOL 22 (triage) | 22 |
| **K1-F** | ENV-PG 19, IDCTX 6, AGT 4, PTT01 2, DOCS 37, SCAF 17, OBSDIAG-APP 20, APP-MISC 22, EVID-OBS 55, MISC 10 | **192** |

Only ENV-PG, IDCTX and part of AGT have a confirmed cause. The other groups are directory clusters, not root causes.

### K0.1: 21 pre-existing package reds (`04_failure_classification.md`, 315 s run; paths under `tests/unit/`)

The classification assigns all 21 to K1-A (WL-K1-A-04/10), but `K1-A.md` covers only the identity cause. This plan takes the other 14.

| N | Cause | Owner |
|---|---|---|
| 7 | no active execution governance identity (`invoker.py:750`) | K1-A (KR-04). `K1-A.md` B4 names only some of these files; the orchestrator must check `test_parallel_batch_pattern` and `test_pcm_side_effect_coordination` a2-a4. These tests currently prove nothing about coordination. |
| 2 | double `_CountingGovernancePort.authorize_tool` rejects `policy_context` | K1-F B1 |
| 2 | source-text assertion reads a re-export shim | K1-F B1 (retarget to the owning module, same strength) |
| 2 | strict production requires `reliability_profile.dependency_concurrency_admission` | K1-F B1 |
| 7 | `skill_profile required` (`applications/_shared/wiring.py:464`; fixture `uca6c_strict_worker_registry`) | K1-F B1 (fixture only; K1-D-06 maps its brief to the same cause, but its 22 nodes are other files) |
| 1 | descriptor test data lacks `authority_scope` | K1-F B1 |

The `--extra dev-ci` collection failure (`fastmcp`, `langchain_core`) stays with **K1-D** (wave-1 launch scope).

## Batches

### B0: baseline measurement and re-triage (WL-K1-F-13; evidence only, first)
- **Write set:** `.tmp/proof/af-k1f/baseline/` only.
- **Run:** `uv run pytest -m "gate and not no_ci" tests/unit -rfE --tb=short --junitxml=<dir>/gate.xml`, with `--extra dev-unit-cert`, in the background. The previous run took 53 min. K0.1 saw pytest hang after its summary and keep the lock: record pytest's real exit status separately, and report a hang instead of killing foreign processes.
- **Accept:** SHA, command, counts; every red node assigned to one cause and one lane; DF5 CI-smoke triplet (`test_diag_foundation_5_destructive_proof.py`) re-checked; B7 write sets fixed.
- **FRZ:** FIND-AF2-05/16 evidence. **Ticket:** none (no tracked edit).

### B1: confirmed test-side drift (WL-K1-F-14 + the 14 K0.1 reds)
- **Write set:** `tests/unit/runtime/architecture/test_gr10_r13_r4_production_governance_reliability_e2e.py` (`_identity_ctx` used 6 times, never defined or imported; reuse the sibling definition from `..._r13_r3`); `tests/unit/runtime/nexus/tools/test_gr10_r8_r1_*.py`, `test_gr10_r9_orchestration_mse.py`, `test_uca6c_r6_r5_5_h1_agent_pause_hardening.py` (or the module providing `_descriptor()`); `tests/unit/autonomous_work/uca6c_r5_r2_strict_fixtures.py` (give the fixture a real skill profile; do not drop the composition).
- **Test:** one pytest over these modules plus `suspended_operation/test_uca6c_r6_r5_9_r3_crash_windows.py` and `test_uca6c_r6_r5_5_agent_governance_pause_bridge.py`.
- **Accept:** 14 + IDCTX nodes pass; later drift test-side only. **FRZ:** FRZ-FRZ-03 (contributes).
- **After:** K1-A batch that touches the r13_r4 file (A-10).

### B2: named stale tests (KR-14, KR-28, KR-16)
- **Write set:** `tests/unit/applications/test_scenario_runtime_baseline.py` (EX-L-13 and the unnamed `trace_bridge.v1` node, identified from B0); `tests/acceptance/llm_routing/test_mid_run_budget_routing_e2e.py`, `test_production_metering_routing_e2e.py`, `test_concurrent_run_routing_isolation.py` (KR-28: `_create_base_llm_adapter` exists only in `intergrax.runtime.wiring.llm_resolver:231`; patch that module, and assert the patched factory is actually hit); `tests/integration/rag/document_loaders/test_fixture_dataset_ingestion.py` (pass `tenant_id`), `parsers/test_image_smart_document_handler.py`.
- **Test:** one pytest over the six files. **Accept:** named nodes pass with unchanged assertions. If EX-L-13 is a product defect: `BLOCKED:`.
- **Note:** the register gives KR-16 to PT-WB, the launch scope to K1-D, the work list to K1-F. Master plan "KR-16 pymongo" is register KR-17 (K1-D, not here). Confirm before GO.

### B3: AGT, PTT01, KR-03 proof (WL-K1-F-09/15/16)
- **Write set:** `tests/unit/agents/readiness/test_section_40_12_checklist.py`, `tests/unit/agents/test_boundary_demo_skill_resolution.py`, `test_reference_harness_strict.py` (2 reds at `dependency_attempt_boundary_composition.py:36`), `tests/unit/campaign_b/test_pt_t01_tracked_negatives.py` (after K0.1/K1-A: one wraps an invoker node), `tests/unit/agents/persistence/test_catalog_declarative_invoker.py` (handed over by K1-A; recheck).
- **Accept:** nodes pass; KR-03 collection proof recorded (fixed by `0202d3125`).

### B4: registry isolation and 076-A package G (WL-K1-F-12/01/03; KR-13, KR-15)
- **Step 0:** from B0 and ordered subsets (one process at a time), bisect to the polluting test for 14 COMPAT-X, `audit_ideal_13_1`, `test_harness_evaluation_wiring`; enumerate the KR-13 ids (register path `tests/qualification/platform_domain_completeness/` does not exist; search `tests/qualification/pdc_x`).
- **Fix:** snapshot/restore in the polluter's fixture with existing helpers: `reset_circuit_breaker_registry_for_tests`, `reset_default_online_evaluation_registry_for_tests`, `reset_security_defense_registry_for_tests`, `clear_event_kind_registry`, `isolated_catalog_registration` (`integrations/registry/catalog.py:43`), `tests/unit/llm_adapters/registry_state_test_support.py`. No new runner, no blanket autouse reset, no product change.
- **Write set:** polluter test files and their nearest `conftest.py`, named in the ticket after step 0. KR-13 non-order causes become B7 rows.
- **Test:** the combined ordered run that was red, then the same targets alone.
- **Accept:** both green; per `PLAN_T-IGX-076-A.md` package G, record tree SHA, gate result and package tests (including the two-OS-process queue and ledger tests); acceptance statuses unchanged. **FRZ:** FRZ-FRZ-03.

### B5: L3 PostgreSQL ENV proof (WL-K1-F-24)
- **Fact:** the 19 ENV-PG nodes fail closed through `require_tool_life_postgresql` (default `localhost:5434`, `ConnectionTimeout`). On this host the native service `postgresql-x64-17` listens on **5432**, nothing on 5434, no `INTERGRAX_*POSTGRES*` variable is set. The qualification target is the repo's `infra/docker/postgresql` (postgres:16.6, 5434); the Docker CLI is installed.
- **Preferred:** the Operator starts the existing repo compose service (not a migration), then one pytest over `tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py`. Alternative: Operator sets `INTERGRAX_POSTGRESQL_*` in the environment (never argv or logs) for a dedicated database on the native service; record that it is PostgreSQL 17, not 16.6.
- **Accept:** 19 pass, or an ENV record (service state, endpoint, exception type, SHA) with the proof still owed at G2.1. **No file edit.** K1-A's live PostgreSQL proof reuses the same instance.

### B6: DEBT-04/05 (WL-K1-F-11, FIND-AF2-15). After K1-C B2
- **DEBT-04:** the 13 PARTIAL rows (D1-R009/R015/R017, D2-R004, D3-R005/R018/R019, D5-R002, D6-R007/R010/R015, D7-R015/R022) each end fixed, N/A with evidence, or out of scope by OD (`MEP-AF2_v2.1.md`). Add the missing gate: all 13 ids present exactly once, zero PARTIAL. Today `NT-DEBT-04` only checks that the digest function exists.
- **Gate rule:** it lands only when it can be green. While rows are open, the batch delivers the disposition table with owners, not a red or xfail gate.
- **DEBT-05:** zero DEFERRED. Accountable: Operator (DP-37; no whole-row Path B). K1-F prepares one decision table; it decides nothing.
- **Write set:** `tests/unit/architecture/test_rw_gates_eval_digest_denied.py` (or a new sibling module), disposition table file named in the ticket. A script form and register edits go to K3 (WL-K3-10) / K4.
- **FRZ:** FRZ-DEBT-04, FRZ-DEBT-05.

### B7: triage batches (WL-K1-F-17..22), sized by B0
One ticket per group; split by root cause; test-side only; any product path escalates with named files.

| Batch | Group (nodes) | Scope |
|---|---|---|
| B7a | EVID-OBS 55 | `tests/unit/runtime/{architecture,capacity,diagnostics,events,observability}/**`, `tools/providers/observability/` |
| B7b | OBSDIAG-APP 20 | `tests/unit/applications/_shared/test_obs_diag_x2a_*`, `x2b_*` |
| B7c | APP-MISC 22 + MISC 10 | 11 files in `tests/unit/applications/`; 5 scattered modules |
| B7d | SCAF 17 | `tests/unit/scaffold/**`, 3 application scaffold modules; after K1-B |
| B7e | DOCS 37 | `tests/unit/docs/**` (13 files), token-optimization claims; content fixes go with K4 |

Exact node files are in WORKLIST Appendix A. Frozen-boundary and evidence guards are never re-pinned without an authorizing decision.

### B8: product-path rows (KR-19, KR-20, KR-26; late, before G2)
All reproduce first. Editing `intergrax/` triggers IIAC ACT-N11 until the post-G2 RB-2 rebind (no earlier rebind).
- **B8a KR-19:** real file `intergrax/runtime/observability/export_boundary.py` (register path `observability_otlp/` is wrong). It has bottom-of-file imports (`:269`, `:499`), consistent with a cycle; the cycle is not reproduced and the 2 strict xfails were not found statically. Break the cycle and remove any xfail that covers it. K1-B defers this cycle to K1-F. Test: `test_dep1*imports_provider_only_on_selection` in isolation and in suite order.
- **B8b KR-20:** run `tests/qualification/trace_x`, `test_audit_ideal_28_3_lkw_hybrid_daemon`, the `runtime_state_event_bus` and d4 LKW cases. Decide per node: stale registry (test-side) or product gap (named files, escalate). Never relax a model-call surface gate by allowlisting an unreviewed site.
- **B8c KR-26:** `verify_b5_publication_tree` (`platform/enterprise_audit/validators.py:207`, name check `:236-238`) expects `qualification_at_<TES>`. The disposition calls it a scoped limitation, not an OUT decision for ARCH-FREEZE. Recommendation: do not loosen the validator; first replay it on the FREEZE tree, then publish a conforming tree or record an explicit decision. Any change keeps `test_b5_publication_verifier.py` negatives. Callers: `publish_b5_evidence_bundle.py`, `mechanical_readiness_check.py`.

### Not scheduled
- **WL-K1-F-23** RW negative tests absent at HEAD (FIND-AF2-23; FRZ-BND-06, CTR-01/06, DEBT-02/03, EXE-02, PRD-08, REG-09, RPL-04, SEC-04/06, TEN-02/07, TYP-01/03/05): assign after GA.2; tests ship with the fixing row's lane, K1-F takes only the orphans.
- **WL-K1-F-10** register corrections (KR-04 cause/scope, KR-07/17/19 paths, KR-13 path, KR-03/18 state): K0.4 routing gives register bookkeeping to K4. K1-F hands over evidence; it does not edit `known_red_register.v1.json` or `KNOWN_RED_REGISTER.md`.

## Order

1. B0.
2. B1, B2, B3 (independent, one pytest at a time); B5 as soon as the Operator provides an instance.
3. B4.
4. B7a-c; B7d after K1-B; B7e with K4.
5. B6 after K1-C B2 and the rows' owning lanes.
6. B8, last K1-F product changes, before the K3 held-path guard and G2.
7. Re-run the B0 command at the G2.1 candidate (WL-K1-F-13, second pass).

Work list section 6 pairs B2 here with K1-C-02 and B8 with K3-05/K3-12; the write sets do not collide. At most 2 lanes write at once.

## Overlap check

| With | File or area | Rule |
|---|---|---|
| K1-A | `test_gr10_r13_r4_*e2e.py` (A-10 and IDCTX) | serialize; K1-A first |
| K1-A | `tests/unit/agents/**` (K1-A owns its B4 files and `conftest.py`) | B3 edits neither; after K1-A B4 |
| K1-A | 7 identity reds, `test_idempotent_invoker.py`, `test_declarative_hitl_acceptance.py` | K1-A only |
| K1-A | `test_catalog_declarative_invoker`, KR-04 register line, live PostgreSQL proof | handed to K1-F; register line goes on to K4 |
| K1-B | KR-19 cycle | K1-F |
| K1-B | `test_faudit_remediation.py`, architecture gates; scaffold group | not in K1-F write sets except via B7; check before B7d GO |
| K1-C | `test_rw_gates_eval_digest_denied.py` | K1-C B2 first (digest behaviour); K1-F owns inventory gate |
| K1-D | `skill_profile` cause; `dev-ci` collection | K1-F fixes only the uca6c fixture; K1-D owns APP-TOOL and collection |
| K3 | WL-K3-10 DEBT-04 guard; WL-K3-03 B5 check; WL-K3-08 vs compat_x/trace_x | one writer each: decide before GO; B4 and B8b serialize with K3-08 |

## Risks

- All K1-F counts are pre-K0.1 and static. B0 may merge, move or empty groups; B7 sizes are provisional.
- 161 nodes (DOCS, SCAF, OBSDIAG-APP, APP-MISC, EVID-OBS, MISC) have no established cause; some may be product defects, which expands product scope before G2.
- The order-dependency polluter is unidentified; bisection can be slow. A pytest exit hang can block the lock.
- Fixing the first error can expose later failures (uca6c fixture, identity-hidden coordination tests).
- DEBT-04 cannot be green until other lanes close their rows; DEBT-05 needs Operator decisions. Either can block G2.
- B8 and any B7 product fix move IIAC and EBH-7 pins; after G2 they are a stop condition.
- PostgreSQL 17 evidence may not be accepted for a qualification pinned to 16.6.

## Verification

Per batch: the listed pytest command, `uv run python -m scripts.governance.igx_gov ticket` (`--profile smoke` for B8), `verify_plan_approval.py`, independent REVIEW_PASS. Lane end: at the G2.1 run every K1-F node is absent from the red list or carries ENV/OUT evidence, and the red set is a subset of the B0 set.

## Open questions for the orchestrator

1. KR-16 (RAG loader tests): K1-F as in the work list, or K1-D / PT-WB?
2. Confirm that the 14 non-identity K0.1 reds move to K1-F, and that K1-A takes all 7 identity reds.
3. One owner each for the DEBT-04 gate (K1-F test or WL-K3-10 script) and KR-26 (K1-F B8c or WL-K3-03)? Recommended: K1-F for both. DEBT-05 stays with the Operator.
4. PostgreSQL for B5: may the Operator start the existing `infra/docker/postgresql` service (recommended), or use the native PostgreSQL 17?
