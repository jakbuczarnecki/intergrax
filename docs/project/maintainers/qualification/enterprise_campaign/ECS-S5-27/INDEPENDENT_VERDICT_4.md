# Independent verdict 4: Campaign B closure record (ECS-S5-27)

## Revision and independence

- Fixed revision under review: `65338a36bdff5943dd4535dfab10ea2a8efa6eb0` (PR 1811, development).
- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, item ECS-S5-27.
- I wrote none of the record, the builder, R1 to R5 or the product changes judged here. Scope of this file: this verdict only; no product, record or test file was changed (every red control below was undone with `git checkout --`, `git status --short` clean after each).
- This verdict supersedes `INDEPENDENT_VERDICT_3.md` for the findings V3-1 to V3-7.

## Verdict

**NOT ACCEPTED.** The accounting is correct and most dispositions are verified, but the record contains one wrong measurement (V4-1), one stale row that still claims an undelivered correction (V4-2), one claim about the tree that is only true for the gate scope (V4-3), and two Operator-confirmation gaps (V4-4, V4-5). All are small; none needs product code.

## Acceptance clauses

| Clause | Result | Basis |
|---|---|---|
| 13/13 W2 items, each once | ACCEPTED | ECS-S5-02..14 = 13 rows in `CAMPAIGN_B_CLOSURE.jsonl`, each once (11 CLOSED, 2 EXACT_BLOCKER: S5-13, S5-14). |
| 12/12 WB areas, each once | ACCEPTED | WB01..WB12 = 12 rows, each once (all EXACT_BLOCKER). |
| 51/51 findings, each once | ACCEPTED | Specification A.5 rows ECS-S5-15..26 give 51 distinct ids; equal to the 51 `finding_id` values. Master matrix unchanged since its publish commit `8ad8aa733` (240 rows). Builder `--check`: exit 0. |
| Every disposition independently verified | NOT ACCEPTED | V4-1, V4-2, V4-3, V4-4, V4-5 below. Dispositions that I did verify with a red control: A4-031, A4-040, A4-042, ECS-S5-13 LKW-2/LKW-3, CF-DSN-IN-ARGV, V3-1/V3-7 (section "Verified"). |
| Every exact blocker names owner and unblocking input | ACCEPTED WITH REMARKS | 53 blocker objects read (32 EXACT_BLOCKER findings, 2 W2, 12 WB, 4 carried, 1 candidate, 2 residual parts). Each names owner, revision, missing input and a route. Remarks R-5, R-6, R-7. |
| Dossier reproducible | ACCEPTED | `build_campaign_b_closure.py --check` exit 0, "OK: committed files equal the rebuild". |

## Blocking findings

| Id | Sev | Where | Finding | Smallest fix |
|---|---|---|---|---|
| V4-1 | MEDIUM | `CAMPAIGN_B_CLOSURE_RECORD.md` section 4.7 table line 383 (B1), row CF-S5-36-BLOCKERS, builder text | B1 says "2 unscoped production paths" (`intergrax/applications/harness/app.py`, `applications/lab_application/host/main.py`). The function `historical_evidence_invalidation_violations` returns one violation per tier root (it keeps only `unscoped[0]`, `_prod_delta_disposition.py:561`), so "2" counts roots, not paths. I listed the real sets with `_prod_diff_paths` minus `REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS` (script `.tmp/b1.py`, exit 0): `intergrax` 119 diff paths, 29 unscoped; `agents` 0; `applications` 19 diff paths, 2 unscoped (`governed_contractor_application/.env.example`, `lab_application/host/main.py`). That is 31 unscoped paths, among them `development_serving_guard.py`, `unwired_queue_worker_refusal.py`, `promotion_authority.py`, `sandbox/unconfigured_manager.py`, `business_agent_deploy_wiring.py`, `unconsumed_profile_value_admission.py`. B1 stays a blocker (the direction is right), but the stated input and the "name the path-exact rows" owners are incomplete. | State 31 unscoped paths (list them, or say "29 under intergrax, 2 under applications, 0 under agents") and that the function reports the first per root; owners: the delivering items of each path name the rows. |
| V4-2 | MEDIUM | record lines 163, 293, 294, 400, 425, 595 and builder text; row CF-NEXUSLOOP-POSTURE | The row still says "R5 not delivered, no record exists", "verdict 4 reads R5 ... Execution Engine owner delivers R5" and keeps CLOSED_WITH_RESIDUAL_BLOCKERS. R5 is delivered (PR 1811, `65338a36b`, record `ECS-X-PRODV/corrections_r5/RECORD.md`) and I verified it (section "Verified", V3-1). The row also lacks PR 1811, PR 1800 and PR 1809 in the merged-since lists. | Rewrite the row: V3-1 and V3-7 settled by PR 1811 and verdict 4; state CLOSED; drop the owner and the residual (the LOW swap path R-1 is a remark, not a blocker); fix line 400 (V3-1) and line 425 ("no verdict yet"); add the three PRs; regenerate the builder. |
| V4-3 | MEDIUM | record text for A4-040 (builder, "the tree has eight direct uvicorn.run sites", AF-PKG2-D02 wording); `AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md` | Pinned count is correct only for the gate scope (`intergrax`, `applications`): 7 real call sites plus the scaffold template string at `intergrax/scaffold/new_application.py:694` (the doc counts 8, the gate pins 7). In the tree there are 4 more direct `uvicorn.run` calls, outside the gate roots: `proof_infrastructure/{controlled_change_approval_service,controlled_governance_approval_service,controlled_project_status_service}/__main__.py:26` and `controlled_security_status_service/__main__.py:23`. The older gate `test_g01_direct_serving_count.py` scanned `agents` and `scripts` as well; the new one dropped them. Not a defect of the guard; the claim "complete in the tree" is wrong. | Record: "complete for `intergrax/` and `applications/`; four proof-infrastructure call sites are outside the gate and not classified", or classify them. Doc: say 7 call sites plus 1 template string. |
| V4-4 | MEDIUM | rows A4-031 (AF-PKG2-D01) and A4-040 (AF-PKG2-D02) | Both decisions are transcriptions relayed by an orchestrator, not Operator-written (`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` lines 363 to 377). D01 is a requirement change (partial hosts stop; reserved D-4), D02 is reserved (D-3). The record routes the Operator only "if verdict 4 finds it insufficient". I find it insufficient for the authority, not for the code. | Keep the code part CLOSED (verified); name one Operator confirmation of each transcription as the residual, owner Operator, input "confirm D01 and D02 as transcribed or amend". |
| V4-5 | LOW to MEDIUM | row A2-049 (CLOSED, "Not covered: none") and A2-027; AF-PKG2-D07 | D07 (Q-T01-01) accepts a known detector-scope miss for NT-04b and NT-07 and names A2-027 and A2-049. A2-049 is closed with "none not covered", and the record counts 0 accepted limitations. The two statements conflict, and D07 is a transcription of a reserved D-2 acceptance. | State the D07 known miss in A2-049 (and A2-027), and an Operator confirmation of D07 if the record relies on it; or state that the record does not rely on it. |

## Remarks (not blocking)

| Id | Sev | Item |
|---|---|---|
| R-1 | LOW | `GraphExecutor`: assigning `executor._engine = <production engine>` after init changes the posture read, but the `AgentExecutor` inside `_strategy_router` stays bound to the original lab engine (probe: executed engine is the production one: False), so a production loop accepts it. Private-attribute mutation. Fix: read posture from the engine bound in the router, or build the router lazily. |
| R-2 | INFO | A wrapper engine that declares `production_mode` and `uaep_executor` while delegating to a lab engine, and a subclass overriding `production_mode`, are accepted: the contract is declared-only (accepted limitation, D-2 if the Operator wants it recorded). |
| R-3 | LOW | An explicit production UAEP executor without a context engine is accepted at build but fails closed at run (`UAEPBlockedError`, `uaep_executor.py:384`); the loop's own composition refuses at construction. |
| R-4 | LOW | A4-042: `GlobalSettings.default_timezone` has no consumer in `intergrax/`; the `.env.example` comment says consumers take the values as fallbacks. Language, locale and region do have consumers. Defaults en, en-US, en-US, UTC are read at import (`settings.py` lines 35 to 41), so the comment block is true. Row can be CLOSED once the record is regenerated. |
| R-5 | LOW | A1-021: the record says relabelling roadmap line 2020 "needs no Operator act". `governance/merge_policy/protected_paths.yaml` has no entry for `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, which supports the record; but B5 of CF-S5-36 calls the roadmap an "Operator-tier path". Use one statement for both (I found no protected entry). |
| R-6 | LOW | The campaign could close now, as ordinary record edits: A1-021 (relabel or file the audit record), A2-047 (FRZ-CTL-01 wording), A7-013, A2-031 (annotate the roadmap lines), A4-047 (declaration), once an owner is assigned. They wait for owner labels that have no actor in `role_registry.yaml` (roles: orchestrator, implementer, reviewer, independent-quality-auditor). Owners such as "DUP-X owner", "Memory domain owner" are program labels; verdict 3 accepted them, I keep that, but the record should say the orchestrator assigns them. |
| R-7 | LOW | WB08: the 20 derived module owners. 2 context modules are placed by `intergrax/context/` (EAC-DOM-016 path prefix) and the label "Context Engineering owner" in row A4-031: sound. 18 memory modules cite A4-029/A4-030 and EAC-DOM-015, but the EAC-1 row cites one memory path, so 17 are placed by package name. That is the inference the record refuses for the 3 `runtime/context` modules ("inferred by tier"). Use one standard. The 4 unowned modules (`runtime.context.citation_chain`, `context_drift_monitor`, `context_golden_harness`, `default_ucl_reference_reader`) match `DISPOSITION_RECORD.md` line 19; the 24-module count matches; the dropped `ECS-S5-22-OWN-01..24` ids are explained in `MODULE_OWNERS.md`. |
| R-8 | LOW | LKW-2: an event refused during drain is logged and dropped (no redelivery); the in-flight count starts at handler entry, not at transport acceptance. |

## Verified (per check)

| Check | Result |
|---|---|
| 1 Accounting, builder, matrix | As in the clause table. |
| 2 V3-1 to V3-7 | V3-1 settled by PR 1811 (code read: `GraphExecutor.posture_gaps` now covers router, retry engine, handoff coordinator, agent engine, UAEP executor, context manager; `AgentEngine.production_mode`; `require_production_collaborator` names the gaps). Red control (removing the UAEP and context manager entries): 3 failed. V3-7 pinned by `test_helpers_without_a_context_copy_see_an_empty_pending_id_not_a_foreign_one`. V3-2 (B1): measured count wrong, V4-1. V3-3, V3-4 (WB08, A4-042) settled; V3-5 stale strings not re-found in the regenerated record. V3-6 settled (LKW diffs read, below). |
| 3 A4-031 | Pass; red control (`if False and ...` at `uaep_executor.py` ~384): 3 failed. Closable, with V4-4. |
| 4 A4-040 | Pass; red control (`if False and execution_mode is ExecutionMode.STRICT` in `development_serving_guard.py`): 3 failed. Count: V4-3. |
| 5 A4-042 | R-4. |
| 6 ECS-S5-13 | LKW-2 (`slack_companion/companion.py`: `_guarded_handle`, `stop_intake`, `in_flight_count`, `wait_idle`, registered in `app.state.queue_active_work_sources`) and LKW-3 (`colocated_worker.py` `_drain(claim_slot_held)`: handover never reaches zero, `finally` releases) are sound. Red controls: 3 failed, 2 failed. The row's own blocker (E4, E5 Operator decisions, PostgreSQL contract tests) stays real; the sentence "verdict 4 reads LKW diffs" must go. |
| 7 CF-DSN-IN-ARGV | 28 passed; seeded control (`["--dsn", dsn]` in a scanned file): 1 failed; file removed. No other DSN-in-argv in the repo. Closure supported. |
| 8 WB08 | R-7. |
| 9 PR 1809, PR 1800 and others | PR 1800 (`a75edf37c`): strict UAEP and NexusLoop use `UnconfiguredSandboxSessionManager` when `production_mode`; the record has no sandbox posture row for UAEP, only A4-031 and ECS-S5-08 (composition refusal tests); add to the CF-NEXUSLOOP-POSTURE merged-since list (V4-2) and to B1 (`unconfigured_manager.py` unscoped, V4-1). PR 1809 (`74d5e8e7c`): the host now composes the durable security audit trail (`security_audit_trail`, tenant-scoped bootstrap) for a product host with the flag on; durability is that of the single evidence store, not an external anchor. It narrows E4 of ECS-S5-13 (EX-D6-01 / F-D6-02) but does not close it: E4 asks for a durable backend with an external anchor or an accepted "stated host duty" text; the row text should cite PR 1809 and say what is still missing. |
| 10 Blockers | All 53 read. Owners can act, except where an owner label has no actor (R-6). A4-031, A4-040, A4-042 name "verdict 4" as input and close with this verdict (A4-031, A4-040 keep the Operator confirmation, V4-4). CF-NEXUSLOOP-POSTURE closes (V4-2). |
| 11 PR 1778 rows | D01 (A4-031): Operator confirmation needed. D02 (A4-040): needed. D07 (A2-027, A2-049): needed if relied on (V4-5). D03 (W-10, AF-PKG2 retention) and D10 (docs batch, 29 files, 3 digests lost): not rows of the 51; no confirmation needed for the record. D05/Q-WB-03, D06, D08, D11, KR-43, PR1727: no row of the 51 names them in the record; I did not find a row whose disposition rests on them. |

## Commands and exit codes

| Command | Exit |
|---|---|
| `uv run python -m scripts.governance.build_campaign_b_closure --check` (builder under `enterprise_campaign/ECS-S5-27`) | 0 |
| `pytest tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py -q` | 0 (15 passed) |
| same, red control (UAEP and context manager entries removed from `posture_gaps`) | 1 (3 failed, 3 passed) |
| `.tmp/probe_v4.py` (posture attacks) | 0 |
| `pytest tests/unit/agents/test_uaep_executor_context_assembly_posture.py -q` | 0 (4 passed) |
| same, red control | 1 (3 failed, 1 passed) |
| `pytest tests/unit/architecture/test_afs_w3_23_serving_classification.py -q` | 0 (14 passed) |
| same, red control | 1 (3 failed, 11 passed) |
| `pytest applications/local_workspace_application/tests/hosting/test_slack_companion_active_work.py .../test_injected_sync_runtime_ownership.py -q` | 0 (10 passed); red control 1 (3 failed) |
| `pytest tests/unit/queueing/test_document_store_worker_in_flight_count.py -q` | 0 (4 passed); red control 1 (2 failed) |
| `pytest tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py -q` | 0 (28 passed); seeded control 1 (1 failed) |
| `.tmp/b1.py` (unscoped path sets for B1) | 0 |

## What I did not verify

- CI, Operator-mode runs and any run of the heavy suites (EBH-7 directory, full replay): not run, not claimed.
- The 15 CLOSED findings other than A4-042 and the 11 CLOSED W2 items were checked for accounting and state, not re-run one by one.
- Truth of the transcriptions in the register (only the Operator can confirm them).
- Operator-mode semantic matrix run (A5-010); PostgreSQL contract tests (A-05).

## Smallest path to ACCEPTED

1. Correct B1 (V4-1) and rewrite the CF-NEXUSLOOP-POSTURE row to CLOSED with the PR list (V4-2).
2. State the A4-040 count scope (V4-3).
3. Name the Operator confirmations of D01, D02 and, if relied on, D07 (V4-4, V4-5).
4. Regenerate the builder (`--check` must stay exit 0) and a verifier reads the rewritten rows.

VERDICT: NOT ACCEPTED
