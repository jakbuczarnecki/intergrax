# ECS-S5-27-V3: third independent verdict on the Campaign B closure

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27; contracts C-DSP, C-AUD; evidence V-DSP, V-AUD; decision D-2).

## Revision and independence

- Verified revision: `a8b89f4d46bae3e855143a9d79cfd623efe7fada` (`origin/development`, PR 1775; `git switch -C ecs-s5-27-v3 origin/development`, `git rev-parse HEAD`; `merge-base --is-ancestor a8b89f4d4 HEAD` exit 0).
- The verifier is an agent session in the role independent-quality-auditor. It produced none of the checked material and wrote only this file. Git cannot separate producer and verifier (one author account); "independent" means that no producer text here is taken as a result. Controls changed one line uncommitted and were restored with `git checkout -- <file>`; `git status --short` printed nothing afterwards.
- No goal is open (`igx_goal status`: `bad goal id ''`), so no `test-claim` / `test-record` was possible. One pytest process per run, named files only, no `-n`, no `-p no:cacheprovider`, output redirected to `.tmp/session/*.log`, real exit codes.

## Verdict

**NOT ACCEPTED.** Accounting, reproducibility and the independent verdicts of the 19 settled rows hold. Three blockers fail the "real at HEAD / not work the campaign could do now" test (V3-2, V3-3, V3-4), and the product correction PR 1764 leaves a lab-posture path open (V3-1), so CF-NEXUSLOOP-POSTURE cannot close. All corrections are small.

## Clause table

| Clause | Result | Evidence |
|---|---|---|
| 13/13 W2 items accounted once | MET | Derived `ECS-S5-02..14` from the spec; the JSONL has exactly these 13 `w2_item` rows, each once (11 CLOSED, 2 EXACT_BLOCKER: S5-13, S5-14). |
| 12/12 WB accounted once | MET | Spec A.5 / the WB table: WB01..WB12; 12 `work_area` rows, each once, all EXACT_BLOCKER. |
| 51/51 findings accounted once | MET | Spec A.5 rows ECS-S5-15..26 give 51 ids, 51 distinct (grep of the spec table, `.tmp/spec_find.txt`); the set equals the 51 `finding_id` values of the JSONL (set equality true, 51 distinct). 15 CLOSED, 4 CLOSED_WITH_RESIDUAL_BLOCKERS (A2-047, A4-007, A4-025, A4-042), 32 EXACT_BLOCKER. Also in the file: 4 carried rows, 1 candidate outside the 51 (ECS-S5-19-C01), roles and tasks. |
| Every disposition independently verified | MET, qualified | All 19 settled rows name a verdict file that exists and supports the state: CONFIRMED (A4-044, A3-027, A4-026, A4-037, A2-009, A3-011, A7-021, A5-002), CONFIRMED_SCOPED (A5-003, A2-047, A4-007, A4-025, A4-042), REFUTED/accepted (A4-006, A2-049, A2-024, A6-007), PASS (A2-019, A5-012 in ECS-S5-24/INDEPENDENT_VERDICT_2.md). Scope is carried in the row and the record (record sections 4.4, 4.7, 340-345). DW3 is CONFIRMED only for A4-042 and A2-049 (and the N1 controls A3-011, S5-04, 08, 12); A5-002 (25 passed, 13 skipped) and A6-007 (no red control) are stated as CONFIRMED_SCOPED, with "not covered" text; no result is upgraded. Qualifiers: V3-5; CF-DW1-LOG-PATHS rests on a builder check only (disclosed). |
| Every exact blocker names owner and unblocking input | NOT MET | The fields exist on all 54 blocker objects. Three are not real or not exact at HEAD (V3-2, V3-3, V3-4); see the blocker table. |
| Dossier reproducible | MET | `build_campaign_b_closure.py --check`: exit 0, `OK: committed files equal the rebuild`. `test_ecs_s5_27_campaign_b_closure.py` passes in the run below. |

## Blockers checked

Checked against the repository (not only the text). "Real" = the stated missing input is still missing at HEAD.

| Row | Result | Evidence or what is wrong |
|---|---|---|
| A4-015 | OK | Rows 8 and 46 exist: `intergrax/runtime/events/store.py:57` and `intergrax/runtime/task_memory/store.py:54` are the `production_mode: bool = False` parameters of the resolvers. Options A/B and owner are a real decision; V2-2 stale text is gone. |
| A4-027 | OK | The five `tenant "lab"` sites exist at the stated lines (fastapi_router.py:23, :17, :17; tool_wiring.py:105; mcp/server.py:35). Reserved decision per site. |
| A4-007 / C01 | OK | `context_engine_resolver.py:29` calls `importlib.import_module(module_path)` with no allowlist. Security decision, Operator. |
| A1-021 | OK, wording | Register id EDER-F-0029 is in debt-register and checks; the roadmap claim is line 2020 (`ENTERPRISE-FREEZE-CONTROL-01`, `324ad07d6`). The text writes "relabel the claim EDER-F-0029 (roadmap line 2020)", conflating register id and roadmap line. Roadmap is an Operator-tier plan path, so the blocker is real. |
| A2-031 | OK | "FAIL retained" lines 575, 576, 2240, 2241 exist (651 and 710 carry "FAIL remains excluded/scoped"); roadmap edit is an Operator-tier path. |
| A2-023, A2-027, A3-019, A2-043, A5-010, A5-015, A2-030 | OK | Each needs a joint-revision, Operator-mode or CI run, or an owner decision on a named surface; the commands and files named exist (`tests/qualification/prod_q`, `ebh_7`). A3-019 and A2-043 were re-derived by DW3 per row and are consistent with their routes. |
| A4-020, A4-025, A4-034, A4-039, A4-045, A8-020, A7-007, A7-013, A7-028, A7-031, A8-006, A4-031, A4-040, A1-008, A1-012, A1-015, A2-051, A7-003, A7-037, A7-009 | OK | Owner decisions or reserved decisions; each names the missing artefact. A8-020: a test pins equal receipt ids for two tenants (`tests/unit/rag/document_loaders/test_legacy_runtime_document_tenant_scope.py:155`). Not campaign-doable. |
| ECS-S5-13 | OK, one open item | E4/E5 and the PostgreSQL contract tests are real. Its route says "verdict 3 verifies the R1 correction of LKW-2 and LKW-3": I ran the two test files (pass) but did not read the LKW diffs (V3-6). |
| ECS-S5-14, ECS-S5-15..21, 23..26 (work areas) | OK | Aggregates of the finding rows; owners and routes consistent with their findings. |
| **A4-042** | **FAIL (V3-3)** | The residual is "the CONFIG-X surface owner documents the residual `.env.example` values". `.env.example` lines 20-23 still set `pl`, `pl-PL`, `Europe/Warsaw`. Documenting them is an ordinary documentation edit in an ordinary path; it needs no Operator act, no decision, and no run. It is work the campaign could do now. |
| **ECS-S5-22 (WB08)** | **FAIL (V3-4)** | Owner is "orchestrator (role ...)"; the 24 items `ECS-S5-22-OWN-01..24` and the "memory module owner", "context engineering module owner" exist only inside the closure record, JSONL and builder (`grep -rln ECS-S5-22-OWN` over docs, governance and coordination: only these three files). No record outside the dossier creates the items or the owners; V2-4 already named the orchestrator's own work in WB08. |
| **CF-S5-36-BLOCKERS B1** | **FAIL (V3-2)** | B1 says "one unscoped production path existed ... may have changed this; it is not re-established here". The path `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py` is listed in `tests/qualification/roadmap_replay_x/_afs_w2_09_prod_delta.py:15` (batch `AFS_W2_09_PROD_DELTA_BATCHES`, imported by `_prod_delta_disposition.py:52`). A blocker whose current state the record says it did not check, and which a ledger entry suggests is already dispositioned, is not exact. B2..B6 are real (replay on the joint revision, FCS run, independent verification after B1-B3, roadmap text on an Operator-tier path, vacuous gate). |
| CF-NEXUSLOOP-POSTURE | See product findings | Its residual is this verdict. After it the residual changes (V3-1); it cannot close. |
| CF-DSN-IN-ARGV | Closable by this verdict | See product section. |

Blocks acceptance: V3-2, V3-3, V3-4. Wording only: A1-021 text, V3-5.

## V2 findings

| ID | State | Evidence |
|---|---|---|
| V2-1 | Resolved | `--check` exit 0; closure test passes (146 passed). |
| V2-2 | Resolved | A4-015 rewritten to rows 8 and 46; CF-NEXUSLOOP-POSTURE, CF-DSN-IN-ARGV, ECS-S5-13, A7-037 restated; PRs 1733, 1734, 1735, 1739, 1746, 1751, 1768, 1769 appear in the record (section 4.4, 4.7). PR 1766 is not in the record yet (this verdict supplies it). |
| V2-3 | Resolved | N1 verified by DW3 (controls repeated for A3-011, S5-04, 08, 12; S5-05 and S5-11 CONFIRMED_SCOPED, controls not repeated, and the record says so). |
| V2-4 | Partly resolved | Contradictions in A4-025, A4-047, A2-023, A3-019, A2-043, A2-027 are rewritten and consistent. Open: A4-042 (V3-3), WB08 (V3-4), CF-S5-36 B1 (V3-2). |
| V2-5 | Partly resolved | PR 1764 checks an explicit executor's router, retry engine and handoff coordinator. Its engine, UAEP executor and context manager are not covered (V3-1). |
| V2-6 | Resolved | PR 1764 pins the decision "a delegated child shares the Run of its parent" with tests (`test_sibling_children_share_the_canonical_run_and_stay_distinguishable`, ACP identity minting, adaptive routing key); they pass. I checked no consumer outside those tests. |
| V2-7 | Resolved | A4-042, A2-049 CONFIRMED and A5-002, A6-007 CONFIRMED_SCOPED in DW3; the record states each scope (lines 233-240, 260-263, 340-345). |
| V2-8 | Resolved | The builder scan covers `.log`, `.jsonl` and `.md` (line 2829); the revision binding of A2-024 (`ce8b857c1` only) is in its verdict row. |
| V2-9 | Resolved | `test_resumed_production_run_uses_the_production_collaborators` passes (production loop, pause, resume). |
| V2-10 | Open (INFO) | TRACE-X nodes r5 q04, r5 q05, r6 q02: not re-run here; the A4-015 text says the pins do not rest on TRACE-X. |

## Product findings

Revisions: PR 1751 `a546763ac` (R2), PR 1764 `abe5e85af` (R3), PR 1766 `d97743572` (R4), PR 1769 `8cdddbb7a` (P35). I read the product diffs of 1764, 1766, 1769 in full and the posture-contract and `AgentEngine` parts of 1751.

- **PR 1769 (P35).** `_restore_pending_context_assembly_event_id` replaces `ContextVar.reset(token)` with `set(token.old_value)`, valid in a child Context that inherited the parent's binding stack. `test_p35_parallel_context_binding.py` passes.
- **PR 1766 (R4).** `peek_pending_context_assembly_event_id` returns `""` only when the stack head belongs to another execution and an active execution id exists. Same-execution `asyncio.to_thread` and `create_task` helpers keep the id (tests at lines 333 and 358, pass). Revert control: the guard condition replaced by `if False:` gives exit 1, 3 failed, 11 passed (parallel tasks over an inherited binding; real parallel delegated children; child with another execution identity); restored. Not covered by any test and unverified here: a helper started with `loop.run_in_executor` or `threading.Thread` (no Context copy) sees an empty stack and an empty pending id, so it loses the id. This is not introduced by 1766 (INFO, V3-7).
- **PR 1764 (R3).** `GraphExecutor.production_mode` is `effective_posture(router, retry_engine, handoff)`; `NexusLoop(production_mode=True)` calls `require_production_collaborator` for an explicit `graph_executor`. Revert control: the `("graph executor", graph_executor)` entry removed gives exit 1, 2 failed, 7 passed (non-production router refused; no posture refused); restored.
- **PR 1751 (R2).** Tests pass (21 + 4 tests). The posture contract reads `production_mode is True` of the collaborator and does not define a second posture. I did not run a revert control for it.

**V3-1 (MEDIUM): a lab posture still reaches a production loop through an explicit executor.** Probe `.tmp/probe_v3.py` (an executor built as in R3's own test: production router, production retry engine, production handoff coordinator, no engine): `executor.production_mode = True`, `executor._engine._production_mode = False`, `executor._engine.uaep_executor.production_mode = False`, default `ContextManager` with no context engine. `NexusLoop(production_mode=True, graph_executor=executor, ...)` passes the new posture check (it fails later, at the attempt-lifecycle check, line 493, for an unrelated missing store). The loop's own composition refuses exactly this (`production_mode requires a context manager with a context engine and an LLM adapter`; its `UAEPExecutor` gets `production_mode=True`), so the explicit executor bypasses both a posture and a precondition. The routing stays production (the router decides the agent), so the leak is in the UAEP pipeline and context-manager posture, not in agent selection. No test covers it: R3's accepted-executor test builds an executor without an engine.

State consequences:

- **CF-DSN-IN-ARGV: may be closed by this verdict**, subject to the record update after V3-2..V3-4 are settled (the row alone does not depend on them). Evidence: `test_dist_scale_x_worker_dsn_not_in_argv.py` passes (28 tests incl. `test_no_worker_or_caller_passes_a_dsn_in_argv`, `test_worker_fails_closed_without_dsn_and_does_not_echo_values`, 12 seeded argv forms flagged, 3 clean forms accepted); seeded control: a temporary `zz_seed_dsn.py` in the scanned directory with `["--dsn", dsn]` makes the guard fail (exit 1, 1 failed, 27 passed), file removed. The guard scans only `tests/qualification/dist_scale_x/*.py` (the DIST-SCALE-X callers); I checked no other caller.
- **CF-NEXUSLOOP-POSTURE: may not be closed by this verdict.** V3-1 is the same defect class as POS-3 and V2-5 for the executor's engine, UAEP executor and context manager.

## New findings

| ID | Severity | Finding | Smallest correction |
|---|---|---|---|
| V3-1 | MEDIUM | See product section: explicit `GraphExecutor` with a lab `AgentEngine`, lab UAEP executor and default `ContextManager` is accepted by a production `NexusLoop` while reporting `production_mode=True`. | Pass the engine into `effective_posture(router, retry_engine, handoff, engine)` (the engine already carries `_production_mode` and checks its UAEP executor), require a context manager with engine and adapter, and add a seeded negative in `test_ecs_x_prodv_r3_posture_and_run_identity.py`; or record the engine and context manager as accepted limitation (D-2). |
| V3-2 | MEDIUM | CF-S5-36-BLOCKERS B1 is not exact: the record states it did not re-establish the unscoped path, and the path appears in `_afs_w2_09_prod_delta.py`. | Re-run the unscoped-delta check at HEAD once and state the result, or rewrite B1 to "path-exact disposition exists (AFS-W2-09, not independent replay); targeted replay missing". |
| V3-3 | MEDIUM | A4-042 residual (documenting `.env.example` values) is work the campaign can do now. | Annotate `.env.example` lines 20-23 as Polish example values (one ordinary commit), then the row is CLOSED; or cite the reason the value must stay an owner's decision. |
| V3-4 | MEDIUM | WB08 blocker: owner is the orchestrator; `ECS-S5-22-OWN-01..24` and the module owners exist only in the dossier. | Create the 24 items in the registry or plan (or one item with the 24 modules) with a named owner role present in `role_registry.yaml` or the master matrix, or rewrite the blocker to the single decision and the Operator as owner. |
| V3-5 | LOW | Stale JSONL strings: A3-011 `summary` and `residual_note` still say "no seeded negative" (N1 and DW3 supply it); A5-002 `summary` says "38 passed, 0 skipped" while DW3 saw 25 passed, 13 skipped (the record's later-evidence rows state the scope). | Regenerate those two strings from the later evidence. |
| V3-6 | LOW | ECS-S5-13: its route says verdict 3 verifies the R1 correction of LKW-2 and LKW-3. I ran `test_document_store_worker_in_flight_count.py` (pass); `test_slack_companion_active_work.py` and `test_injected_sync_runtime_ownership.py` were not found by name in this tree and were not run; I did not read the LKW diffs. | A later verdict reads the R1 diff, or the route drops the sentence. |
| V3-7 | INFO | A same-execution helper without a Context copy (`run_in_executor`, `threading.Thread`) loses the pending context-assembly id; untested, pre-existing. | One test or a one-line statement in R4's record. |

## Commands and exit codes

| Command | Exit |
|---|---|
| `git fetch origin development` | 0 |
| `git switch -C ecs-s5-27-v3 origin/development`; `git rev-parse HEAD` = `a8b89f4d4...`; `git merge-base --is-ancestor a8b89f4d4 HEAD` | 0 |
| `uv run python .../ECS-S5-27/build_campaign_b_closure.py --check` | 0 (`OK: committed files equal the rebuild`) |
| `uv run python -I -c ...` accounting (spec ids vs JSONL, counts, states) | 0 (51 = 51, sets equal; 13; 12; 15 / 4 / 32) |
| `uv run pytest tests/unit/runtime/nexus/test_ecs_x_prodv_r2_posture_corrections.py tests/unit/runtime/nexus/test_ecs_x_prodv_r2_production_paths.py tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py tests/unit/runtime/llm/test_ecs_x_prodv_r4_parallel_children_attribution.py tests/unit/runtime/nexus/test_p35_parallel_context_binding.py tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py tests/unit/queueing/test_document_store_worker_in_flight_count.py tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py -q` | 0 (146 passed, 83 s) |
| Revert 1764: `("graph executor", graph_executor)` removed from `nexus_loop.py`; R3 test file | 1 (2 failed, 7 passed); restored |
| Revert 1766: guard in `peek_pending_context_assembly_event_id` replaced by `if False:`; R4 test file | 1 (3 failed, 11 passed); restored |
| Seeded DSN control: `zz_seed_dsn.py` with `--dsn` argv in the scanned dir; DSN guard test file | 1 (1 failed, 27 passed); file removed |
| `uv run python -I .tmp/probe_v3.py` | 0 (prints the posture values above; the loop raises `AttemptLifecycleError` after passing the posture check) |
| `git status --short` after each control | clean |

## What I did not verify

- The independence statements inside the 19 verdict files (text only); the test results claimed by those verdicts and by DW1, DW2, DW3 (not re-run, except the files listed above).
- The truth of every blocker text against its source for rows I list as "OK" by reading (the rows named in the table were checked against the repository; the run-bound items A2-023, A3-019, A2-043, A2-030, A5-010, A5-015 were not run: Operator-mode or CI scope).
- The LKW-1..3 and R1 diffs (V3-6); the PRODV verdict findings beyond R2..R4; a revert control for PR 1751 and for the DSN worker's product code; runtime behaviour of a real production host composing an explicit executor.
- Whether PRs after `a8b89f4d4` or other PRs not named changed files cited by settled rows; `INDEPENDENT_VERDICT_2.md` V2-10 (TRACE-X red nodes) was not re-run.
- `tests/host/test_slack_companion_lifecycle.py`, live PostgreSQL, extras-dependent cells (gemini, langchain-ollama), `fastmcp`/`celery` gates; `igx_goal test-claim`/`test-record` (no goal).

VERDICT: NOT ACCEPTED
