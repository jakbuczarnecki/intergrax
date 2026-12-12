# ECS-S5-15 (WB01) stage AUD: independent verification (V-AUD)

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-15 WB01, stage AUD only; contract C-AUD)

Findings: EQOA-A1-021, EQOA-A4-015, EQOA-A4-044, EQOA-A5-003, EQOA-A7-030.

Independence: the auditor did not produce the DES, EXE, EVD or DIS records. Probes were re-run from the preregistered command strings; conclusions below were re-derived from code, tests and diffs, not copied from `DIS_RECORD.md`. Checks that were not preregistered are labelled "NOT PREREGISTERED".

## 1. Revision and method

- Run revision under audit: `2409bd441f293d7c7a40f5885a7aee43c1597e66` (checked out in a separate worktree; git probes address the SHA explicitly).
- Producer branch head audited: `364dcb084f69b23462cc36b2f225093e52b6eb86` (PR 1490, now merged into `origin/development`).
- Platform: Windows, Git Bash (not WSL bash), `uv run pytest`, one pytest process at a time, no `-n`, targeted files only.

## 2. Preregistration integrity (step 1)

| Check | Result |
|---|---|
| `sha256(PREREGISTRATION.md @ aaf35c168)` | `59700129f4708b4249b92f9f19c722d3d2a7e985bf15215b9e195acb8d2f3608` (equals `PREREGISTRATION.sha256` and the value in `EXE_RECORD.md`) |
| `sha256(PREREGISTRATION.md @ 364dcb084)` | identical (file unchanged after the DES commit) |
| Order | DES commit `aaf35c168` committed 2026-12-10T18:33:24+01:00; the first commit holding any run output is `364dcb084` (18:47:46); `aaf35c168` is an ancestor of `364dcb084`. Run logs therefore post-date the preregistration. Process start times of the producer's local run are not recoverable from git; the P00 duration (459 s) and the 18:47 commit are consistent with a run started after 18:34. |
| Merge of development before the run | `0db6c7c37` (18:34:27) merged `2409bd441` into the branch. `git diff --name-only 98892d9f8 2409bd441` (DES base to run revision): 4 files, all under `docs/`, none outside `docs/` or `coordination/`. `git diff --name-only 0db6c7c37 2409bd441` lists only the two preregistration files, i.e. the merge brought in nothing but documentation. BENIGN, and recorded in `EXE_RECORD.md`. |
| Aborted WSL-bash first invocation | Recorded in `EXE_RECORD.md` (exit 128, `fatal: not a git repository`, no probe result produced, outputs kept untracked under `.tmp/proof/`). The untracked outputs are not in the repository, so the claim "no result produced" cannot be inspected; it is plausible (WSL bash cannot open a Windows worktree) and consistent with every probe having a single committed result. BENIGN, recorded; residual limitation: the aborted output is not auditable. |

## 3. Re-run of the preregistered probes (step 2)

Commands are the preregistered strings with `REV` = `2409bd441f293d7c7a40f5885a7aee43c1597e66`. The "digest" column compares the SHA256 of the re-run output with `EVD_MANIFEST.json`.

| Probe | Re-run exit | Record exit | Digest vs record |
|---|---|---|---|
| P01 git grep `324ad07d6` | 0 | 0 | MATCH `f74837f0...25fe40` (7885 B) |
| P02 git grep `production_mode ... False` | 0 | 0 | MATCH `9b8efbc0...0b61b` (6796 B; 46 hits, 33 files) |
| P03A `test_fc1_host_task_routing_posture.py` | 0 | 0 | not applicable (pytest timing text); 4 passed (72.44 s) |
| P03B git grep in `nexus_host_execution.py` | 1 | 1 | MATCH `e3b0c442...b855` (empty output) |
| P04A GR-10 diff vs `27af801` | 0 | 0 | MATCH `5186ded6...dcc65` (10125 B) |
| P04A_count removed-assert grep | 0 (count 5) | 0 (5) | MATCH `f0b5c2c2...a582a06` |
| P04B `test_gr10_gates.py` | 0 | 0 | not applicable; 24 passed (2.10 s) |
| P04C_stat GR-12 diff stat | 0 | 0 | MATCH `8ac7fdc6...5d4c4` (131 B) |
| P04C_count GR-12 removed-assert grep | 1 (count 0) | 1 (0) | count equal (0) |
| P05A grep decisions doc | 0 | 0 | MATCH `3602c1aec...acf` (9416 B) |
| P05B grep `re-audit` | 0 | 0 | MATCH `bb000ddb...317e` (709086 B) |
| P00 `test_iiac_activation_gate.py` | 0 | 0 | not applicable; 37 passed, 1 skipped (symlink creation unavailable) in 496.78 s |

All git probes reproduce the record byte for byte. The pytest probes reproduce the recorded exit codes and pass counts.

## 4. Per-finding verdicts (step 3)

Verdict values: CONFIRMED (producer disposition holds), CONFIRMED_SCOPED (holds with a correction or restriction named here), REFUTED (does not hold).

### EQOA-A1-021 (independent audit claimed with no audit artefact): CONFIRMED

- P01 re-run: 8 hits in 5 files: `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (L1989, L2010), `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (L352), `ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md` (L28, L49), `enterprise_debt_register/register.jsonl` (L29, `EDER-F-0029`), `tests/qualification/roadmap_replay_x/_historical_rows.py` (L68, L236). I read the hit lines: each is a roadmap row, checklist row, matrix row, register row or test fixture string; none is an auditor-authored record with a verdict. The roadmap row (L1989) is the claim itself ("Independently audited establishment ...").
- NOT PREREGISTERED: `git grep -l ENTERPRISE-FREEZE-CONTROL-01` at REV (name instead of SHA) returns roadmap, replay matrix, severity-rating shards, ECS-S3-05 disposition files, debt register and the same test fixture. No audit report. The P01 oracle's REFUTED branch is not met.
- Exact blocker accepted: missing input = an audit record for commit `324ad07d6`, or the owner's relabel of the row as documentation publication (`EDER-F-0029`); owner = ARCH-FREEZE program owner (as named by the finding). The relabel edits Operator-governed plan text and is correctly not done by the producer.

### EQOA-A4-015 (production_mode False reachability): CONFIRMED_SCOPED

- P02 re-run reproduces 46 hits in 33 files. Oracle (every hit shown lab/test-only by cited evidence) is not met; the disposition "exact blocker, status stays UNVERIFIED_HYPOTHESIS" is correct. No product defect is confirmed.
- Correction to the producer's wording ("no such contract ... was found"): the P02 probe cannot find a contract because it only greps assignments. NOT PREREGISTERED reads at REV show partial documentation exists: `intergrax/agents/defaults.py` (docstring: lab/scaffold harness constant), `AGENT_CREATION_GUIDE.md` L544 (lab/scaffold harness defaults, `harness_production_mode()`), `HARNESS_ENVIRONMENT.md` L239 (`LAB_STRICT_HARNESS`), and a TRACE-X P4 composition registry (`tests/qualification/trace_x/_trace_x_p4_production_composition_registry.py`) that pins `context_manager.py:239` ("Non-strict development assembly"), `uaep_assemble.py` and `graph_executor.py` by path. So the missing input is narrower than "a documented flag contract": it is a per-hit reachability classification covering all 46 hits (notably the hard-coded `production_mode=False` calls in `nexus_llm_plan_builder.py:31`, `nexus_plan_bridge.py:100`, `external_contractor_adapter_agent.py:138`, and the `graph_executor.py:261` fallback router), which no record contains.
- Blocker accepted with that narrowing. Owner: Governance owner and Execution Engine owner (as named by the finding).

### EQOA-A4-044 (host-task router ignores NexusLoop production_mode): CONFIRMED (disposition `ALREADY_CORRECTED_VERIFIED` holds)

- Judgement of the unregistered grep: preregistered Oracle B (a `production_mode` argument passed into `AgentRouter(` in `nexus_host_execution.py`) cannot be met as written, because the fix removed router construction from that file; P03B returned empty (exit 1, digest reproduced). The producer relied on an unregistered grep to bridge this. That reliance is a documented weakness of the DES (the oracle was written for the baseline code shape), not an error of the conclusion. The producer did label the grep as unregistered and did not hash its output.
- I replaced the unregistered grep with direct reads at REV (NOT PREREGISTERED, but verifiable): `nexus_host_execution.py:60` passes `_agent_router=nexus_loop.agent_router`; `nexus_loop.py:423` builds `AgentRouter(..., production_mode=production_mode, ...)` and `nexus_loop.py:652` exposes it (`return self._router`); `host_task.py` stores it as `_agent_router` and routes with `self._agent_router.route(task, ...)` (L254, L266). The finding's mechanism (a second router built with default `False`) no longer exists in the host-task path.
- Oracle A re-run: 4 passed. The negative test `test_host_task_rejects_non_production_state_agent_in_production_loop` asserts `pytest.raises(AgentRoutingError)` and `agent.runs == 0`; `test_host_task_execution_uses_the_loops_router` asserts `execution._agent_router is loop.agent_router` and the loop's `production_mode` for both values.
- Date check: the correction commit `8d4b5b37f` (2026-11-20) is after the finding baseline `258bbf6ab` (2026-11-15), where `nexus_host_execution.py:57` built `AgentRouter(` itself; so the finding was a true defect at baseline and is corrected at REV. Nothing is routed to COR.
- The `graph_executor.py:261` fallback `AgentRouter(..., production_mode=False)` is a different path (Nexus graph executor, used only when no router is injected); it is tracked under EQOA-A4-015, not this finding.

### EQOA-A5-003 (GOV-X1 gates rewritten, no weakening review): CONFIRMED_SCOPED, blocker CLEARED by this review (no weakening found)

Independent weakening review of `tests/qualification/governance/strategy/test_gr10_gates.py` between `27af801` and REV (the only intervening commit is `252f521ee`, B-REG-T). Both files hold 24 `def test_` functions at both revisions; `assert` token count rises 73 to 75. The five lines counted by P04A_count, one by one:

| # | Removed line | Nature | Verdict |
|---|---|---|---|
| 1 | `gr10_assert_current_docs_inference_ssot,` | import name, re-added in the sorted import block (diff shows it re-appearing as `gr10_assert_current_docs_inference_ssot,` after `gr10_architecture_remaining_gaps_slice`) | not an assertion; no weakening |
| 2 | `assert (` (`execution_strategy_from_capabilities(orch_req.capabilities) is ExecutionStrategy.ORCHESTRATION`) | reformatted to one line, same expression and operator | no weakening |
| 3 | `assert (` (`root_execution_operation_from_request(inference_req) is RootExecutionOperation.ROOT_INFERENCE`) | reformatted to one line | no weakening |
| 4 | `assert (` (`root_execution_operation_from_request(orch_req) is RootExecutionOperation.ROOT_ORCHESTRATION`) | reformatted to one line | no weakening |
| 5 | `assert policy_index < invoke_index` | replaced by `assert missing_gate_index is not None` plus `assert missing_gate_index < policy_index < invoke_index` | stronger (adds the fail-closed missing-gate raise before the gate call, before `_invoke`) |

The remaining diff hunks (import order, `_ENV_HOST`, `next(...)` and `_QUAL_DOC` line wrapping, new `_PRE_MODEL_GATE_COMPOSITION` path) are formatting or additions.

The producer's DIS says the diff "also removes `test_gr10_inf_premodel_scenarios_reference_inference_executor`". That is WRONG: it is a diff-hunk artefact. The function is present at REV (`def test_gr10_inf_premodel_scenarios_reference_inference_executor` at line 324); only its body was reflowed (two `next(...)` lookups joined to one line each); its three assertions (`allow.expected_status is QUALIFIED`, `deny.expected_status is QUALIFIED`, `_INFERENCE_EXEC.name in allow.pytest_node_ids[0]`) are unchanged.

Substantive change in `test_gr10_inference_executor_enforces_pre_model_before_provider_ast`: the old test looked for a top-level call `enforce_pre_model_before_structured_inference(...)` in `InferenceExecutor.execute` before `_invoke`. Commit `6700ff756` (PRE_MODEL gate port composed outside execution) moved that call out of `execute`. The new test follows the refactor: it requires (a) a top-level `if self._pre_model_gate is None: raise PreModelPolicyConfigurationError`, (b) a top-level `self._pre_model_gate(...)` call, (c) ordering `missing_gate_index < policy_index < invoke_index`, (d) no `RuntimePolicyEngine` / `PolicyEngine()` in the source, and (e) NEW: `build_structured_inference_pre_model_gate` in `structured_inference_pre_model_composition.py` contains a call to `enforce_pre_model_before_structured_inference`. I verified the code at REV matches: `inference.py:86-92` has the raise then the gate call, then `_invoke`; the composition builder calls `enforce_pre_model_before_structured_inference` at line 28. Invariants (pre-model enforcement precedes provider invocation; no direct policy engine in execution) are kept and the check of the enforcing call is preserved by (e). One narrowing: (e) does not check ordering inside the builder (a single `_gate` that only forwards), which is not an invariant of that builder.

GR-12 half: P04C reproduces 1 file changed (`test_gr12_a2_mandatory_cla04_composition.py`, 36 insertions, 11 deletions); I read the full diff: import re-sorting plus a new `_close_runtimes` fixture and its use in four tests (closing PRODUCT host runtimes). No assertion is removed or altered. 0 removed assertions, no weakening. The GR-12 file was not executed (preregistered as diff-only).

NOT PREREGISTERED but relevant: commit `252f521ee` states "13 source mutations rejected"; I ran two of my own in the run worktree and restored the file afterwards: removing the `self._pre_model_gate(...)` call from `InferenceExecutor.execute` makes the GR-10 pre-model AST test fail (exit 1, 1 failed); removing the missing-gate `raise PreModelPolicyConfigurationError` also fails it (exit 1, 1 failed). The gate detects both weakening mutations; the other 11 were not re-run.

Verdict: no weakening in GR-10 or GR-12 between `27af801` and REV; P04B (24 passed, re-run) shows the current gates hold. The blocker "independent weakening review of the removed GR-10 test and the GR-12 file change" is satisfied by this review and the finding can be dispositioned `REFUTED_NO_WEAKENING` (as the hypothesis stated: "no gate-weakening review located"; the review now exists). The disposition write-back belongs to COR/CLS, not to this record. Owner for the write-back: PDC-X D6 / ARCH-FREEZE.

### EQOA-A7-030 (audit obligations without owner, target SHA or date): CONFIRMED_SCOPED

- P05A and P05B reproduce byte for byte. The gap stands for the obligations that have not been performed, but the producer's blanket statement ("none ... owner, target SHA or date") is inaccurate in three places, found by reading the decision text:
  - SSOT-D2 (L379-395) names target SHAs (`215f82f855bd6ed5316c1c23f8d35ff076be3526`, `fcfd59e3727163a9e67d61498a293e6002d41159`) and the decision date 2026-11-07. More importantly, the obligation was PERFORMED: `enterprise_campaign/ECS-S4-02/AUDIT_REPORT.md` (V-AUD, merged as `76e3177a9` at 17:49 on 2026-12-10, before the run revision) audits exactly those two TRACE-X rows with verdicts row A ACCEPTED and row B ACCEPTED SCOPED (PASS_SCOPED, Redis variants unverified). The producer's search (`re-audit`, TOOL-LIFE-X focus) missed it. SSOT-D2 should be removed from the blocker.
  - SSOT-D3 (L401-417) names the lock `0046075484...` and the corrective `ddc8704457...` (SHAs present); it is a scoped operator acceptance with the independent audit obligation left open. I found no performed audit record for it (NOT PREREGISTERED: `git grep` for `0046075484|PROD-Q-P0` under `enterprise_campaign/` returns only ECS-S3-05 disposition rows). No owner, no audit date.
  - F-03 and F-04 are SKILL-X findings, not audit obligations: F-03 "ACCEPT as record debt", F-04 "roadmap scope note REQUIRED" (L148-149, L188-189). They have recorded dispositions; what is open is the F-04 roadmap scope note and the missing targeted L2 entry for F-03, both without owner or date.
  - DS-3 (L296-298): TOOL-LIFE-X re-audit authorised only after correction tickets for C-1/C-2 land and an exact post-correction SHA is pinned; no performed re-audit; no owner, SHA or date. Unchanged from the producer.
- Blocker accepted (owner and missing input are named: Operator and TOOL-LIFE-X / SKILL-X owners; post-correction pinned SHA, the Operator go for the re-audit, a fresh auditor session), with the correction that SSOT-D2 is closed by `ECS-S4-02` and the remaining open items are DS-3, SSOT-D3, F-03, F-04.

## 5. Other blockers: owner and missing input named (step 3, last sentence)

| Finding | Missing input named | Owner named | Verdict |
|---|---|---|---|
| EQOA-A1-021 | audit record or owner relabel | ARCH-FREEZE program owner | exact |
| EQOA-A4-015 | per-hit reachability classification (see above) | Governance owner and Execution Engine owner | exact after narrowing |
| EQOA-A7-030 | post-correction SHA, Operator go for re-audit, fresh auditor | Operator and TOOL-LIFE-X / SKILL-X owners | exact after removing SSOT-D2 |

## 6. Overall verdict

AUD verdict for WB01 at run revision `2409bd441f293d7c7a40f5885a7aee43c1597e66`: **PASS_SCOPED**.

- Evidence is reproducible: all 9 git probes reproduce byte-identical output digests including the unstored 709 KB P05B; pytest probes reproduce exit code and pass counts (P00 37 passed, 1 skipped; P03A 4 passed; P04B 24 passed).
- No confirmed product defect at the run revision; COR is N/A (the producer's routing holds), unless the Operator-side owners reclassify A4-015 hits after the classification is done.
- Corrections to the producer record (no change to routing): (1) the DIS statement that the GR-10 diff removes `test_gr10_inf_premodel_scenarios_reference_inference_executor` is wrong; (2) SSOT-D2 is already audited by `ECS-S4-02`; (3) the A4-015 "no contract" wording is overstated; (4) A4-044 Oracle B was unfit for the post-fix code shape and the unregistered grep was needed.
- Finding status after AUD: A4-044 corrected and verified; A5-003 no weakening found (blocker cleared by this review); A1-021, A4-015, A7-030 remain exact blockers.
- Limitations: the aborted WSL-bash outputs are untracked and not inspected; the run start time is inferred, not recorded.

## 7. What COR, DRV and CLS need

- COR: N/A for product code (no confirmed defect). Needed, if the Operator wants closure of the blockers: (a) a docs write-back of the A5-003 disposition from this record (owner PDC-X D6 / ARCH-FREEZE); (b) a correction of `DIS_RECORD.md` for the four wording corrections in section 6; (c) for A4-015, the per-hit classification (Governance owner and Execution Engine owner), which would need a negative or enumeration test if any hit proves production-reachable.
- DRV: revalidation is needed only if probed product paths moved. At current `origin/development` (`e693f17fe19d11742966769e6bf3fdb77e10414d`) the diff between the run revision and origin/development over the probed paths is empty:
  `git diff --stat 2409bd441 origin/development -- tests/unit/governance/test_iiac_activation_gate.py tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py intergrax/runtime/execution/nexus_host_execution.py intergrax/runtime/nexus/nexus_loop.py intergrax/runtime/execution/host_task.py intergrax/runtime/execution/inference.py intergrax/runtime/governance/structured_inference_pre_model_composition.py tests/qualification/governance/strategy tests/qualification/governance/gr12 docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` prints nothing.
  Whole product tree: `git diff --stat 2409bd441 origin/development -- agents intergrax` shows 4 files (66 insertions, 12 deletions): `intergrax/contracts/evaluation_contracts.py`, `intergrax/llm_adapters/providers/ollama_adapter.py`, `intergrax/runtime/architecture/golden_dataset_admission.py`, `intergrax/runtime/events/schema_guard.py`; none contains a changed `production_mode` line, and the P02 file count at `origin/development` is still 33. One dependency of the GR-12 test changed: `tests/unit/applications/task_control_product_host_test_support.py` (17 insertions); GR-12 was not executed by the producer, so this does not affect any recorded result. Conclusion: DRV is not triggered for the probed paths; `ECS-S4-02` (SSOT-D2) is the only new relevant evidence.
- CLS: may close the area only with an AUD verdict (this record) and, per finding, a verified disposition (A4-044, A5-003) or an exact blocker (A1-021, A4-015, A7-030). Historical area verdict FAIL stays preserved: P00 does not close any finding.
