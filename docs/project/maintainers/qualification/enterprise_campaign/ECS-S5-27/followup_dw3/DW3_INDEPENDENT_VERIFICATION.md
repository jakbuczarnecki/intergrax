# ECS-S5-27-DW3: independent verification of the open Campaign B items

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27; contracts C-DSP, C-AUD; evidence V-DSP, V-AUD).

## Revision and independence

- Revision: `95d52d25491897d35192b83449efb4b1b38cff2c` (`git fetch origin development`, then `git switch -C ecs-s5-27-dw3 origin/development`; `git rev-parse HEAD` after the switch). Every run below is at this HEAD with a clean tree, except the revert controls, which changed one line uncommitted and restored it with `git checkout -- <file>` (`git status --short` printed nothing afterwards).
- Verdict source: `INDEPENDENT_VERDICT_2.md` of open PR 1760 (`git show FETCH_HEAD:...` after `git fetch origin ecs-s5-27-v2`), findings V2-3, V2-4, V2-7.
- Independence: this session produced none of the checked material and wrote only the files of this directory. The orchestrator designated it as independent-quality-auditor for A2-023. Git cannot separate producer and verifier (one author account); "independent" means that no producer text here is taken as a result.
- The closure record, summary and builder were not changed. Item ECS-S5-27-R2 folds these results in.
- No `igx_goal test-claim` / `test-record`: no goal is open for this session (`igx_goal status` answers "bad goal id ''"), so the claim could not be made. Every run was one pytest process at a time, named files only, no `-n`, no `-p no:cacheprovider`, no Operator-mode variable. The 27-file run exceeded two minutes and went through `igx_bounded.py run --name ecs-s5-27-dw3c --limit 1800` in the background.
- Environment gaps seen (not repaired, not installed): `google.genai`, `langchain_core`, `langchain_ollama`, `ollama`, `qdrant_client`, `celery`, `fastmcp` are absent from the project environment. A row that needs one of them is reported as not run.
- Run excerpts without local paths: `DW3_RUN_EXCERPTS.txt`. Rows: `DW3_RESULTS.jsonl`.

## 1. N1 (PR 1733): CONFIRMED_SCOPED

Record read: `followup_n1/FOLLOWUP_N1_RECORD.md` (base `a66187466`).

| Command | Exit | Result |
|---|---|---|
| `uv run pytest` over the 9 named files of N1 (`tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py`, `tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py`, `tests/unit/applications/test_wb_import_allowlist.py`, `tests/unit/distributed/contracts/test_kv_durability_attestation.py`, `tests/unit/skills/test_skill_execution_pinning_durability_guard.py`, `tests/unit/applications/test_fc2_sandbox_composition_fail_closed.py`, `tests/unit/applications/test_a4007_caller_import_refusal.py`, `tests/unit/applications/test_a4007_certification_import_refusal.py`, `tests/unit/runtime/security/test_rw_supply_fail_open_set.py`) -q | 0 | 126 passed, 13 skipped |

The 13 skips are exactly the N1 list: 6 anthropic (`:229`), 5 langchain-ollama at `:479` (the new `importorskip` guard), 2 langchain-ollama at `:707`. This reproduces N1's "52 passed, 13 skipped" for that file plus the other 8 files.

Revert-and-fail controls repeated by me (one uncommitted line each, then the named test, then `git checkout -- <file>`):

| Item | Reverted line | Test file | Exit | Red result |
|---|---|---|---|---|
| A3-011 | collector `node.func.id == "hasattr"` -> `"hasattr_disabled"` in the test file | `test_frz_typ04_vectorstore_reflection_gate.py` | 1 | 1 failed, 7 passed: the new seeded test `test_hasattr_gate_flags_a_seeded_hasattr_dispatch_in_a_fixture_package` |
| ECS-S5-04 | `import_allowlist.py:74` `if not allowlist.permits(path):` -> `if False:` | `test_wb_import_allowlist.py` | 1 | 4 failed, 4 passed (nt_wb_18, 20, 21, 22) |
| ECS-S5-08 | `sandbox_wiring.py:84` `if env_root:` -> `if True:` | `test_fc2_sandbox_composition_fail_closed.py` | 1 | 2 failed, 5 passed (`..._without_explicit_root_raises`, `test_strict_lab_side_effect_tools_require_explicit_root`) |
| ECS-S5-12 | `quota.py` malformed budget returns 0 (a `return 0` inserted after `except ValueError:`) | `test_rw_supply_fail_open_set.py` | 1 | 4 failed, 6 passed (`test_sup_10a_malformed_quota_denies[ten, 1e3, ' ', 12abc]`) |

Each red count equals N1's. After each restore the tree was clean.

Result per N1 item:
- A3-011 seeded negative: CONFIRMED (green run plus red control repeated).
- ECS-S5-04, 08, 12: CONFIRMED (green run plus red control repeated).
- ECS-S5-07 `importorskip`: CONFIRMED_SCOPED. Module-absent side reproduced (5 skips at `:479`, nothing else new). The module-present side (65 passed, 0 skipped via the existing recovery interpreter) was not re-run.
- ECS-S5-05, 11: CONFIRMED_SCOPED. Their test files are green at HEAD, but I did not repeat their revert controls (three were required; I did four). N1's red counts for them stand on N1's record alone.
- N1 (`8b223565c`) touches three files: its record and two test files (`git show --stat`), no product code. N1 verdict V2-3 can be answered: the controls are real for A3-011, 04, 08, 12; unverified here for 05 and 11.

## 2. V2-7 producer work without a verdict

| Finding | Result | Basis at HEAD |
|---|---|---|
| A4-042 (#1508) | CONFIRMED | `test_global_settings_neutral_defaults.py`, `test_global_settings_env_override.py`, `test_global_settings_env_override_isolation.py`, `tests/unit/docs/test_platform_configuration_reference.py`: with the other files of the run, exit 0, 46 passed, 13 skipped (the skips are the stream-guard file only). Override test red control: `settings.py:35` read replaced by the literal `"en"`: exit 1, `assert 'en' == 'de'`, restored. Doc correction: `PLATFORM_CONFIGURATION.md` rows 66-69 read `en`, `en-US`, `en-US`, `UTC` and match `settings.py`. Residual untouched: `.env.example` values (owner decision). |
| A5-002 (P3b re-run) | CONFIRMED_SCOPED | `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py` alone: exit 0, 25 passed, 13 skipped (7 `google.genai` absent, 6 `langchain_core` absent). The recorded "38 passed, 0 skipped with the extras" is 38 collected here, so the 25 that can run pass; the 13 gemini and langchain-ollama stream-guard cells did not run. The gemini red control of the COR record (`DID NOT RAISE _Denied`) was not repeated. |
| A2-049 (#1522) | CONFIRMED | `test_trace_x_p6_restart_resume_directory_prefix.py` passes (in the 46-passed run). Red control: restoring the old guard condition (`and prefix.endswith("/")` added at `_trace_x_p6_restart_resume_classification.py:318`): exit 1, 1 failed, 2 passed (`A_CANONICAL_RESUME is G_UNCLEAR`), restored. |
| A6-007 (#1534) | CONFIRMED_SCOPED | `tests/qualification/enterprise_campaign/s5_25/test_ecs_s5_25_corrected_probes.py`: 6 tests, passed in the same run. I did not run a red control for the empty-manifest rejection and did not re-run the preregistered probe; the claim is "the corrected probe's own tests pass at HEAD". |

Exit codes: the combined run of the seven files above (globals x3, docs reference, trace_x prefix, s5_25 corrected probes, d3 stream guard): exit 0, 46 passed, 13 skipped. P3b alone: exit 0. A4-042 red: exit 1. A2-049 red: exit 1.

## 3. A3-019 (HRN-01..08): per row

Sources: `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` (TEST_ID of every HRN row is the generic `ENT-A / stage pytest`; SHA `6c084678` on HRN-01, `-` on HRN-02..08), `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md` (section 13 selections), and `enterprise_campaign/ECS-S3-09/FRZ_HRN_03_07_NODE_MAP.jsonl` (node map for HRN-03..07 collected at `e1214d12e`, the producer's own assignment for HRN-04, no node for HRN-07). The map is the only per-row TEST_ID source in the repository; HRN-01, HRN-02 and HRN-08 have none.

Run: the 28 files named by the node map, minus `tests/qualification/host_01/test_host_01_gates.py`, which cannot be collected (`ModuleNotFoundError: fastmcp`; exit 2 when included in the first attempt). Two earlier attempts were discarded without running tests: exit 4 (a CRLF in my own file list made the paths unreadable) and exit 2 (the `fastmcp` collection error). The run that counts: `uv run pytest <27 files> -q -rs --tb=line --continue-on-collection-errors` via `igx_bounded.py`, exit 1, `2 failed, 248 passed in 533.04s`. Diagnosis of the two failures, one more run of the two files, `--tb=short`: exit 1, `2 failed, 4 passed`:

- `test_plug_03_qualification_batch.py::test_plug_03_full_qualification_evidence_batch`: the inner run fails one test, `tests/unit/rag/test_rag_plugin_discovery.py::test_external_chunker_entry_point_flows_through_ingest_and_retrieval` (`EmbeddingProviderConfigurationError: INTERGRAX_EMBEDDING_PROVIDER is unset`). A real red at HEAD. It is not new: `AFS_W3_07_RED_GREEN_RECORD.md` line 38 reports the same failure "on the unchanged base". Unreachable from my diff (I have none): pre-existing defect, reported, not repaired. The node is listed by `plug_03/catalog.py` and `plug_final/catalog.py`.
- `test_session_01_qualification_batch.py::test_session_01_full_qualification_batch`: the inner collection fails with `ModuleNotFoundError: celery` (`tests/integration/applications/test_unified_execution_entry_j3.py`). Environment gap: that inner node is not run.

| Row | Requirement | Files of the row (map) | Result at HEAD | Holds? |
|---|---|---|---|---|
| FRZ-HRN-01 | INV-1..INV-34 recertified | none (no node map; certification section 5 cites no test) | the aggregate selection above is green except the two failures; no row-level test exists | **STILL BLOCKED**: input is a row-to-node map for INV-1..34; owner ARCH-FREEZE evidence reconciliation (with HARNESS-FINAL); the TEST_ID in the matrix |
| FRZ-HRN-02 | A-Z audit repeated | none | as HRN-01 | **STILL BLOCKED**: same input, same owner |
| FRZ-HRN-03 | pluginability matrix reconciled | 17 files, 149 nodes (harness_01 x13, plug_03 x2, plug_04 x1) | 16 of 17 files fully green; `test_plug_03_qualification_batch.py` has 1 red node (above) | **REFUTED as a full pass at HEAD**: one node of the map is red at HEAD (pre-existing). The other 16 files hold. Input to restore: a decision on the red chunker test (fix or reclassify), owner RAG / PLUG-X owner |
| FRZ-HRN-04 | governance matrix reconciled | harness_01 gates and w3_r1 typed gates, harness_02 gates, host_01 gates (102 nodes, producer assignment) | 88 nodes (3 files) green; 14 nodes (host_01 gates) not collected: `fastmcp` absent | **CONFIRMED_SCOPED** (assignment is the producer's, 14 of 102 nodes not run) |
| FRZ-HRN-05 | durability matrix reconciled | ce_01 x2, sched_01 x2, bg_01 x2, session_01 x3 (83 nodes) | all green except the inner celery node of the session_01 batch (not run) | **CONFIRMED_SCOPED** |
| FRZ-HRN-06 | recovery matrix reconciled | sched_01, bg_01, session_01 subsets (68 nodes) | same as HRN-05 | **CONFIRMED_SCOPED** |
| FRZ-HRN-07 | historical DeepSeek findings closed | none (record: "no test", SUPERSEDED) | nothing to run | **STILL BLOCKED**: a requalification needs a test or a recorded non-test basis; owner ARCH-FREEZE |
| FRZ-HRN-08 | no PARTIAL/GAP/TARGET remains | none (prohibition criterion) | the certification contradicts itself: row U (`:76`) "transport parity partial -> CTRL-X" and `:200` "TRACKED FREEZE DEBT" versus `:83` "no frozen-scope row uses PARTIAL" and `:193`; the Row U note at `:316` records an open residual | **REFUTED as stated in the record** (text-level; no test is involved). Input to restore: PDC-X decision on Row U (pause transport) and CE-02 under DP-38 |

Evidence SHA binding is unchanged by this run: HRN-02..08 stay unbound in the matrix, HRN-01 stays bound to `6c084678`. This run proves behavior at `95d52d254` only; it does not bind a SHA to any row. Left for the matrix owner: a TEST_ID per row (the node map is evidence for it) and a decision on HRN-03 and HRN-08.

## 4. A2-043: per surface at HEAD

Baseline `258bbf6ab` (2026-11-15) and the closure SHA candidates of `DW2_A2-043_CLOSURE_SHA_PER_SURFACE.md` all resolve and are ancestors of HEAD (`git merge-base --is-ancestor`, exit 0 for each of `f38e455cc`, `6fa751724`, `86fafaa24`, `258bbf6ab`).

Run (one process, 36 named files): EBH-2E r1/r4/r5, EBH-2H gate, mem_ent_3 and 3r control plane, 8 files of `tests/unit/runtime/resilience`, W4 a/c/d and the W4 R1 boundedness gate and the W3 C4 wiring gate (`tests/unit/runtime/architecture`), 15 continuation and deadline-authority files and 2 decision-durable files of `tests/unit/runtime/execution`. Exit 0, 411 passed, 1 warning. The file list is the one described above.

| Surface | Candidate closure SHA | Commits since baseline at HEAD | Targeted tests at HEAD | Holds? |
|---|---|---|---|---|
| `intergrax/runtime/resilience` | `f38e455cc` (stage assignment is DW2's inference) | 1 (`c91e2c8ac`) | 8 resilience files, W4 gates: green | **CONFIRMED_SCOPED**. Cannot be bound: records disagree (note A: the W4 recertification document is "READY FOR AUDIT (not CLOSED)" at `e8b51e2a1` while the roadmap cites acceptance at `f38e455cc`). Needs the HARNESS-W4 owner's choice of the certified SHA and the joint revision |
| `intergrax/runtime/execution` | `f38e455cc` | 34 (was 29 at the DW2 base, 5 added since); 102 since `f38e455cc` | 17 continuation, deadline and decision-durable files: green; this is a sample, not all 137 test files of the package | **CONFIRMED_SCOPED, needs the joint revision (ECS-S6-01)**: the surface still moves (commits as late as 2026-12-12), so a requalification at a fixed revision is moot until the revision is fixed; the sample is not the EBH-2E/2G/2H gate set |
| `intergrax/llm_adapters/__init__.py` | `6fa751724` (EBH-2E) | 0 (last change 2026-09-20, before the closure) | 3 EBH-2E gates green | **CONFIRMED** by git fact (no change after closure) plus gates; the stage assignment still needs the owner's acceptance |
| `intergrax/memory/default_memory_control_plane.py` | `86fafaa24` (EBH-2H) | 0 (3 commits after the closure, all at or before the baseline: `4b0f927a2` 2026-11-12, `25aaa1bfd` 2026-11-13, `de384336d` 2026-11-15) | EBH-2H gate, mem_ent_3, 3r: green | **CONFIRMED_SCOPED** (the 3 pre-baseline commits are outside the finding) |

Which surfaces hold: `llm_adapters/__init__.py` and `default_memory_control_plane.py` (no post-baseline drift, tests green). Which need the joint revision: `runtime/execution` (still drifting) and `runtime/resilience` (also the Note A conflict). Single remaining input per the finding: the HARNESS-W4 owner confirms the certified SHA per surface and the stage assignment; a requalification record bound to the joint revision is then one run of the EBH-2E/2G/2H gate files plus the W4 files, after ECS-S6-01 fixes the revision. Not run here: the EBH-2G gate files (rag), the full 31 EBH-2E files, and the 137 execution test files.

## 5. A2-027: CONFIRMED_SCOPED at HEAD; binding needs ECS-S6-01 and the independence record

Run: one process, 14 files: the 7 files of the SKILL-X Batch E inventory section (`test_architecture_gates.py`, `test_skill_host_lifecycle_batch_a.py`, `..._bind_failure_paths.py`, `test_skill_x_batch_b/c/d/e_*`), `test_skill_x_recheck_defects.py`, `test_skill_x_independent_review_defects.py`, `tests/qualification/pdc_x/d1/test_d1_skill_lifecycle.py` (the file that exercises `disable_skill`, `remove_skill`, `upgrade_skill`), and `tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`. Exit 0, 178 passed, 1 warning.

- The roadmap lines the finding names are corrected (roadmap lines now 568 and 2233 per the W2 verdict; `git grep` for disable, remove or upgrade next to "unsupported" or "untested" in the roadmap returns no line).
- Not run: `tests/qualification/mcp_server_x/test_mcp_server_x_p5_qualification_batch.py` (it failed at the ECS-S5-23 run revision on another MCP file and is outside the A2-027 oracle).
- Binding: the finding needs the requalification of the acceptance bound to `552e37984` (baseline) and `e00a0aab2` (implementation and test SHA). The repository now holds `ECS-S5-34/INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md` (ACCEPTED after two NOT ACCEPTED reviews; 232 passed over 20 files plus), so independence input B2 of `EVIDENCE_CURRENCY_RECORD.md` appears supplied by the repository. The remaining ECS-S5-34 input is B3: the same inventory run once at the joint qualification revision by the ECS-S6-01 executor. That is not an Operator infrastructure decision; the Operator-infrastructure decision belongs to B4 (DIST-SCALE-X, WL-7 physical run), which does not concern SKILL-X.
- Single real missing input: the joint qualification revision of ECS-S6-01 (owner: the ECS-S6-01 executor, the orchestrator role). Until then this run binds A2-027 only to `95d52d254`, which is not the joint revision, so the status stays EXACT_BLOCKER and is not raised.

## 6. A2-023: audit of the PROD-Q closure record in the repository

What the repository holds (read, not re-run): roadmap `:553` (PROD-Q-P0 B6, execution `8b3db6763`, replay "438 collected, 436 passed, 0 failed, 2 skipped, exit 0, 468.30 s"), `:561` (P0-R1x8 row), `:259`; `PROD_Q_PLATFORM_PRODUCTION_QUALIFICATION.md` (`:3`, `:7`, `:25`, `:36`); `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md` (`:408`, `:412-413`); `ECS-S5-25/V_AUD_INDEPENDENT_VERIFICATION.md` (`:53`, the three open parts).

Findings, each against one of the three open parts of that verdict:

1. Roadmap wording "independently accepted" where the reviewer was an operator session: not found for P0 at HEAD. `:553` says "CLOSED - OPERATOR ACCEPTED / SCOPED PROD-Q-P0" and "READY FOR INDEPENDENT AUDIT"; `:561` says "independent exact-SHA audit not performed"; `:259` says "OPERATOR ACCEPTED (SCOPED, not independently audited)"; `CERT_CAMPAIGN_DELEGATED_DECISIONS:408` says it "must not be presented as an audit PASS". The wording does not overclaim independence. HELD.
2. Path B amendment: the repository holds no "Path B" text for PROD-Q (the matches are TOOL-LIFE-X and PDC ADRs). I cannot audit it; the verdict's phrase has no locatable source. NOT AUDITABLE from the repository.
3. Corrective `ddc870445` (2026-10-19, "typed subprocess boundary and P0 static gates"): exists, is an ancestor of HEAD, touches 6 test-side files under `tests/qualification/prod_q/` only (48 insertions, 15 deletions), no `intergrax/` file. The qualification document marks it "READY FOR AUDIT" and states its tests were "not replayed in this documentation task". The B6 replay (`8b3db6763`, 2026-10-21) is dated after it. Read-only audit: no production delta, consistent with "production delta = 0". Unaudited by an independent reviewer: this session reads the diff stat and the record only; the code diff was not reviewed line by line.
4. P0 replay "on a tree free of the unaudited corrective": not satisfiable by reading; needs a run on a tree without `ddc870445` or an audit of it.
5. Full P0 scope run (`tests/qualification/prod_q/`, 438 collected at B6; the ECS-S5-25 record names 468 for the full suite): not run. It is Operator-mode or CI. Exact command: `IGX_OPERATOR_HEAVY_TESTS=1 uv run pytest tests/qualification/prod_q -q > .tmp/session/ecs-s6-01/prod_q_p0.log 2>&1` (Operator mode, one process, no `-n`, at the joint revision), or the CI job that runs `tests/qualification`. Not run here.

Result: **CONFIRMED_SCOPED, still EXACT_BLOCKER**. The record audit shows honest wording (parts 1 and 3 by reading) and two parts that cannot be settled by reading (Path B text not found; full P0 run). Single missing input: the full `prod_q` run at the joint revision (Operator-mode or CI), owner Operator for the heavy run / CI; the reviewer designation is done (this session, role independent-quality-auditor). The contradiction in V2-4 ("the Operator designates the reviewer") is resolved: the orchestrator designated the reviewer; no Operator act was needed.

## 7. A2-031: CONFIRMED_SCOPED; the "FAIL retained" lines are no longer the current state

Named test: `tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py::test_npsc42_orchestration_backend_access_confined_to_allowlist` (the test of `DUP_X_NPSC_4_2_DUPX_EXCLUSION_RECORD.md`, which recorded 26 passed, 1 failed).

| Command | Exit | Result |
|---|---|---|
| `uv run pytest tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py -q -rs` | 0 | 27 passed |
| the single test above | 0 | 1 passed |

At `95d52d254` the allowlist test passes. The roadmap statements that still say the allowlist FAIL is retained (lines at this HEAD): `:575`, `:576`, `:651` ("remains excluded only from DUP-X scope"), `:710`, `:2240`, `:2241`. As statements of the current gate state they are now false. As acceptance-time records (2026-10-29 / 2026-10-30) they were true when written. I do not establish which commit turned the test green (no bisect; `DW1` names `b7b6dce70` only as the last change to the file).

Proposed annotation (not applied; the roadmap is not in the write scope), to append to each of the six lines:

> Update (verified at `95d52d254`, ECS-S5-27-DW3): `test_npsc42_orchestration_backend_access_confined_to_allowlist` now passes (27 passed in `test_npsc4_2_residual_compatibility_gate.py`). The "allowlist FAIL" above is the acceptance-time result of 2026-10-29/30, not the current state. The exclusion for DUP-X scope and `global FRZ PASS = 0` are unchanged by this note.

Owner of the edit: DUP-X owner (annotate or leave); the decision is theirs. The single missing input is only that decision; the run is supplied.

## What I did not verify

- N1: ECS-S5-05 and ECS-S5-11 revert controls; the module-present run for ECS-S5-07; `igx_goal test-record`.
- A5-002: the 13 gemini and langchain-ollama stream-guard cells (extras absent; installing them is outside this task). A6-007: no red control.
- A3-019: `host_01` gates (`fastmcp`), the celery inner node of the session_01 batch, any HRN-01/02/07/08 test (none exists), the 14 harness and plug files outside the node map.
- A2-043: the EBH-2G files, the EBH-2E files other than r1/r4/r5, the other 120 execution test files, any run at a joint revision.
- A2-027: the MCP P5 batch; the independence of the three ECS-S5-34 SKILL-X reviews is read from the repository, not re-judged.
- A2-023: the full P0 scope; `ddc870445` line by line; the "Path B" text.
- No broad directory, no PT-Q gate, no Operator-mode run, no `prepush --profile` beyond the plain one.
