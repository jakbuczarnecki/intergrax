# WP-E row verdicts at the pinned M3: FRZ-CFG, FRZ-CTL, FRZ-HRN

Item AFS-W7-05-P285. Independent row audit, final round. 28 rows. Closing round: FRZ-HRN-01 re-ruled on new runs at M3 (section 4.1); content owed for FRZ-HRN-02 and FRZ-HRN-08 is stated in section 7.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

- M3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8` (OD-AF-78, delegate pin, not ratified by the Operator). G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`.
- Records read at `origin/development` `524805e7c0`. Code read at M3 in a detached checkout.
- I wrote none of the product code, tests or records that these verdicts rest on. The runs named OWN are mine (section 4); they are targeted test runs of the row files, not product or record changes.
- This file changes no row status and no register.

## 1. Evidence keys and carry-forward proofs

| Key | Evidence | Tested SHA | Carry-forward to M3 (command and result) |
|---|---|---|---|
| CI-FULL | `ci full` run 51918289595, success, 16 of 16 non-skipped jobs; no JUnit, so a node counts only when its file is `gate` marked (checked at M3 by `pytest --collect-only -m "gate and not no_ci"`) and lies in a shard path of `.github/workflows/unit-tests.yml` | `b7606d2721` | `git diff --name-only b7606d2721 ef79ae447d -- . ':!docs'` prints only `tests/qualification/ebh_7/_constants.py`, which is in no shard |
| M3-CI | push run 51926827203 (`governance-fast`, `adas-tests`) and `ci ebh7_p3_l3` run 51930252239 (JUnit) | M3 | none needed |
| ENT | ENT-AUDIT-X nightly run 51926915465, success | M3 | none needed |
| V03 | `ci pt_v03` run 51832108288, JUnit `harness_01` 134 and `ebh_5` 248, no failure or skip | `2faaf6edf6` | `git diff --name-only 2faaf6edf6 ef79ae447d -- intergrax agents applications scripts .github pyproject.toml uv.lock` prints 0 lines; `git diff --stat 2faaf6edf6 ef79ae447d -- tests/qualification/harness_01 tests/qualification/ebh_5` is empty; `git grep npsc5f` in those two directories finds nothing (the changed `testing_support` files are NPSC-5F helpers) |
| OWN-cfg, OWN-ctl, OWN-hrn, OWN-gov, OWN-unit | my runs, section 4 | M3 | none needed |
| OWN-inv, OWN-probe, OWN-az | my closing-round runs, sections 4.1 to 4.3 | M3 | none needed |

Earlier readings at other SHAs (my verdict at `9d91c8120c` and reads at `f8aae0177b` and `14db7353cb`) are cited as my own notes only. `git diff --name-only 9d91c8120c ef79ae447d -- intergrax agents applications` lists 374 files, so no result of those SHAs is carried.

## 2. Verdicts

| Row | Verdict | Class | Evidence at M3 (SHA and path) | Carry-forward | Closing action |
|---|---|---|---|---|---|
| FRZ-CFG-01 | PASS | - | `tests/qualification/config_x/test_config_x_final_reconciliation_gates.py` (M3-CI 51930252239, OWN-cfg). Code at M3: `intergrax/integrations/registry/web_search_resolution.py` refuses an empty selection and has no default slug. Scan of the added product lines `14db7353cb..M3` for environment, default and swallow forms shows no new vendor selection. OD-AF-41 ruling 4 for infrastructure reads | direct | - |
| FRZ-CFG-02 | PASS | - | same gates (`test_frz_cfg_02_missing_integration_config_fails_closed`); `intergrax/websearch/service/websearch_executor.py:66-67` raises on a missing selection; `test_afs_w7_10_lab_sandbox_tenant.py` (CI-FULL). Application declared defaults: note 3.1 | direct; CI-FULL | - |
| FRZ-CFG-03 | PASS | - | config_x final and adversarial gates (OWN-cfg); `tests/unit/applications/test_legal_host_skill_selection.py`, `test_product_catalog_cli.py` (OWN-unit) | direct | - |
| FRZ-CFG-04 | PASS | - | `test_frz_cfg_04_single_owner_per_mandatory_concern` and the config_x set (M3-CI, OWN-cfg) | direct | - |
| FRZ-CFG-05 | PASS | - | `test_frz_cfg_05_semantic_production_selection_closed_world_zero` (M3-CI, OWN-cfg); no new endpoint or credential literal in the delta scan | direct | - |
| FRZ-CFG-06 | PASS | - | `test_frz_cfg_06_*` (M3-CI, OWN-cfg); no production construction of a web search provider outside its `opens.py` (`git grep` at M3) | direct | - |
| FRZ-CFG-07 | PASS | - | `test_frz_cfg_07_*` (M3-CI, OWN-cfg); `test_afs_w7_10_lab_sandbox_tenant.py` (CI-FULL); OD-AF-41 ruling 4 | direct; CI-FULL | - |
| FRZ-CFG-08 | PASS | - | `tests/qualification/config_x` (OWN-cfg), `ebh_5` (V03), ENT | direct; V03 | - |
| FRZ-CTL-01 (security) | PASS | - | `tests/qualification/control_planes/ctrl_x`, `plug_03`, `memory_behavior/test_mem_final_audit_6_security_behavior.py` (OWN-ctl); `tests/unit/runtime/security/test_tenant_scope.py` (M3-CI); `tests/unit/runtime/architecture/test_retrieval_security_wiring.py` (CI-FULL) | direct; CI-FULL | - |
| FRZ-CTL-02 (reliability) | PASS | - | `tests/qualification/harness_02` (OWN-hrn); `test_harness_w4_r1_production_tool_boundedness_gate.py` (CI-FULL); four `tests/unit/queueing` claim and Kafka files (OWN-unit). `RetryBudget` stays independent (OD-AF-41 ruling 5). A failing selected search provider now fails the whole search, which is fail closed | direct; CI-FULL | - |
| FRZ-CTL-03 (cost, budget) | PASS | - | `tests/unit/runtime/execution/budget/test_execution_budget_ledger.py` (M3-CI) | direct | - |
| FRZ-CTL-04 (evaluation) | PASS | - | ctrl_x evaluation files (OWN-ctl); `test_harness_evaluation_wiring.py` (OWN-unit); `test_online_evaluation_registry.py`, `test_advisory_evaluation.py`, `test_decision_verification_composition.py` (CI-FULL) | direct; CI-FULL | - |
| FRZ-CTL-05 (critic, verification) | PASS | - | `test_ds_mig_04_critic_runtime_deleted.py`, `test_decision_verification_composition.py` (CI-FULL) | CI-FULL | - |
| FRZ-CTL-06 (observability) | PASS | - | `test_enterprise_scale_resilience_w5_c_event_export.py`, `..._w5_h_final_qualification.py` (CI-FULL); `logs.search` consumes the typed `LogSearchBackend` contract. Note 3.2 | CI-FULL | - |
| FRZ-CTL-07 (diagnostics) | PASS | - | `test_diagnostic_subsystem_failure_evidence.py` (OWN-unit); changed diagnostics modules covered by CI-FULL runtime shard | direct; CI-FULL | - |
| FRZ-CTL-08 (tools) | PASS | - | `plug_03` and `governance/test_governance_e2e_pluginability.py` (OWN-ctl); `test_harness_w4_r1_production_tool_admission_behavior.py`, `test_wa_agent_import_rule.py`, `test_check_agent_registry_bypass_ast.py` (CI-FULL); `test_afs_w7_10_sandbox_run_tenant.py` (OWN-unit). Note 3.2 | direct; CI-FULL | - |
| FRZ-CTL-09 (skills) | PASS | - | `plug_03` skill nodes (OWN-ctl); `test_legal_host_skill_selection.py` (OWN-unit) | direct | - |
| FRZ-CTL-10 (agent registry, assembly) | PASS | - | `test_agent_registry_read_boundary.py`, `test_wa_agent_import_rule.py`, `test_check_agent_registry_bypass_ast.py` (CI-FULL); `test_lab_mock_agents_routing.py` (OWN-unit) | direct; CI-FULL | - |
| FRZ-CTL-11 (capability graph) | PASS | - | `test_capability_graph_deploy_gate.py` (OWN-unit); `test_binding_contract_identity_authority.py` (CI-FULL) | direct; CI-FULL | - |
| FRZ-CTL-12 (context engineering) | PASS | - | `tests/qualification/ce_01` (OWN-ctl); `test_runtime_request_bridge_caller_metadata.py` (CI-FULL). The delta removes `runtime/architecture/context_engineering.py` and `context_engine_resolver.py`; the canonical entry surface gate is green at M3 | direct; CI-FULL | - |
| FRZ-HRN-01 (INV-1..34) | PASS | - | Every node and file named in the certification table "AFS-W7-05 re-audit at M3" resolves to a file at M3 and ran green (OWN-inv; V03 for `harness_01`; OWN-cfg, OWN-ctl, OWN-hrn for `config_x`, `ce_01`, `plug_03`, `gr12`, `harness_02`, `sched_01`). The three INV-27 absence paths were probed again at M3, 35 passed (OWN-probe); OD-AF-47 ruling 7 accepts them as residual risk on those probes. The recorded limits of INV-4, INV-15, INV-17, INV-23, INV-27 and INV-30 stand. Note 3.5 | direct; V03 | None for the verdict. The invariant references belong in the record section of 7.4 |
| FRZ-HRN-02 (A-Z audit) | NOT DETERMINABLE | P | The last A-Z scorecard is section 6 of `w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md`, bound to `9d91c8120c` only. No section names M3 | not carried: 374 product files differ and no behaviour-neutral record exists | Append the D1 section specified in section 7 |
| FRZ-HRN-03 (pluginability matrix) | PASS | - | matrix mechanisms: `harness_01` (V03), `plug_03` (OWN-ctl), `plug_04` (OWN-hrn) | V03; direct | - |
| FRZ-HRN-04 (governance matrix) | PASS | - | `harness_01` (V03), `harness_02`, `host_01`, `governance/gr12` (OWN-hrn, OWN-gov) | V03; direct | - |
| FRZ-HRN-05 (durability matrix) | PASS | - | `ce_01` (OWN-ctl), `sched_01`, `bg_01`, `session_01`, `state_x` (OWN-hrn). Skipped Redis nodes: note 3.4 | direct | - |
| FRZ-HRN-06 (recovery matrix) | PASS | - | `sched_01`, `bg_01`, `session_01` (OWN-hrn); `test_afs_w7_05_claim_reentry.py`, `..._human_answer_surfaces.py`, `..._late_approval_routes.py` (OWN-unit) | direct | - |
| FRZ-HRN-07 (historical findings) | PASS | - | disposition list accepted by OD-AF-41 ruling 6 (D1 sections 3 and 5.4). Items on M3: `ce_01`, `sched_01`, `session_01` (OWN); `intergrax/runtime/invariants/` unchanged since `9d91c8120c` (`git diff --stat` empty); CE-02 tracked debt with `w7_records/AFS_W7_05_CE02_CLOSURE_RECORD.md`; TENANT-X `ci pt_b01` run 51835542491 success | TENANT-X: `git diff --name-only 96e72d1696 ef79ae447d -- <held paths> tests/qualification/tenant_x` prints 0 lines | - |
| FRZ-HRN-08 (no PARTIAL/GAP/TARGET) | NOT DETERMINABLE | P | The Operator question of the earlier rounds is answered: OD-AF-64 point 4 (ratified, OD-AF-67) puts the PARTIAL coverage of `AFTER_LLM_INFERENCE` outside the row scope. The certification says no frozen-scope row uses PARTIAL, GAP or TARGET, but that reading rests on the scorecard of HRN-02, which has no record at M3 | as HRN-02 | The D1 section of section 7, with subsection 7.5. Note 3.3 |

### Family counters

| Family | PASS | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
|---|---|---|---|---|---|
| CFG | 8 | 0 | 0 | 0 | 0 |
| CTL | 12 | 0 | 0 | 0 | 0 |
| HRN | 6 | 0 | 0 | 0 | 2 (HRN-02 P; HRN-08 P) |
| Package | 26 | 0 | 0 | 0 | 2 |

## 3. Notes on judgement (none changes a counter)

1. Application declared defaults stay at M3: `applications/local_workspace_application/host/environment_profile.py:56` and `host/settings.py:245` (vector store `qdrant`), `applications/research_application/host/settings.py:71` (`qdrant`), `applications/legal_application/host/settings.py:124` (`ollama`, no reader of the field found outside settings), `intergrax/applications/_shared/scaling_wiring.py:74` (`celery` label, not reached), `modality_production_resolver.py:41` and `model_inference/registry/vision_profile.py:155` (OpenCV, recorded kept default), `intergrax/applications/_shared/integration_tool_wiring.py:127` (a selected slug that fails to resolve becomes `None`; no other vendor is chosen). I do not fail CFG-02 on them: an application profile is a composition owner that declares its stack. A reader who holds a declared application default to be a silent selection would rate it differently. The CFG-01/02 search is bounded (variable names, environment defaults, broad `except`), not a proof that no other place exists.
2. `intergrax/tools/providers/observability/service.py` still looks up `query_traces` and `capture_message` by neutral name; it is refused when absent. Not failed.
3. `intergrax/runtime/hooks/parity.py:50` and `:52` declare `BEFORE_LLM_INFERENCE` and `BEFORE_LLM_OUTPUT` as `NOT_WIRED` (the first recorded under OD-AF-54; DF-076 is a deferred LOW finding). `NOT_WIRED` is not one of the three words of the row and no scorecard row classifies it, so I do not rate HRN-08 on it. OD-AF-64 point 4 names only `AFTER_LLM_INFERENCE`.
4. Six `state_x` nodes were skipped and are not shown at M3: five Redis idempotency nodes of `test_state_x_r3_auxiliary_durable_state.py` (`q25` to `q29`; no Redis server on this machine) and one baseline reproduction node of `test_state_x_final_r1_r1_soundness.py` (baseline worktree absent). HRN-05 is rated on the mechanisms that ran; the D1 record counts the same Redis nodes as skipped. A reader who requires the live Redis provider for the durability matrix would rate HRN-05 NOT DETERMINABLE (class E).
5. HRN-01 is rated on evidence: the invariant nodes and the probes are shown at M3. No certification or D1 section names M3 yet. A reader who holds "recertified current HEAD" to require that record would rate HRN-01 NOT DETERMINABLE (class P), closed by the same section as HRN-02.

## 4. My runs at M3

Clean detached checkout at `ef79ae447d`, original Windows environment, `uv run --extra dev-ci --extra dev-unit-cert pytest -q -p no:randomly`, one call per area directory (`config_x` and the unit set one call each), no xdist. `igx_goal test-claim` answered `run`; `test-record` was not written because this auditor does not hold the goal lease.

| Key | Targets | Result | sha256 of the JUnit XML |
|---|---|---|---|
| OWN-cfg | `tests/qualification/config_x` | exit 0, 199 passed, 0 skipped | `0cbc7b3211e00fe78472b716ac6a377c06dcf22c837d387b8c6dff34196a5898` |
| OWN-ctl | `control_planes/ctrl_x` | exit 0, 79 passed | `d3f0def614fd20064edfc48538ef119e6000ea0a3db1226aaf7f52efd78ea04c` |
| OWN-ctl | `plug_03` | exit 0, 18 passed | `afe3d5aa557909f419bd3cc0062e63744fc0f3d4c253881cc29de1f09ea63fb3` |
| OWN-ctl | `ce_01` | exit 0, 20 passed | `1947c2b5ac3289699e2177abef05d586e21fe87d39b7246cd8359e935ea7a3ca` |
| OWN-ctl, OWN-gov | `governance/test_governance_e2e_pluginability.py`, `governance/gr12` (one area, one call) | exit 0, 141 passed | `9c42602f1ae2802475de978a2d6499e5882825e73c0c4668b379c4ff10efb4a4` |
| OWN-ctl | `memory_behavior/test_mem_final_audit_6_security_behavior.py` | exit 0, 5 passed | `bc8ebe3a7d022e75785e06cb6e32b72c741a7fd94f129fdcfd876b541fd83cdc` |
| OWN-hrn | `harness_02` | exit 0, 18 passed | `162f7942209d33802325e2decf0f0f31e9620597adc41785ef98500dca5b1946` |
| OWN-hrn | `plug_04` | exit 0, 4 passed | `23b65fceebab62e0963f98284ff2f86ad9d617d4ee0357adead05c003d0e4e0f` |
| OWN-hrn | `sched_01` | exit 0, 20 passed | `7c29f7268e46adf60acc306f7e3c38f07a07b4b3608b02d98e35b6944b1d929e` |
| OWN-hrn | `bg_01` | exit 0, 22 passed | `bae5b9853b82016b89efbb6a9b6ecf4f043f4b5624dd4ad15630df0c33f85bdb` |
| OWN-hrn | `session_01` | exit 0, 26 passed | `8b869587b0b8e81fe16d21c8b38f48d357d4c4fdbf731298580d4978d233e72d` |
| OWN-hrn | `state_x` | exit 0, 747 passed, 6 skipped (note 3.4) | `ec90d451fb5a93d9727966f793fe3d048ee0dbf6167dc052e5ced4182cc10132` |
| OWN-gov | `host_01` | exit 0, 20 passed | `183856c593d1c413faace3a186c7beb49cf50442e89eae8a6e9d18e92ce0b53f` |
| OWN-unit | 17 unit files and 2 integration files named in section 2 | exit 0, 489 passed, 0 skipped | `1bce70be06ddbd8a1521f30d90aaf5807ef2261329bbbd8c5de14481e88426cf` |

The JUnit files stay local (`.tmp/proof/AFS-W7-05-P285/` of the audit worktree) and are not published.

### 4.1 OWN-probe: INV-27 probes repeated at M3

The three scripts of `w7_records/AFS_W7_05_9D91C812_NONRUN_evidence/` were copied to `.tmp/p285/` and run unchanged, one per pytest call, admission check on. Their sha256 equals the published one: `ea2664b36ebf3ed7c562a50171581439fe00751fb708d17d291260dd6df99de3` (nexus_hitl), `ccad7bdab8145238b66302d39961bc2982b339cf6607da72a110f6059e2226a5` (external_operation_gate), `25cd225148c41cf2aa91865e1a40eb6e364f3d16961d850bbe24dae746f05ce4` (recovery_human_decision). Command per script: `uv run --no-sync python -m pytest .tmp/p285/<script> -q -s -p no:randomly -c pyproject.toml --rootdir=. --basetemp=.tmp/pt/<name> -o cache_dir=.tmp/p285/pc --junitxml=.tmp/p285/junit_<name>.xml`.

| Run | Targets | Result | sha256 of the JUnit XML |
|---|---|---|---|
| `junit_nexus_hitl` | `probe_inv27_nexus_hitl.py` | exit 0, 13 passed | `f3281c01fc5179090c06acc53d978d2b23beb1c91d193529bd3ec430c7a1cd3e` |
| `junit_external_operation_gate` | `probe_inv27_external_operation_gate.py` | exit 0, 17 passed | `5d12806f978893e1f846032d904a3970d01626a4c0d8b257d85875498f607146` |
| `junit_recovery_human_decision` | `probe_inv27_recovery_human_decision.py` | exit 0, 5 passed | `9a79c4428adab1e28ca09191127f25a79cca51e5b0fa84d966510439630f6c53` |

Observed: no absence of a human answer led to the guarded effect. All paused-task answers without a usable verdict raise `UnusableHumanAnswerError`; cancelled paths raise `CheckpointResumeValidationError`; the external gate and the recovery episode dispatch nothing (`UNAVAILABLE ESCALATED port_calls=1`, `CONFLICT WAITING_FOR_HUMAN`). Difference from the `9d91c8120c` record: the two `path3_*` nodes print `approver evidence missing during HITL checkpoint restore` (same exception type, refusal kept). The observation node is unchanged: a supplied APPROVE with approver evidence completes with one effect; that is a supplied answer, not absence. The limits of the published probe README stand (not probed: adaptive promotion, stage-approval promotion bridge, wake-up eligibility, debug HITL resume, declarative HITL grants, exposure or release approval).

### 4.2 OWN-inv: invariant nodes

| Run | Targets | Result | sha256 of the JUnit XML |
|---|---|---|---|
| `inv_unit` | 37 unit and integration files named in the certification table | exit 0, 455 passed, 0 skipped | `05e9299f197a2397f53c9873330f098eace44fa44d238af9c50cd71e6b1477e0` |
| `ce_02` | `tests/qualification/ce_02` | exit 0, 21 passed | `781ba7fb2d5e6c468aa213d3e07661dd4336673af7e073d20291cd90ee107c32` |
| `strategy` | `tests/qualification/governance/strategy` | exit 0, 195 passed | `ca4b5ebd00df3a2deccacd4e8f5e56dd60ebb249a9304be20d391bb1a0324db9` |
| `pdc_x` | `pdc_x/xd/test_xd_04_agent_host.py`, `pdc_x/d1/test_d1_upgrade_retire.py`, `test_d1_skill_lifecycle.py` | exit 0, 41 passed | `0cbba27f72fbf9356ac971aa5f5f17ae57029fa609ca0ce0ba428edadf208d02` |
| `trace_x` | `trace_x/test_trace_x_p4_r2_qualification_gates.py` | exit 0, 21 passed | `3444e26ce63be176ecffd61cc71dfa546232d324a2c486fcd3543bb5a5e7f338` |
| `conformance` | `tests/conformance/runtime/durability/test_checkpoint_recovery.py` | exit 0, 5 passed | `d4691b6b9fb9699823253898d9afe00166f0f32c9ad3224a89860f8d8205c013` |

### 4.3 OWN-az: files cited by the A-Z rows

| Run | Targets | Result | sha256 of the JUnit XML |
|---|---|---|---|
| `az_unit` | 14 unit and integration paths of section 7.2 (rows D, G, N, R, U, X, Y, Z) | exit 0, 263 passed, 1 skipped (PgVector needs the Docker-backed runtime) | `cf9f8dc21c143c8bf1eea860d471c7174ca4f40b4ba136e659d58bbc700e2ee7` |
| `inspect_01` | `tests/qualification/inspect_01` | exit 0, 97 passed | `6a1ceab885d013002eb0b32c8958950b318c10d06cb4d2633a5211845ef62a56` |
| `mcp_server_x` | `tests/qualification/mcp_server_x` | exit 0, 183 passed | `cb4d047fd3e237cdab36410ef2e98ffcb81ee6a79debbc9318ac8689608a1ead` |
| `pdc_x_az` | `pdc_x/d6/test_d6_plugin_provenance.py`, `test_d6_secrets.py`, `pdc_x/xd/test_xd_11_observability.py` | exit 0, 51 passed | `2baf1ada018473a753c58f98d05550a1e5eb3859893aa44cf65bdab5275cb2e4` |
| `toolprov` | `tests/unit/tools/providers` | exit 1: 509 passed, 4 skipped, 2 failed, 19 errors (see below) | `34386d28bfb0e8f57578188d61fd4e4014333d3adb111ec5b88dbd66ec665e0f` |
| `websearch` | `websearch/test_fetch_batch.py`, `test_read_url.py` of the same directory, with `--extra parsing-web` | exit 0, 2 passed | `c278b0eff112bee349e8133439ac2868d75f34109c4b2df9b2ab9b946ba5d09f` |

The `toolprov` reds are environment, not product: the 2 failures are `ModuleNotFoundError: bs4` (extra `parsing-web` absent; both pass with it, run `websearch`), and the 19 errors are all of `test_tool_life_x_l3_physical_postgresql_qualification.py` with `ModuleNotFoundError: psycopg` (that file also needs a live PostgreSQL server). The 19 PostgreSQL nodes are not shown at M3.

## 5. Owed by the Operator

Nothing. The two open rows need a record (section 7), not a decision.

## 6. Findings for the deferred register

None outside my rows.

## 7. Content owed for FRZ-HRN-02 and FRZ-HRN-08

File: `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md`. Append after section 6; change no earlier text. Heading: `## 7. A-Z scorecard at ef79ae447d (<date>, append-only)`.

Opening lines: the full SHA `ef79ae447d20f71099aea0a045c25c93f777cbe8`; that it is M3 pinned by the delegate (OD-AF-78), not ratified by the Operator; product tree equals G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`; the writer's item id; that the section states facts for this SHA only and changes no status or requirement. Each run reference must name this file (`rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md`, section and run name) or a later run with its own command, exit code, counts and JUnit sha256.

Subheading `### 7.1 Classifications`:

- The classification column of rows A-Z is that of section 4 of `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`; `git diff --stat 9d91c8120c ef79ae447d -- <that file>` prints nothing (checked). 24 rows ENTERPRISE QUALIFIED, 2 rows (P, W) outside frozen scope.
- Product delta since the last scorecard: `git diff --name-only 9d91c8120c ef79ae447d -- intergrax agents applications` lists 374 files; with `--diff-filter=D`, 34 removed files.
- For each row that a removed or changed file touches, one line saying whether the classification and its limit text still hold at M3, with path:line at M3 or a command and its result. At least: F (`applications/_shared/context_engine_resolver.py`, `runtime/architecture/context_engineering.py` removed; say whether "legacy fallback non-prod only" still describes anything); C (`integrations/core/binding.py`, `core/defaults.py`, `registry/catalog_manifests.py`, `registry/runtime_binding.py` removed); G (`runtime/sandbox/network_egress.py` removed); R (four `rag/vectorstore/providers/*` files removed); O (`runtime/human/pause.py`, `runtime/human/escalation.py`, `runtime/long_running/coordinator.py` changed); hooks (`runtime/hooks/parity.py`, stated against M3 although unchanged since `9d91c8120c`). This row audit has not made these readings; the record writer owes them.

Subheading `### 7.2 Run references`:

One line per row, all 26, with these values:

| Cap | Classification to state | Run at `ef79ae447d` to cite |
|---|---|---|
| A Canonical execution | ENTERPRISE QUALIFIED | `harness_01` 134 passed (V03, carried as in section 1) |
| B ToolRuntime | ENTERPRISE QUALIFIED | `harness_01` invoker gates (V03); OWN-az `toolprov` 509 passed plus `websearch` 2 passed; 4 skips; 19 PostgreSQL nodes not shown |
| C Plugin runtime | ENTERPRISE QUALIFIED | `plug_03` 18, `plug_04` 4 (section 4); `harness_01` vendor SDK import gates (V03) |
| D Plugin trust | ENTERPRISE QUALIFIED | `tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py` (OWN-az `az_unit`); `pdc_x/d6/test_d6_plugin_provenance.py` (`pdc_x_az`) |
| E Session persistence | ENTERPRISE QUALIFIED | `session_01` 26 (section 4) |
| F Context engineering | ENTERPRISE QUALIFIED | `ce_01` 20 (section 4); `ce_02` 21 (`ce_02`) |
| G Sandbox | ENTERPRISE QUALIFIED | `tests/integration/runtime/test_sandbox_uaep.py`, `tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py` (`az_unit`) |
| H Background execution | ENTERPRISE QUALIFIED | `bg_01` 22 (section 4) |
| I Scheduling | ENTERPRISE QUALIFIED | `sched_01` 20 (section 4) |
| J Observability | ENTERPRISE QUALIFIED | `pdc_x/xd/test_xd_11_observability.py` (`pdc_x_az`); it has no node for "does not mint execution truth" |
| K Evidence | ENTERPRISE QUALIFIED | `tests/unit/runtime/background_execution/test_background_causal_evidence_admission_paths.py` (`inv_unit`) |
| L Governance | ENTERPRISE QUALIFIED | `governance/gr12` (section 4, run `governance` 141) |
| M Memory | ENTERPRISE QUALIFIED | `memory_behavior/test_mem_final_audit_6_security_behavior.py` 5 (section 4) |
| N Agent / multi-agent | ENTERPRISE QUALIFIED | `governance/gr12` (section 4); the three `gr10_r9_r2` and `r9_r3` MSE files (`az_unit`); restate OD-AF-42 ruling 6 |
| O HITL | ENTERPRISE QUALIFIED | OWN-probe 13 + 17 + 5 (section 4.1); the INV-27 files (`inv_unit`); OD-AF-47 ruling 7 |
| P Artifacts | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | `state_x` 747 passed, 6 skipped (section 4, note 3.4) |
| Q Secrets | ENTERPRISE QUALIFIED | `pdc_x/d6/test_d6_secrets.py` (`pdc_x_az`); it has no node of its own for "tenant refs" |
| R RAG / search | ENTERPRISE QUALIFIED | `tests/unit/rag/vectorstore/test_vectorstore_cross_tenant_isolation.py` (`az_unit`, PgVector case skipped) |
| S Model runtime | ENTERPRISE QUALIFIED | `config_x` 199 (section 4) |
| T Runtime inspection | ENTERPRISE QUALIFIED | `inspect_01` 97 (`inspect_01`); restate OD-AF-42 ruling 7 |
| U Runtime control | ENTERPRISE QUALIFIED | `control_planes/ctrl_x` 79 (section 4); `tests/unit/applications/test_runtime_control_cancel_transport_parity.py` (`az_unit`); cancel parity only (OD-AF-29 R21g) |
| V Host/API/SDK/MCP | ENTERPRISE QUALIFIED | `host_01` 20 (section 4); `mcp_server_x` 183 (`mcp_server_x`) |
| W Developer experience | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | no node cited, none claimed |
| X Capability catalog | ENTERPRISE QUALIFIED | `tests/unit/applications/test_production_capability_discovery_composition.py`, `..._architecture_gate.py` (`az_unit`); no production host wires it (OD-AF-42 ruling 7) |
| Y Resilience | ENTERPRISE QUALIFIED | `tests/unit/integrations/test_integration_circuit_breaker.py`, `tests/unit/rag/retrievers/test_retriever_engine_resilience.py`, `tests/unit/llm_adapters/test_resilience.py` (`az_unit`); three separate breakers, not one (OD-AF-42 ruling 6) |
| Z Enterprise security | ENTERPRISE QUALIFIED | `tests/unit/runtime/security` and the cross-tenant file (`az_unit`); `test_sec_ent.py` (`inv_unit`); dev auth bypass non-prod only |

State under the table: the `toolprov` reds and their causes, the skips, and that row B's 19 PostgreSQL nodes are not shown. Do not write "all green" for row B without that sentence.

Subheading `### 7.3 Row O`:

The three probe results, script digests, JUnit digests and the command (section 4.1 here), the difference in the `path3_*` messages, the unchanged observation node, the not-probed list, and that OD-AF-47 ruling 7 accepts the paths as residual risk and that the probes are not tests in the suite. If the probe logs are to be published, copy them to a `w7_records` evidence directory with host name and local paths redacted, as the earlier probe records did.

Subheading `### 7.4 Invariants INV-1..INV-34`:

The runs of section 4.2 and the `harness_01` (V03, with the carry-forward proof of section 1), `config_x`, `ce_01`, `plug_03`, `gr12`, `harness_02`, `sched_01` runs; a statement that every node named in the certification table "AFS-W7-05 re-audit at M3" exists at M3 and ran green; the recorded limits (INV-4 hash only; INV-15 no proof for every `register_*`; INV-17 single-round exception, OD-AF-44; INV-23 import statements and five prefixes; INV-27 three absence paths without a node; INV-30 two accepted controls). State that no verdict of section 5 of the certification is changed.

Subheading `### 7.5 PARTIAL, GAP and TARGET reading (FRZ-HRN-08)`:

- No row A-Z has PARTIAL, GAP, TARGET, DEFERRED or TBD as its classification at M3 (certification section 4 and 7.1).
- Partial coverage named outside the classification column, each with its authority: row U cancel parity only (OD-AF-29 R21g); `AFTER_LLM_INFERENCE` PARTIAL outside the row scope (OD-AF-64 point 4, ratified by OD-AF-67), citing `intergrax/runtime/hooks/parity.py:51`; `parity.py:50` and `:52` `NOT_WIRED` (OD-AF-54 for the first; DF-076), stated as not being a row classification; sandbox and developer-experience limits of rows G and W.
- Certification section 15: the baseline PARTIAL rows of the gap audit and the Runtime Invariant Service GAP are recorded CLOSED; CE-02 (closure record `w7_records/AFS_W7_05_CE02_CLOSURE_RECORD.md`), global backup/restore (STATE-X) and cross-platform tenant (TENANT-X, since closed) are recorded as tracked debt. State the status of each at M3.
- Certification section 16: restate IN-SCOPE BLOCKER and unclassified counts for M3, with the basis. Any limit for which no authority can be cited must be named as such; it would decide HRN-08.
