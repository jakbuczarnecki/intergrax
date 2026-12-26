# WP-E row verdicts at the pinned M3: FRZ-CFG, FRZ-CTL, FRZ-HRN

Item AFS-W7-05-P285. Independent row audit, final round. 28 rows.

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
| FRZ-HRN-01 (INV-1..34) | NOT DETERMINABLE | E | Invariant nodes that are named in my earlier verdict are green at M3 (OWN-unit: delayed resume, scheduler, declarative HITL, INV-27 intake, claim re-entry, human answer surfaces, late approval). Missing: OD-AF-47 ruling 7 accepts the three no-answer paths of INV-27 on probes run at M3; no record shows those probes (local, not committed) at `ef79ae447d`, and no D1 section re-certifies the invariants at M3 | the probe results at `026479a835` and `9d91c8120c` are not carried: the product delta to M3 is not empty | Repeat the three INV-27 probes at M3 and record the result with the invariant run references |
| FRZ-HRN-02 (A-Z audit) | NOT DETERMINABLE | P | The last A-Z scorecard is section 6 of `w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md`, bound to `9d91c8120c` only. No section names M3 | not carried: 374 product files differ and no behaviour-neutral record exists | Append one D1 section: scorecard rows A-Z read against runs at `ef79ae447d` (the same section closes the record part of HRN-01) |
| FRZ-HRN-03 (pluginability matrix) | PASS | - | matrix mechanisms: `harness_01` (V03), `plug_03` (OWN-ctl), `plug_04` (OWN-hrn) | V03; direct | - |
| FRZ-HRN-04 (governance matrix) | PASS | - | `harness_01` (V03), `harness_02`, `host_01`, `governance/gr12` (OWN-hrn, OWN-gov) | V03; direct | - |
| FRZ-HRN-05 (durability matrix) | PASS | - | `ce_01` (OWN-ctl), `sched_01`, `bg_01`, `session_01`, `state_x` (OWN-hrn). Skipped Redis nodes: note 3.4 | direct | - |
| FRZ-HRN-06 (recovery matrix) | PASS | - | `sched_01`, `bg_01`, `session_01` (OWN-hrn); `test_afs_w7_05_claim_reentry.py`, `..._human_answer_surfaces.py`, `..._late_approval_routes.py` (OWN-unit) | direct | - |
| FRZ-HRN-07 (historical findings) | PASS | - | disposition list accepted by OD-AF-41 ruling 6 (D1 sections 3 and 5.4). Items on M3: `ce_01`, `sched_01`, `session_01` (OWN); `intergrax/runtime/invariants/` unchanged since `9d91c8120c` (`git diff --stat` empty); CE-02 tracked debt with `w7_records/AFS_W7_05_CE02_CLOSURE_RECORD.md`; TENANT-X `ci pt_b01` run 51835542491 success | TENANT-X: `git diff --name-only 96e72d1696 ef79ae447d -- <held paths> tests/qualification/tenant_x` prints 0 lines | - |
| FRZ-HRN-08 (no PARTIAL/GAP/TARGET) | NOT DETERMINABLE | P | The Operator question of the earlier rounds is answered: OD-AF-64 point 4 (ratified, OD-AF-67) puts the PARTIAL coverage of `AFTER_LLM_INFERENCE` outside the row scope. The certification says no frozen-scope row uses PARTIAL, GAP or TARGET, but that reading rests on the scorecard of HRN-02, which has no record at M3 | as HRN-02 | The HRN-02 section, stating that no row A-Z is PARTIAL, GAP or TARGET at M3. Note 3.3 |

### Family counters

| Family | PASS | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
|---|---|---|---|---|---|
| CFG | 8 | 0 | 0 | 0 | 0 |
| CTL | 12 | 0 | 0 | 0 | 0 |
| HRN | 5 | 0 | 0 | 0 | 3 (HRN-01 E; HRN-02 P; HRN-08 P) |
| Package | 25 | 0 | 0 | 0 | 3 |

## 3. Notes on judgement (none changes a counter)

1. Application declared defaults stay at M3: `applications/local_workspace_application/host/environment_profile.py:56` and `host/settings.py:245` (vector store `qdrant`), `applications/research_application/host/settings.py:71` (`qdrant`), `applications/legal_application/host/settings.py:124` (`ollama`, no reader of the field found outside settings), `intergrax/applications/_shared/scaling_wiring.py:74` (`celery` label, not reached), `modality_production_resolver.py:41` and `model_inference/registry/vision_profile.py:155` (OpenCV, recorded kept default), `intergrax/applications/_shared/integration_tool_wiring.py:127` (a selected slug that fails to resolve becomes `None`; no other vendor is chosen). I do not fail CFG-02 on them: an application profile is a composition owner that declares its stack. A reader who holds a declared application default to be a silent selection would rate it differently. The CFG-01/02 search is bounded (variable names, environment defaults, broad `except`), not a proof that no other place exists.
2. `intergrax/tools/providers/observability/service.py` still looks up `query_traces` and `capture_message` by neutral name; it is refused when absent. Not failed.
3. `intergrax/runtime/hooks/parity.py:50` and `:52` declare `BEFORE_LLM_INFERENCE` and `BEFORE_LLM_OUTPUT` as `NOT_WIRED` (the first recorded under OD-AF-54; DF-076 is a deferred LOW finding). `NOT_WIRED` is not one of the three words of the row and no scorecard row classifies it, so I do not rate HRN-08 on it. OD-AF-64 point 4 names only `AFTER_LLM_INFERENCE`.
4. Six `state_x` nodes were skipped and are not shown at M3: five Redis idempotency nodes of `test_state_x_r3_auxiliary_durable_state.py` (`q25` to `q29`; no Redis server on this machine) and one baseline reproduction node of `test_state_x_final_r1_r1_soundness.py` (baseline worktree absent). HRN-05 is rated on the mechanisms that ran; the D1 record counts the same Redis nodes as skipped. A reader who requires the live Redis provider for the durability matrix would rate HRN-05 NOT DETERMINABLE (class E).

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

The JUnit files stay local and are not published.

## 5. Owed by the Operator

No Operator decision is required to close the three NOT DETERMINABLE rows: each needs a run or a record. A decision is needed only if the INV-27 probes cannot be repeated (accept the residual without them, or require tests).

## 6. Findings for the deferred register

None outside my rows.
