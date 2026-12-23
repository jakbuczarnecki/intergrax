# AFS-W7-05-P27: red-first evidence for the Campaign B tracked negatives (DF-040)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Status: facts record. This evidence was produced by the implementer of AFS-W7-05-P27. It is not an independent audit and
writes no verdict: the verdict on AFS-W6-02 condition 4 belongs to the independent auditor. It marks no FRZ row and makes
no Operator decision.

Registry: `tests/unit/campaign_b/_pt_t01_matrix.py` (18 rows). Finding: DF-040 in
[`ARCH_FREEZE_DEFERRED_FINDINGS.md`](../ARCH_FREEZE_DEFERRED_FINDINGS.md). Earlier samples:
[`AFS_W6_02_INDEPENDENT_VERDICT.md`](../w6_audits/AFS_W6_02_INDEPENDENT_VERDICT.md) section 7 (NT-06, NT-11).
Independent audit of this record at `998eb3e76f`:
[`AFS_W7_05_P36_DF040_INDEPENDENT_AUDIT.md`](../w6_audits/AFS_W7_05_P36_DF040_INDEPENDENT_AUDIT.md). The row classes and
texts below were corrected afterwards (AFS-W7-05-P41), so its line references point at the audited revision.

## 1. Rules applied

- RED-FIRST: the mapped file was observed failing, for a reason tied to the guarded behaviour, at a historical commit where
  the test is present and the behaviour is absent.
- DEMONSTRATED: no historical red exists (test and behaviour landed in one commit), and the mapped file was observed
  failing at the current branch head after one uncommitted edit that neutralises the guarded check. This is not a historical
  red-first observation.
- GUARD: the guarded protection already existed when the test landed and the mapped file passed at that commit. It is not
  red-first and needs the Operator ruling named in DF-040. A file whose neutralised protection is older than its test is
  also counted as GUARD; where it was not run at the landing commit, this is said.
- Row class: a row with at least one GUARD file is classed GUARD TEST, and the classes of its other files are listed. A row
  is classed RED-FIRST or demonstrated only from its non-guard files. The classes describe what was observed and claim
  nothing about AFS-W6-02 condition 4.
- Red-first is shown per file (one failing node is enough for the file), not per test node.

## 2. Row classes

| Row | Class | Basis (file: class) | Registry `baseline_red` |
| --- | --- | --- | --- |
| NT-01 | GUARD TEST | host task routing posture: GUARD (`d81f21a0c7`); the later test-only change `c7c3f68907` was not run | empty |
| NT-02 | GUARD TEST | persistence wiring nodes: GUARD (`d81f21a0c7`) | empty |
| NT-03 | SAME-COMMIT, demonstrated | inbound verifier: DEMONSTRATED | filled |
| NT-04a | SAME-COMMIT, demonstrated | serving tenant authority: DEMONSTRATED | filled |
| NT-04b | SAME-COMMIT, demonstrated | default tenant detector: DEMONSTRATED by a seeded violation, not a neutralised check (the test landed in `98892d9f8f`; `f94756388e` later removed default tenants) | filled |
| NT-05 | GUARD TEST | persistence wiring nodes: GUARD (`d81f21a0c7`) | empty |
| NT-06 | RED-FIRST | both files RED-FIRST | filled |
| NT-07 | GUARD TEST | both files GUARD | empty |
| NT-08 (CONDITIONAL) | RED-FIRST | changed-since default deny: RED-FIRST | filled |
| NT-09 | GUARD TEST | persistence: GUARD; strict finalization: DEMONSTRATED | empty |
| NT-10 | GUARD TEST | `test_a9_tenant_isolation_same_key`: GUARD (protection older than the test, not run at landing); the other two files: DEMONSTRATED | empty |
| NT-11 | GUARD TEST | legacy document scope: GUARD; LangChain bridge: DEMONSTRATED | empty |
| NT-12 | SAME-COMMIT, demonstrated | two files DEMONSTRATED | filled |
| NT-13 | GUARD TEST | consumer file: GUARD (protection older than the test, not run at landing); the other three files: DEMONSTRATED | empty |
| NT-14 | GUARD TEST | step metadata scope: GUARD; source scope seal: DEMONSTRATED | empty |
| NT-15 | SAME-COMMIT, demonstrated (one file red-first) | experiment store: RED-FIRST; harness auth and debug router: DEMONSTRATED | filled |
| NT-15e | SAME-COMMIT, demonstrated | provider invocation tenant: DEMONSTRATED | filled |
| NT-16 | GUARD TEST | EBH-7 nodes: GUARD; `xd06` credential node: GUARD | empty |

Counts over 18 rows: RED-FIRST 2 (NT-06, NT-08); SAME-COMMIT demonstrated 6 (NT-03, 04a, 04b, 12, 15, 15e; NT-04b by a
seeded violation); GUARD TEST 10 (NT-01, 02, 05, 07, 09, 10, 11, 13, 14, 16).

Before AFS-W7-05-P41 NT-10 and NT-13 were classed demonstrated. Facts checked for the change: `(tenant_id, key)` is in
`in_memory_idempotency_store.py` at `ca83689b0c^`, including in `claim()`; `if not cost.forecasting_enabled:` dates from
`80752c139e`, an ancestor of `42b85f0ff6`, whose only product change is `hook_runtime_guard.py`.

## 3. Historical runs

Each run used its own detached throwaway worktree `D:/Projekty/_wt/intergrax/p27-nt-<n>` at the named commit, removed
afterwards. Command: `uv run --directory <worktree> python -m pytest <target> -q --tb=short`, with
`UV_PROJECT_ENVIRONMENT` set to a session environment under `.tmp/session/p27/`, so the code of that commit was imported.
"Test commit" means the commit changes only tests, docs or governance files.

| Row | Target | SHA | Exit | Counts | First assertion line | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| NT-01 | `tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py` | `d81f21a0c7` (test commit) | 0 | 4 passed | none | GUARD |
| NT-02, NT-05 | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` (all NT-02 and NT-05 nodes) | `d81f21a0c7` (test commit) | 0 | 9 passed | none | GUARD |
| NT-06 | `tests/unit/applications/test_a4007_caller_import_refusal.py` | `1941a42c1d` (test commit) | 1 | 8 failed, 5 passed | `AssertionError: assert ['zz_synth_t2.agent'] == []` | RED-FIRST |
| NT-06 | `tests/unit/scripts/test_a4007_migration_gate_allowlist.py` | `1941a42c1d` (test commit) | 1 | 2 failed, 1 passed | `AssertionError: assert not True` (side effect marker exists) | RED-FIRST |
| NT-07 | `tests/qualification/trace_x/test_trace_x_p6_nt07_new_file_not_self_inventoried.py` | `609ff979b1` (test commit) | 0 | 2 passed | none | GUARD |
| NT-07 | `tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py` | `51b1f26a7a` (test commit) | 0 | 11 passed | none | GUARD |
| NT-08 | `tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py` | `94411240a0` (test commit) | 1 | 12 failed, 6 passed | `AttributeError: module 'intergrax.platform.enterprise_audit.changed_since' has no attribute 'plan_changed_since_selection'` | RED-FIRST |
| NT-09 | `tests/unit/runtime/execution/test_decision_finalization_persistence.py` | `8c537dd8c8` (test commit) | 0 | 7 passed | none | GUARD |
| NT-11 | `tests/unit/rag/document_loaders/test_legacy_runtime_document_tenant_scope.py` | `8bead01d02` (test commit) | 0 | 5 passed | none | GUARD |
| NT-14 | `tests/unit/tools/providers/rag/test_nt14_step_metadata_cannot_widen_rag_scope.py` | `1a9f34fc5c` (changes one maintenance script, no RAG product code) | 0 | 3 passed | none | GUARD |
| NT-15 | `tests/unit/experiments/test_wf_experiment_store_tenant.py` | `e06d8f77a7` (test commit) | 1 | 1 failed | `TypeError: SQLiteExperimentStore.list_experiments() got an unexpected keyword argument 'tenant_id'` | RED-FIRST |
| NT-16 | EBH-7 nodes `ten_e2e_11`, `w7 xdm_010`, `cross-domain xdm_010` | `8c9d19b835` (test commit) | 0 | 3 passed | none | GUARD |
| NT-16 | EBH-7 nodes `ten_e2e_14`, `xdm_016`, `xdm_017`, `cross-domain xdm_029` | `f913944ff6` (test commit) | 0 | 4 passed | none | GUARD |
| NT-16 | EBH-7 node `ten_e2e_04` | `54da93b1b3` (test commit) | 0 | 1 passed | none | GUARD |
| NT-16 | EBH-7 node `w6 tenant_e2e_scenario_07` | `cf788aec29` (test commit) | 0 | 1 passed | none | GUARD |
| NT-16 | EBH-7 node `w7 xdm_029` | `7e196458f7` (test commit) | 0 | 1 passed | none | GUARD |
| NT-16 | `tests/qualification/pdc_x/d6/test_xd06_provider_boundary.py::test_xd06_tenant_credential_is_not_released_for_another_tenant_scope` | `adaaa374e4` (introduces the test; the tenant check is older, `7720341bb1`, an ancestor) | 0 | 1 passed | none | GUARD |

Failing nodes of the red runs:

- NT-06 caller refusal: `test_nt_a7c_01` to `test_nt_a7c_08` (the eight `..._refuses_unregistered_...` nodes).
- NT-06 migration gates: `test_nt_a7c_09_maintenance_gate_refuses_unregistered_application_package`,
  `test_nt_a7c_10_production_gate_migrations_refuses_unregistered_application_package`.
- NT-08: `test_wd_a01_new_product_package_selects_full[intergrax/]`, `[agents/]`, `a03`, `a04`, `a05`, `a06`, `a07`, `a10`,
  `a11`, `a12`, `a13`, `a15`. Most fail because the guarded selection function and prefixes did not exist yet; `a06` fails by
  assertion on the reported rename paths and `a11` with `DID NOT RAISE <class 'ValueError'>`.
- NT-15 store: `test_experiment_store_scopes_list_and_get_by_tenant`. The store took no tenant argument at that commit, which
  is the absent behaviour. The test was added on a line of history that did not yet contain the product change `4179af4966`.

Git history used: `git log --follow --diff-filter=A` on each test file and `git log -S "def <node>("` on each mapped node.

## 4. Neutralising demonstrations

Each case ran in one detached throwaway worktree at branch head `b52e5fa006fbd500b3bb57163ab537c3f92488ba`, with the
command of section 3. One case at a time: apply the edit, run the target, restore the file bytes. No edit was committed and
the worktree was removed. "Introduced in" names the commit that landed the test. The guarded behaviour landed with it,
except: the NT-10 `test_a9` node and the NT-13 consumer file, whose neutralised protection is older; NT-10 Redis, where
`8ce6083d8e` added only the escaping of the tenant part and the edit removes the whole, older, tenant part; and NT-04b,
where the edit adds a violation and neutralises no check. Line numbers are the first replaced line. Unmodified state of the same nodes: section 5.
Path prefix `_shared/` means `intergrax/applications/_shared/`.

| Row | Target | Introduced in | Edit (before -> after) | Exit, counts | First assertion line |
| --- | --- | --- | --- | --- | --- |
| NT-03 | `test_fc3_inbound_verifier_fail_closed.py` | `00bcb13f3a` | `intergrax/runtime/interactions/verification/factory.py:150` under `mode == InboundVerifierMode.NONE`: `if lab_opt_in is None:` -> `if False:` | 1; 1 failed, 11 passed | `Failed: DID NOT RAISE SecurityConfigurationError` |
| NT-04a | `test_strict_production_serving_execution_tenant_authority.py` | `ff04086a7b` | `_shared/strict_production_serving_execution_tenant_authority.py:77` `if request_tenant != binding.authoritative_execution_tenant_id:` -> `if False:` | 1; 1 failed, 2 passed | `Failed: DID NOT RAISE <class 'ValueError'>` |
| NT-04b | `test_nt_ten_10_3_default_tenant_detector.py` | `98892d9f8f` | same file, appended at line 113: `def _p27_probe(tenant_id: str = "default") -> None: pass` | 1; 1 failed, 3 passed | `AssertionError: assert {('intergrax/..._default'): 1} == {}` |
| NT-09 (file B) | `test_wf_decision_finalization_strict.py` | `2c372ddcf0` | `intergrax/runtime/execution/decision_finalization_composition.py:47` `if not production_mode:` -> `if True:` | 1; 3 failed, 2 passed | `AssertionError: assert False` |
| NT-10 | `test_tools_side_effect_safety.py` | `6746106f92` | `intergrax/runtime/tools/in_memory_idempotency_store.py:108` and the second call: `assert_operation_identity_compatible(` -> `(lambda *_a, **_k: None)(` | 1; 4 failed, 34 passed | `Failed: DID NOT RAISE IdempotencyOperationConflictError` |
| NT-10 | `test_pcm_side_effect_coordination.py::test_a9_tenant_isolation_same_key` | `ca83689b0c` | same file, from line 71, every `(tenant_id, key)` -> `("", key)` | 1; 1 failed | `AssertionError: assert <ClaimOutcome ...ocked_active'> == <ClaimOutcome ... 'acquired'>` |
| NT-10 | `test_nt10_idempotency_store_tenant_isolation.py` | `8ce6083d8e` | `intergrax/distributed/providers/redis_idempotency_store.py:475` `tenant_part = escape_tenant_key_part(tenant_id)` -> `tenant_part = ""` | 1; 4 failed, 5 passed | `AssertionError: assert 'idempotency::c' != 'idempotency::c'` |
| NT-11 (file B) | `test_wf_campaign_b_tenant_bridge.py` | `4179af4966` | `intergrax/compat/langchain/documents.py:224` `if metadata_tenant_id.strip() != bound:` -> `if False:` | 1; 1 failed, 1 passed | `Failed: DID NOT RAISE LangChainDocumentBridgeError` |
| NT-12 | four nodes of `test_wb_llm_resolver_delegation.py` and `test_wb_llm_resolver_canonical.py` | `5c15b55cd0`, `bfc61b936d` | `intergrax/runtime/wiring/llm_resolver.py:96` `_tenant_key`: final `return tenant_id` -> `return None` | 1; 3 failed, 1 passed | `AssertionError: assert 'llm_routing_rule' not in ['llm_routing_rule']` |
| NT-13 | `test_wb_profile_projection.py` | `3306d7c1e1` | `intergrax/contracts/profile_projection.py:70` `if unmapped:` -> `if False:` | 1; 1 failed, 3 passed | `Failed: DID NOT RAISE UnmappedProfileFieldError` |
| NT-13 | `test_wb_profile_projection_registry.py` | `3306d7c1e1` | `intergrax/contracts/host_profile_slices.py:104` `MemoryProfile` `extra="forbid"` -> `extra="ignore"`, and `intergrax/contracts/profile_projection.py:89` `if self.target.model_config.get("extra") != "forbid":` -> `if False:` | 1; 1 failed, 6 passed | `Failed: DID NOT RAISE ValidationError` (`nt_wb_12[MemoryProfile]`) |
| NT-13 | `test_nt13_not_projected_values_have_a_consumer.py` | `42b85f0ff6` | `_shared/cost_forecast_wiring.py:29` `if not cost.forecasting_enabled:` -> `if False:` | 1; 2 failed, 7 passed | `AssertionError: assert {('adaptive',...ing_enabled')} == {('adaptive',...ome_webhook')}` |
| NT-13 | `test_nt13_unconsumed_profile_values_refused.py` | `9fbd1768db` | `_shared/unconsumed_profile_value_admission.py:56` `if fields:` (raise) -> `if False:` | 1; 5 failed, 5 passed | `Failed: DID NOT RAISE UnconsumedProfileValueError` |
| NT-14 (file B) | `test_rag_source_scope_seal.py` | `ed87e135a1` | `intergrax/tools/providers/rag/service.py:136` `if source_scope.is_invalid:` -> `if False:` | 1; 7 failed, 35 passed | `AssertionError: assert 'no_hits' == 'source_scope_empty'` |
| NT-15 | `test_harness_auth.py::test_sec_r1_idp_only_dependency_fail_closed` | `f22a043ee2` | `intergrax/http_auth/harness_auth.py:245` `if expected is None and identity_provider is None:` -> `if expected is None:` | 1; 1 failed | `AssertionError: assert 200 == 401` |
| NT-15 | two nodes of `test_wf_debug_tenant_authority.py` | `2c6d7af1a0` | `intergrax/debug/router.py:218` `if explicit != principal.tenant_id:` -> `if False:` | 1; 2 failed | `assert 200 == 403` |
| NT-15e | `test_afs_w3_18_provider_invocation_tenant.py` | `9ad60aada5` | `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py:497` intents `SELECT`: `AND tenant_id = ?` -> `AND ? IS NOT NULL` | 1; 3 failed, 13 passed | `AssertionError: assert ProviderInvocation(... tenant_id='tenant-a' ...)` |

Limits of single cases:

- NT-12: `test_unscoped_routing_record_is_consumed_once` stayed green with the edit; that node is not demonstrated.
- NT-13 registry file: two guards were edited, not one.
- NT-15 store (section 3): the red commit `e06d8f77a7` is on a line parallel to the product change `4179af4966`; it is a
  red without the fix, not a test that came before the fix in time.
- NT-15e: only the intents query was neutralised, not the outcomes query.

Attempts that are not evidence, recorded so that the table is not read as first-try results:

- NT-10 store safety file: the first attempt stopped in the session script (two call sites, one expected); pytest did not run.
- NT-11 bridge: the first run had no LangChain extra and ended `1 skipped`; the run in the table added
  `--extra llm-langchain-ollama`.
- NT-13 registry file: two ill-aimed edits of `PolicyRulesProfile` (`host_profile_slices.py:37`) came first. With only that
  edit, collection stopped with `ProjectionTargetIgnoresExtrasError` (exit 3, a second guard at import); with the import
  guard also off the file passed (7 passed), because `nt_wb_12` does not parametrize that class. The table shows the third run.
- NT-16 `xd06` node: neutralising both checks of `assert_tenant_consistency`
  (`intergrax/integrations/credentials/scope_validation.py:85` and `:89`) left it green (1 passed). A second tenant check in
  `intergrax/integrations/credentials/secrets_store_resolver.py` also refuses the call. The node is counted as GUARD only.

## 5. Current state of the mapped nodes

One run on this branch at `a9fc837727` (registry change committed; no product file differs from `b52e5fa006`):

`uv run --extra dev-ci --extra dev-ci-rag pytest tests/unit/campaign_b -q --junitxml=.tmp/session/p27/campaign_b.xml`

Exit 0, 123 passed in 1293.14s. The suite runs the tracked nodes of the ACTIVE rows, so the demonstrated targets of those
rows passed without the edits. NT-08 is CONDITIONAL and is not part of that node list; its evidence is historical red-first.
The extras are the ones required by `AFS_W6_11_M3_PIN_RECORD.md` for DF-036; none of the three DF-036 reds appeared.
An earlier attempt with `-p no:cacheprovider` ran no test (`ERROR: Unknown config option: cache_dir`, exit 4).

Later runs (AFS-W7-05-P41):

- NT-08 file at `998eb3e76f940725a60844f89b9b89a0bfbb0102`:
  `uv run --extra dev-ci --extra dev-ci-rag pytest tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py -q`
  gave exit 0, 19 passed.
- `tests/unit/campaign_b` at `ef41a191c4` (after the registry corrections), same extras, `-q`: exit 0, 123 passed in
  929.08s.

## 6. What remains

- Ten rows are GUARD TEST rows (NT-01, 02, 05, 07, 09, 10, 11, 13, 14, 16). NT-09, NT-10, NT-11, NT-13 and NT-14 also have
  demonstrated files.
- Six rows rest on a demonstration at the head instead of a historical red (NT-03, 04a, 04b, 12, 15, 15e; NT-15 has one
  red-first file).
- What this means for AFS-W6-02 condition 4 is stated by the independent audit linked above, not by this record.
- Registry `baseline_red` stays empty for the ten guard rows. Checklist row W6C-A3 stays unchecked.
