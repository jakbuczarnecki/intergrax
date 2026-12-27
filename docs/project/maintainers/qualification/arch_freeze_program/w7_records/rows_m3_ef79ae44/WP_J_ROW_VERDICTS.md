# WP-J row verdicts at the pinned M3: DOC, OWN, PLG (AFS-W7-05-P290; AFS-W7-11, -13, -14)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

Independent AI row audit, not ratified by the Operator. It changes no row status, register, product file, test or gate.

## 1. Basis

| Item | Value |
| --- | --- |
| M3 (= IMPLEMENTATION_SHA = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA) | `ef79ae447d20f71099aea0a045c25c93f777cbe8` (OD-AF-78) |
| Final G2 | `75879377930b61c29c420ae3ab7aad2db47abc4e` |
| Records read at | `origin/development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`; `git diff --stat ef79ae447d 524805e7c0 -- . ':!docs'` is empty |

Short names: `W` = `docs/project/maintainers/qualification/arch_freeze_program/w7_records`, `MAN` = `docs/project/maintainers/qualification/arch_freeze_program/manifests`, `ARCH` = `docs/project/architecture`, `SAT` = `ARCH/satellites`, `GUIDE` = `docs/project/technical/guides`, `UA` = `tests/unit/architecture`, `PX` = `tests/qualification/pdc_x`.

## 2. Runs and carry-forward used by the rows

| Name | What | SHA and result | Carry-forward to M3 |
| --- | --- | --- | --- |
| CI | `ci full` run 51918289595, jobs `gate-tests-shard` (`-m "gate and not no_ci"`, paths under `tests/unit`); only files with the `gate` marker and no skip or xfail are cited from it | `b7606d2721`, success | `git diff --stat b7606d2721 ef79ae447d -- . ':!docs'` = `tests/qualification/ebh_7/_constants.py` only, which no cited file imports |
| J1 | own run, 16 files: `PX/d1` (4 files), `PX/d3/test_d3_r023_context_window_source.py`, `PX/d4/test_d4_public_api_manifest.py`, `PX/d5/test_d5_evaluators.py`, `PX/d6` (2 files), `PX/d8/test_d8_dedupe_and_aliases.py`, `tests/qualification/ebh_5/test_ebh_5_factory_rpl_one_pass.py`, `tests/unit/applications/test_nt_plg_red_first_probes.py`, `test_wb_llm_resolver_delegation.py`, `test_rw_plg05_strict_composition_installed_digest.py`, `tests/unit/integrations/test_registry.py`, `applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py` | tree with non-docs inputs equal to M3; 221 passed, 0 skipped; JUnit sha256 `275235bf5ec571d16b3d4fbdff831f670b3cd1480eea08d095504ebd9868c251` (not published) | identical inputs |
| J2 | own run, `tests/unit/integrations/registry/test_catalog_revision_and_mutation.py` | same tree; 12 passed; JUnit sha256 `6ae7ed61739aa038c65603e89a01a58cb9a3a677c1b408130728f9dd180bccde` | identical inputs |
| J3 | own run, `tests/qualification/dup_x` (7 files) | same tree; 44 passed; JUnit sha256 `042353fc50169e9ba7f81d5046fa0859eae0e4c5056d1b1fdb919f1e3e9e6993` | identical inputs |
| Gates | own runs at tree `ef79ae447d`: `check_arch_freeze_manifest_drift.py check --root .` ("final manifests of G2 `7587937793...` match the HEAD tree"), `check_no_upward_application_imports.py`, `check_closed_world_tier_gate.py`, `check_agent_registry_bypass.py`, `check_not_composed_reachability.py --closed-world` (8 capabilities, 20 entry symbols), `check_agents_no_tier3_imports.py`, `check_intergrax_no_applications_imports.py` | all exit 0 | run at M3 |

No cited node is red, so no row relies on a known-red register entry. Held product paths at M3 equal G2 (`git diff --name-only 7587937793 ef79ae447d -- intergrax agents applications scripts .github pyproject.toml uv.lock` empty, as recorded in `AFS_W6_11_M3_PIN_T3_RECORD.md`).

## 3. Verdicts

| Row | Verdict | Class | Evidence at M3 and carry-forward | Closing action |
| --- | --- | --- | --- | --- |
| FRZ-DOC-01 canonical docs match code | **FAIL** | MEDIUM | Section 4. Read and checked at tree `ef79ae447d`. | Correct the listed places; because no read of mine is a complete symbol census (see DF-228), add a documented-symbol check over the canonical set or record an Operator decision on the residue. |
| FRZ-DOC-02 no conflicting semantic authority | PASS | - | The conflicts I raised are gone at M3: Critic authority lines `ARCH/PLATFORM_FOUNDATION.md:290`, `ARCH/REASONING_AND_COGNITION.md:49`, `ARCH/NEXUS_EXECUTION_FLOW.md:827`, `ARCH/RELIABILITY_FAILURE_AND_HITL.md:57,524` name the Decision System and call the Critic retired; `ARCH/CODE_CRAFT.md:298` the same; `docs/project/maintainers/plans/CRITIC_VERIFICATION.md` is headed historical; both `ARCH/assets/decision-system-flagship-*.svg` captions agree; the second tool execution path in `SAT/TOOLS_selection_and_plugins.md` is removed. Basis is closure of every raised conflict, not a proof over the whole canon. | none |
| FRZ-DOC-03 ownership docs current | PASS | - | `MAN/ownership_manifest.json` drift gate exit 0 at M3; the `external_work` surface is corrected; the one remaining unmatched token (`intergrax/agents/persistence/*sqlite*`, `paths_checked_missing = 1`) is the verbatim register text, flagged `exists_at_baseline: false` and explained by `scope_paths_note`; the quoted gap text is dated and explained. Ownership statements on non-existent dispatch paths and gates (my N2, N8) are gone. | none (process note: `W/AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md:6` still says "PENDING REVIEW") |
| FRZ-DOC-04 boundaries and layer model current | PASS | - | `MAN/layer_manifest.json` R4 now carries the `intergrax.integrations.contracts` exemption the gate applies, forbidden edges 0; `ARCH/PLATFORM_FOUNDATION.md` "Current limitations" describes the two tier gates as implemented; `GUIDE/AGENT_CREATION_GUIDE.md` no longer names an absent boundary gate script. Gates and drift check exit 0 at M3. | none |
| FRZ-DOC-05 public contracts manifest | PASS | - | Drift check exit 0 at M3; `test_d4_public_api_manifest` 7 passed (J1); `UA/test_ebh_2d_c_r3_tier2_agent_factory_result_contract.py`, `_r4_` and `test_ebh_2a_public_contract_boundary_gate.py` (CI). The manifest's mechanical public/internal classes are not a reviewed split (FRZ-CTR-04). | none |
| FRZ-DOC-06 composition manifest to wiring | EXCLUDED (X-1) | - | OD-AF-35 O9; OD-AF-64 point 8 ("the X-1 exclusion of OD-AF-35 O9 holds at the final candidate"), ratified by OD-AF-67. Remark: the X-1 row and the Appendix line for FRZ-DOC-06 in the specification do not name the row; this verdict rests on the recorded Operator ratification. | none |
| FRZ-OWN-01 single owner | PASS | - | `UA/test_ebh_3_dependency_ownership_gate.py` (CI); attestation: `MAN/ownership_manifest.json` matches the tree (drift check at M3); owners in `qualification/platform_domain_completeness/PDC_OWNERSHIP_MATRIX.md` and `W/AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md` sections 2, 3, 3A; accepted distinct owners OD-AF-35 O2, OD-AF-38. Auditor judgement: no single gate is recorded for the whole row. | none |
| FRZ-OWN-02 no duplicate contracts | PASS | - | `test_d8_dedupe_and_aliases` 12 passed (J1); `UA/test_rw_gates_contract_census.py` (CI); DUP-X 44 passed (J3). Bounded exception OD-AF-41 ruling 8 (baseline may only shrink). Attestation: ownership manifest as in OWN-01. | none |
| FRZ-OWN-03 construction ownership | PASS | - | `UA/test_rw_gates_construction_ownership.py` (CI); `test_lkw_indexing_operation_profile` 16 passed (J1); recorded exception EX-D4-03 (lab application, outside frozen scope). Attestation: ownership manifest `composition_owner` fields, drift check at M3. | none |
| FRZ-OWN-04 no shadow authority | PASS | - | `test_d1_adversarial_lifecycle::test_r004*` 6 passed (J1); DUP-X authority gates (J3); `UA/test_ebh_2d_c_r4_canonical_runtime_agent_port.py` (CI); `check_agent_registry_bypass.py` exit 0 at M3. Attestation: ownership manifest as in OWN-01. | none |
| FRZ-OWN-05 no duplicated mechanism | PASS | - | `test_d1_discovery_owner`, `test_d3_r023_context_window_source`, `test_d8_dedupe_and_aliases` (J1); `UA/test_rw_own05_duplicate_mechanisms.py` (CI); DUP-X (J3); `assert_tool_input_safe` consumed at `intergrax/applications/_shared/application_security_wiring.py:161`. Accepted two LLM resolvers (OD-AF-35 O2). Attestation: ownership manifest as in OWN-01. | none |
| FRZ-PLG-01 platform contracts for plugins | PASS | - | `test_ebh_5_factory_rpl_one_pass` 35, `test_d5_evaluators::test_r005*` 4, red-first probes (J1); `UA/test_rw_gates_plugin_contracts.py` (CI). Inventory regenerated at M3 with `rg 'class \w*Evaluator\w*\(.*Protocol'` over `intergrax agents applications`: 26 lines, identical to `W/AFS_W7_05_9D91C812_NONRUN_evidence/plg01_single.txt`. Independent review of the comparison: agreed. It covers evaluator Protocols only, not every extension point. D4-R013 stays PASS_SCOPED (OD-PDC-SCOPE-02). | none |
| FRZ-PLG-02 external implementation without core patch | EXCLUDED (X-3) | - | Evidence file only: `qualification/platform_domain_completeness/operator_decisions/OD-PDC-SCOPE-03.md` (approved, option A); `PDC_EXCEPTION_REGISTER.md:26` EX-G-03; no `class LLMProviderRegistration` under `intergrax/` at M3. The recorded scope (LLM provider plugin layer) is narrower than the row text; the N/A WITH EVIDENCE wording is the Operator's and is not judged here. | none |
| FRZ-PLG-03 discovery owner | PASS | - | `test_d1_discovery_owner::test_r020*` 6 passed (J1); owner `intergrax/core/plugins/discovery.py`. | none |
| FRZ-PLG-04 selection owner | PASS | - | `test_wb_llm_resolver_delegation` 6 passed (J1); activation gate `intergrax/llm_adapters/llm_provider_registry.py:221`, used at `intergrax/runtime/wiring/llm_resolver.py:421`. Inventory sweep rerun at M3 (`W/AFS_W7_05_9D91C812_NONRUN_evidence/plg04_sweep.sh.txt`): 146 lines as before; without line numbers the only differences are two renames of one attribute (`kubernetes_backend` to `deployment_backend`); no switch added or removed. Independent review: agreed; the sweep is pattern-based, not a completeness proof, and inventory line citations have shifted. Scoped limitation OD-AF-28 R20 (enum and string switches, owner EBH-2F). | none |
| FRZ-PLG-05 activation and admission | PASS | - | `test_rw_plg05_strict_composition_installed_digest` 5, `PX/d6` 30 (J1); catalog revision 12 (J2); `UA/test_rw_plg07_skill_mcp_integration_self_expansion.py` (CI); not-composed closed world exit 0 at M3. | none |
| FRZ-PLG-06 package is not authority | PASS | - | `UA/test_rw_gates_plugin_contracts.py` (`test_nt_plg_06_1_*`, `07_1_*`) and `UA/test_rw_plg07_integration_registry_closure.py` (CI); red-first probes (J1). | none |
| FRZ-PLG-07 no self-expanding authority | PASS | - | `test_nt_plg_07_1_*` and `test_rw_plg07_skill_mcp_integration_self_expansion.py` (CI); red-first probe 07 and `tests/unit/integrations/test_registry.py` (J1). | none |
| FRZ-PLG-08 rollback and upgrade | RESIDUAL (UPGRADE part only) | - | Reversible and scoped part shown: `test_d1_skill_lifecycle` 17, `test_d1_upgrade_retire` 21 (J1), `UA/test_rw_plg08_dynamic_registration_scope.py` (CI). UPGRADE part: Q-RW-19 exception, confirmed by OD-AF-64 point 9, ratified by OD-AF-67; neither PASS nor N/A. | Put the exception and its reopen condition into the freeze documents, as Q-RW-19 requires (I found no such text in `MAN` or `ARCH` at M3). |

## 4. FRZ-DOC-01 facts (cause keys: non-existent symbol, removed code)

Runnable examples that raise `AttributeError`:

1. `IntegrationProfile` (`intergrax/integrations/contracts/integration_profile.py:68`) has no `resolve` method, yet 18 `profile.resolve(` calls are in canonical documents: `ARCH/INTEGRATIONS.md` (1), `SAT/INTEGRATIONS_provider_catalog.md` (2), `SAT/MODALITY_tool_surface_detail.md` (1), `SAT/PLATFORM_FOUNDATION_extended_depth.md` (2), `GUIDE/AGENT_CREATION_GUIDE.md` (3), `GUIDE/EXTENSION_AUTHOR_GUIDE.md` (9).
2. `ARCH/LLM_ADAPTERS.md:848` calls `profile.create_adapter(...)`; `LLMProfile` has no such member (the module function `create_adapter(profile)` exists).

Names of removed code, stated as current:

3. `build_contract_registry()` alias: `ARCH/INTEGRATIONS.md:795`; its removal is asserted by `UA/test_rw_debt03_removed_compatibility_surfaces.py`.
4. `execute_next_step` alias: `ARCH/AGENT_CONTRACTS_AND_ASSEMBLY.md:724,752,801`; `SAT/AGENT_CONTRACTS_AND_ASSEMBLY_extended_depth.md:975,1237,2156`.
5. `context_engineering.py` (deleted): `ARCH/CONTEXT_ENGINEERING.md:536,636`.
6. `graph_spec_to_plan.py` (now `intergrax/runtime/execution/application_graph_spec_to_plan.py`): `ARCH/NEXUS_EXECUTION_FLOW.md:1062`; `SAT/NEXUS_EXECUTION_FLOW_extended_depth.md:307`; `SAT/UNIFIED_EXECUTION_RUNTIME_runtime_extended.md:455`; `GUIDE/AGENT_CREATION_GUIDE.md:1460`.
7. Integrations `catalog_manifests.py` (deleted; only the skills one exists): `SAT/INTEGRATIONS_provider_catalog.md:188`.
8. `TaskExecutionOptions.autonomy_level` (no such field): `SAT/RELIABILITY_FAILURE_AND_HITL_production_gates.md:24`.

My earlier reads (before the 14db7353 read) did not compare function and member names, and the 14db7353 read missed the instance-method form of facts 1 and 2. The list is therefore a lower bound.

## 5. Family counters

| Family | PASS | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE | Rows |
| --- | --- | --- | --- | --- | --- | --- |
| DOC | 4 | 1 | 0 | 1 | 0 | 6 |
| OWN | 5 | 0 | 0 | 0 | 0 | 5 |
| PLG | 6 | 1 | 1 | 0 | 0 | 8 |
| Total | 15 | 2 | 1 | 1 | 0 | 19 |

## 6. Owed by the Operator

1. FRZ-DOC-01: a decision is needed if the document residue is not repaired (no recorded decision names FRZ-DOC-01 today).
2. FRZ-PLG-02: the N/A WITH EVIDENCE wording under X-3.
3. For information: the specification text does not list FRZ-DOC-06 under X-1 although OD-AF-64 point 8 applies the exclusion.

## 7. Findings for the deferred register

- None outside my rows.
