# WP-J independent row audit - families DOC, OWN, PLG - M3 candidate 9d91c8120c

## 1. Header

- Package: WP-J. Families: DOC (6 rows), OWN (5 rows), PLG (8 rows). Owning tasks: AFS-W7-11 (DOC), AFS-W7-13 (OWN), AFS-W7-14 (PLG). Item: AFS-W7-05-P80.
- Audited SHA (NEW): `9d91c8120c83b6de36e1d7f164f78e351ee97002`.
- Documents read at `a804d6593af265adb1da876f7bfa9343d6b3f91d` (its difference to NEW is under `docs/` only; the architecture, capability, plan, manifest, checklist, matrix, owner-list and specification paths cited here do not differ).
- Run index branch `afs-w7-05-p70-run-index` at `2767e7304731afb86bbdded982fa1ef046fc3fde` (including the addendum).
- M3 is not pinned. These verdicts count only if M3 is pinned exactly at NEW.
- I wrote none of the code, tests, documents or evidence audited here. Agent identifier: added by the recorder.
- This file changes no row status.

`AF` = `docs/project/maintainers/qualification/arch_freeze_program`; `Q` = `docs/project/maintainers/qualification`; `UA` = `tests/unit/architecture`.

## 2. Counts

| rows | PASS | FAIL | NOT DETERMINABLE | outside W7 | recorded exclusions |
| --- | --- | --- | --- | --- | --- |
| 19 | 13 | 3 | 3 | 0 | 1 (X-3, FRZ-PLG-02) |

## 3. Verdicts

Run names are those of the run index. "CI gate shard" means workflow `ci full` run 51553389970 (success) at NEW, jobs `gate-tests-shard` (`-m "gate and not no_ci"`): the named files carry the `gate` marker, have no skip or xfail marker, and sit in the shard paths (`tests/unit/architecture`, `tests/unit/context`, `tests/unit/applications`, `tests/unit/collaborative_work`). No local JUnit holds those files, so the CI job is the run for them. Local runs relied on ended on a clean tree. None of my rows relies on the 20 optional-SDK nodes or on the two ECS s5_27 nodes; no relied node is red.

| FRZ_ID | verdict | evidence at NEW (node names with run name, file:line) | delta reading | gap class and closing action |
| --- | --- | --- | --- | --- |
| FRZ-OWN-01 | PASS | `test_ebh_3_dependency_ownership_gate` 20 nodes (invuarch). Owners: `Q/platform_domain_completeness/PDC_OWNERSHIP_MATRIX.md` (status Locked), `AF/manifests/ownership_manifest.json` (FINAL), `AF/w7_records/AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md` sections 2, 3, 3A (citations spot-checked, they resolve). Accepted distinct owners: OD-AF-35 O2 (LLM resolvers), OD-AF-38 (two ProofReceipt models). This is an auditor judgement: the G02 gate map records no gate for this row (`UA/test_pt_g02_frz_regression_gate_map.py`, accepted residual). | OWN-mapped product changes (collaborative_work models, LKW governance provisioning dedupe, host composition import move, legal skill profile, worker recovery rename) assign no second owner; the LKW change removes a duplicate. | - (stale text: section 6) |
| FRZ-OWN-02 | PASS | `test_d8_dedupe_and_aliases` (pdcx_1, all passed, e.g. `test_each_artifact_contract_is_defined_exactly_once`); `UA/test_rw_gates_contract_census.py` (CI gate shard); `Q/platform_domain_completeness/PDC_P7_D8_AUDIT_REPORT.md` D8-R017 and D8-R018 PASS. Bounded exception: OD-AF-41 ruling 8, 11 duplicate pairs, baseline `UA/rw_gates_contract_census_unratified.txt` may only shrink. | `collaborative_work/repository.py` moved dataclasses to pydantic models: same contracts, no second one. | - |
| FRZ-OWN-03 | PASS | `UA/test_rw_gates_construction_ownership.py` (CI gate shard); GR-12 governance nodes passed (local runs at NEW); `Q/platform_domain_completeness/PDC_P7_D4_AUDIT_REPORT.md` D4-R020 PASS; `test_lkw_indexing_operation_profile` passed (own run WP_J_own). Recorded exception: EX-D4-03, the lab application builds its own MCP server, outside frozen scope (`AF/manifests/contract_manifest.json`). | Host composition changes move an import and delegate LKW provisioning to `applications/_shared`: same composition owner. `legal_application/host/wiring.py` adds a profile builder inside the application's own composition. | - |
| FRZ-OWN-04 | PASS | `test_d1_adversarial_lifecycle::test_r004*` 6 nodes (pdcx_1); DUP-X section 13 nodes including the shadow-authority measure (dup_x of CI 51549532238); `AgentRouter` first-routable fallback is default-deny and refused in production mode (`intergrax/runtime/nexus/agent_router.py:48-68`); `UA/test_ebh_2d_c_r4_canonical_runtime_agent_port.py` (CI gate shard); `check_agent_registry_bypass.py` exit 0. | No mapped change adds a registry, resolver or authority. | - |
| FRZ-OWN-05 | PASS | `test_d1_discovery_owner` (pdcx_2); `test_d3_r023_context_window_source` (pdcx_3): catalog beats the provider-local table; `test_d8_dedupe_and_aliases` (pdcx_1); `UA/test_rw_own05_duplicate_mechanisms.py` (CI gate shard); DUP-X section 13 nodes (dup_x). `assert_tool_input_safe` now has a consumer (`intergrax/applications/_shared/application_security_wiring.py:161`). Provider-local context-window dictionaries remain as a deprecated fallback step of one resolver (`intergrax/llm_adapters/registry/context_window.py:56-64`); accepted two resolvers: OD-AF-35 O2. | LKW indexing now reuses the shared provisioning: reduces duplication. | - |
| FRZ-PLG-01 | PASS | `tests/qualification/ebh_5/test_ebh_5_factory_rpl_one_pass.py` 35 nodes (CI 51553964131, 51553970662); `test_d5_evaluators::test_r005*` 4 nodes (pdcx_0); `test_nt_plg_red_first_probes` (own run); `UA/test_rw_gates_plugin_contracts.py` (CI gate shard). D4-R013 host plugins: PASS_SCOPED exclusion (OD-PDC-SCOPE-02). Evaluator inventory covers the 25 evaluator Protocols only; it is not a census of every extension point. | Provider implementation changes keep the platform contracts. No added or removed product line of OLD..NEW introduces a new Evaluator class. | - |
| FRZ-PLG-02 | PASS (evidence file only) | `Q/platform_domain_completeness/operator_decisions/OD-PDC-SCOPE-03.md` APPROVED Option A; `PDC_EXCEPTION_REGISTER.md:26` EX-G-03; no `LLMProviderRegistration` under `intergrax/` at NEW. The record covers the LLM provider plugin layer (PDC-D3-R020), narrower than the row text. Recorded exclusion X-3; its wording is reserved to the Operator and not judged here. | No change to the excluded layer. | - |
| FRZ-PLG-03 | PASS | `test_d1_discovery_owner::test_r020_only_the_discovery_owner_scans_setuptools_entry_points`, `::test_r020_discovery_primitives_are_defined_only_by_the_owner` (pdcx_2); owner `intergrax/core/plugins/discovery.py`; `test_external_chunker_entry_point_uses*` (x_unit_rag). | No mapped change touches discovery. | - |
| FRZ-PLG-04 | PASS | `test_wb_llm_resolver_delegation` 6 nodes (x_unit_applications); activation gate `LLMAdapterRegistry.require_capabilities` (`intergrax/llm_adapters/registry/llm_provider_registry.py:60,221`); `AF/w7_records/AFS_W7_14_PLG04_PROVIDER_SWITCH_INVENTORY.md`: scoped limitation OD-AF-28 R20 (enum and string switches, owner EBH-2F). My re-run of its sweep gave an identical 146-line result; the sweep is pattern-based, not a completeness proof. | No added or removed product line of OLD..NEW matches the sweep patterns. | - |
| FRZ-PLG-05 | PASS | `test_rw_plg05_strict_composition_installed_digest` 5 nodes (g_apps); `test_d6_r016*` 17 nodes (pdcx_1, pdcx_4); `test_nt_plg_07_2*` 5 nodes (invuarch); catalog revision `test_rev*` 8 nodes (invcat); A4-044 closed as delivered fix; `check_not_composed_reachability.py --closed-world` exit 0. | `device_availability` probe and provider changes add no activation path; the legal skill profile enables only skills whose tools and required skills are available (no test found by name for this builder). | - |
| FRZ-PLG-06 | PASS | `test_nt_plg_06_1_every_package_is_in_the_inventory`, `::test_nt_plg_06_1_gate_detects_unlisted_package`, `test_nt_plg_07_1_capability_beyond_manifest_is_refused` in `UA/test_rw_gates_plugin_contracts.py` (tools, skills, integrations; CI gate shard); `test_nt_plg_red_first_probes::test_nt_plg_06_strict_manifest_gate_must_not_downgrade_product_to_lab` (own run); GR-11 nodes (x_qualification_governance); `UA/test_rw_plg07_integration_registry_closure.py` (CI gate shard). | Lazy package exports and provider changes register nothing new. | - (stale checklist cell: section 6) |
| FRZ-PLG-07 | PASS | `test_nt_plg_07_1_capability_beyond_manifest_is_refused`, `::test_nt_plg_07_1_replacing_another_bundles_tool_is_refused` (CI gate shard); `test_nt_plg_07_2*` 5 nodes (invuarch); `test_nt_plg_red_first_probes::test_nt_plg_07_capability_payload_must_not_exceed_declared_contract_after_policy` (own run); `tests/unit/integrations/test_registry.py` (own run). | No mapped change widens a capability set. | - |
| FRZ-PLG-08 | NOT DETERMINABLE | Reversible and scoped part has evidence: `test_d1_skill_lifecycle` 17 (pdcx_3), `test_d1_upgrade_retire` 21 (pdcx_4), `UA/test_rw_plg08_dynamic_registration_scope.py` (CI gate shard). Register row Q-RW-19 (`Q/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:58`): the UPGRADE part is neither PASS nor N/A until UPGRADE is built, and the exception with a reopen condition goes into the freeze documents. No such text is in `AF/manifests` or `docs/project/architecture`, while `upgrade_agent` is in the tree (`intergrax/agent_distribution/admin_service.py:938`, added 2026-11-12, before the ruling) and OD-AF-35 O7 (2026-12-20) still names UPGRADE as missing under LIM-05. | No mapped change touches registration scope or reversal. | O: "Does the Q-RW-19 exception for the UPGRADE part of FRZ-PLG-08 still stand at NEW, or does the governed `upgrade_agent` operation satisfy it?" |
| FRZ-DOC-01 | FAIL (LOW) | See section 4. | DOC-mapped changes do not correct the three statements. | - |
| FRZ-DOC-02 | NOT DETERMINABLE | Seen resolved: PLATFORM_FOUNDATION states one authoritative layer-rule section (A4-011, lines 297-319 area); `capabilities/architecture/MCP_SERVER.md:3` delegates stage status to the roadmap (A4-021); `CRITIC_VERIFICATION.md:3` is marked legacy (D5-R016). Not traced to a closing record: PDC-D4-R019 (sandbox isolation wording), PDC-D6-R025 (certification-label contradiction). The only automated node at NEW for this row is the annex C manifest alignment (ENT-A, CI 51549507150), which does not cover canon-wide authority. | Not decidable from the delta alone. | E: a canon-wide semantic-authority conflict review at NEW, recorded, covering PDC-D4-R019 and PDC-D6-R025. |
| FRZ-DOC-03 | FAIL (LOW) | See section 4. | Ownership manifest and owner documents are unchanged between NEW and the documents-read HEAD. | - |
| FRZ-DOC-04 | FAIL (MEDIUM) | See section 4. | DOC-mapped changes do not correct the manifest rule or the limitation bullet. | - |
| FRZ-DOC-05 | PASS | `check_arch_freeze_manifest_drift.py check --root .` exit 0 (final manifests of G2 `ac333eac83` match the tree); public API manifest nodes of D4 7 passed (pdcx_3); `UA/test_ebh_2d_c_r3_tier2_agent_factory_result_contract.py`, `_r4_` (CI gate shard); `AGENT_CONTRACTS_AND_ASSEMBLY.md:207-220` documents `Tier2Agent` and `RoutableTier2Agent` (A4-014). Note: the contract manifest classes (855 PUBLIC_CANDIDATE, 2 INTERNAL, 12 PLANNED_MOVE) are mechanical; a reviewed public/internal split is not claimed and belongs to FRZ-CTR-04. | No contract change in the delta that the drift gate does not reflect. | - |
| FRZ-DOC-06 | NOT DETERMINABLE | Drift check exit 0 shows the manifest listing matches the tree. The row delta asks for a manifest-to-wiring match; OD-AF-35 O9 excluded the wiring gate under X-1 at the earlier pin `aabbddf4` only, the specification X-1 row does not list FRZ-DOC-06, and no later ruling carries the exclusion. No wiring gate runs at NEW. | No delta adds the wiring gate. | E: the `composition_manifest` wiring gate (seeded-red plus green node) at NEW. |

## 4. FAIL rows

No FAIL has a known-red register row: all three are document or manifest contradictions, not red nodes.

### FRZ-DOC-04 (dependency and layer model current) - MEDIUM - cause key DOC04-LAYER-MODEL

1. `AF/manifests/layer_manifest.json:13`, rule R4, says Tier-2 `agents/` must not import `intergrax.integrations.*` and names `scripts/maintenance/check_agent_registry_bypass.py` as its source. That gate allows `intergrax.integrations.contracts` leaves (lines 13-14 and 22). The manifest therefore records forbidden edges (5 in `agents/external_contractor_adapter`, 1 search provider contract in `agents/web_search_qualifier`) for imports the enforced gate accepts.
2. `docs/project/architecture/PLATFORM_FOUNDATION.md:89` says tier-boundary enforcement is partial with manually enumerated scanner roots and classification open; line 317 of the same file says `check_no_upward_application_imports.py` scans `agents/` and `intergrax/` recursively, and line 352 names the closed-world tier gate as implemented.

Reproduction: run `uv run python scripts/maintenance/check_agent_registry_bypass.py` (exit 0, "OK") and compare with the `forbidden_edges_by_rule` R4 counts in the manifest; read the cited lines.

### FRZ-DOC-01 (canonical docs match code) - LOW - cause key DOC01-STALE-TEXT

1. `PLATFORM_FOUNDATION.md:89` (above).
2. `AF/manifests/README.md:3` says the four final manifests are generated from G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`; all JSON manifests carry baseline `ac333eac83a428f0db1f986fe63234cfb826320f`.
3. `AF/manifests/composition_manifest.json`: 11 entries say `non_composition_gate` "PENDING ... not built here"; `scripts/gates/not_composed_closed_world.py` with `UA/test_afs_not_composed_closed_world.py` exists and covers several of them (agent distribution, agent registry, skill host lifecycle, LLM resolver, Nexus artifacts).

Reproduction: read the cited lines; `check_not_composed_reachability.py --closed-world` exit 0 ("8 capabilities, 20 declared entry symbols").

### FRZ-DOC-03 (ownership docs current) - LOW - cause key DOC03-OWNERSHIP-MANIFEST

1. `AF/manifests/ownership_manifest.json:14` and `:66` name code surfaces that are not in the tree (`paths_checked_missing = 2`): `intergrax/integrations/providers/external_work/*` and `intergrax/agents/persistence/*sqlite*` (no file matches; the SQLite code there is in `checkpoint_store.py` and `compensation_queue_store.py`). The second comes from `tests/qualification/ebh_5/_fixed_substrate_registry.py:40`.
2. `ownership_manifest.json:69` quotes "none exists; known ownership gaps (no owner ...)" inside the FINAL manifest; the manifest exists and `AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md` section 3A names an owner for each quoted gap.

Reproduction: `ls intergrax/integrations/providers/external_work` (absent); `ls intergrax/agents/persistence/*sqlite*` (no match).

## 5. Operator questions

1. FRZ-PLG-08: does the Q-RW-19 exception for the UPGRADE part still stand at NEW, or does the governed `upgrade_agent` operation satisfy it?

For information, not a question of this audit: if the Operator prefers to extend the OD-AF-35 O9 exclusion of the FRZ-DOC-06 wiring gate to this candidate instead of building the gate, that is the Operator's ruling.

## 6. Document edits owed and unsupported claims

A producer applies these, not the auditor.

| place | edit |
| --- | --- |
| `docs/project/architecture/PLATFORM_FOUNDATION.md:89` | Replace the bullet with: "Tier-boundary enforcement: `scripts/check_no_upward_application_imports.py` scans `agents/` and `intergrax/` recursively and `scripts/maintenance/check_closed_world_tier_gate.py` is the closed-world gate; certification stays with the FRZ-BND rows." |
| same file, after line 324 (DP-13 note) | Append a dated note: "At candidate `9d91c8120c` no module under `intergrax/runtime` imports `intergrax.applications`." |
| `AF/manifests/layer_manifest.json` R4 (through its generator) | Rule text: "Tier-2 agents/ must not import intergrax.integrations.* other than intergrax.integrations.contracts leaves, or intergrax.tools.* directly (registry bypass); agents/__init__.py is allowlisted"; regenerate the edge counts. |
| `AF/manifests/README.md:3` | Replace `a07699795568a1778e1e7a49528eaccc4d3ee721` with `ac333eac83a428f0db1f986fe63234cfb826320f`. |
| `AF/manifests/composition_manifest.json` (through its generator) | For entries covered by the closed-world gate, replace "PENDING ... not built here" with the gate path. |
| `ownership_manifest.json` / `_fixed_substrate_registry.py:40` | Correct the two missing surfaces or state why none exists in the tree; drop or date the quoted "none exists" text. |
| `AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md:6` | Record the outcome of the independent citation check in place of "PENDING REVIEW". |
| Checklist, DOC-01 to DOC-04 and DOC-06 evidence cells | The cells are empty although `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md` states the rows reference its batch evidence. |

Unsupported or stale checklist claims:

- FRZ-PLG-06 cell: "tool/skill/MCP/integration packages not covered" is out of date for tools, skills and integrations (inventory gate above); the label `G11-17` matches no catalog row id. The GR-11 evidence it cites is from an earlier SHA.
- FRZ-PLG-07 cell: cites only the HARNESS-W6 scoped statement from an earlier SHA.
- Claims in the other cells of these rows are scoped to earlier SHAs ("not global PASS") and were not used as evidence.

## 7. Family requirements

Family acceptance needs OPEN = 0 and BLOCKED = 0 apart from recorded X-1 and X-3 rows.

- OWN: all 5 rows PASS on the audit; prerequisites AFS-W3-02, W3-20, W6-04 were not re-audited.
- PLG: 7 PASS (FRZ-PLG-02 on its evidence file), FRZ-PLG-08 open on one Operator question.
- DOC: not met. 3 FAIL, 2 NOT DETERMINABLE, 1 PASS.

## 8. Own runs

One pytest run, my own verification (3 of at most 12 files), for files in no run at NEW:

`uv run --extra dev-ci --extra dev-unit-cert pytest tests/unit/applications/test_nt_plg_red_first_probes.py tests/unit/integrations/test_registry.py applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py -q -rs -p no:randomly --basetemp=.tmp/pt/j1 --junitxml=.tmp/w7rows/WP_J_own.xml`

Exit 0, "35 passed, 1 warning". JUnit published as `WP_J_own.xml` in this folder (hostname redacted), sha256 `d5d0f888449100428de6aa1bb835273b47d89e551319bb97c9341f8c27dc15b3`.

Static checks (all exit 0): `check_arch_freeze_manifest_drift.py check --root .`; `check_agent_registry_bypass.py`; `check_no_upward_application_imports.py`; `check_not_composed_reachability.py --closed-world`.

## 9. Not checked

- Passing status of CI-gate-shard nodes is taken from the job conclusion, not from per-node JUnit.
- R6 citations were spot-checked, not all opened.
- Relative links outside `docs/project/architecture` (212 broken links seen in ADR entries, guides and others) were not triaged and do not carry any verdict here.
- Prerequisite tasks of the three families and the PDC per-finding history beyond the rows named above.
- Excluded parts: the X-3 exclusion wording.

## Leg 2 (2026-12-24): rows re-rated on the P96 and P89 records

Candidate unchanged: `9d91c8120c83b6de36e1d7f164f78e351ee97002`; verdicts count only if M3 is pinned at exactly that SHA. Records read at branch commits (not merged): `afs-w7-05-p96-doc02-review` @ `4c1ea731056377deabb68ca0f4f313fd145ca494` (`w7_records/AFS_W7_05_P96_DOC02_AUTHORITY_REVIEW_RECORD.md`) and `afs-w7-05-p89-doc-rows` @ `efedf6e9078a54801cb0ffb2d074f2f7f9f94745` (`w7_records/AFS_W7_05_P89_DOC_ROWS_CORRECTION_RECORD.md`; diff against the candidate under the architecture documents and manifests: `PLATFORM_FOUNDATION.md:89` and manifests `README.md:3,56` only). No test was run. Abbreviations: `ARCH` = `docs/project/architecture`, `MAN` = `arch_freeze_program/manifests`.

| Row | Previous | New | Record and place read | Reason |
|---|---|---|---|---|
| FRZ-DOC-02 | NOT DETERMINABLE | FAIL (MEDIUM) | P96 @ `4c1ea731`, sections 3.3, 7, 8; lines re-read at the candidate | The review records one known finding still conflicting (PDC-D5-R016) and one new conflict (NC-1). Both hold at the candidate: canonical authority says the Critic runtime is retired (`ARCH/DECISION_SYSTEM.md:11`, `ARCH/DECISION_VERIFICATION.md:11`), while `ARCH/PLATFORM_FOUNDATION.md:290`, `ARCH/REASONING_AND_COGNITION.md:49`, `ARCH/NEXUS_EXECUTION_FLOW.md:827` and `ARCH/RELIABILITY_FAILURE_AND_HITL.md:524` name the Critic as CURRENT, and `docs/project/maintainers/plans/CRITIC_VERIFICATION.md:8` keeps the plan hub for "CURRENT CVL implementation" against its own legacy note at `:11`. This is conflicting semantic authority. The five findings reported resolved were not re-verified one by one; the verdict does not depend on them. |
| FRZ-DOC-01 | FAIL (LOW) | FAIL (LOW) | P89 @ `efedf6e9`, diff and "left uncorrected" table; tree at the candidate | Corrected and accepted: the tier-boundary bullet (`ARCH/PLATFORM_FOUNDATION.md:89`, agrees with `scripts/check_no_upward_application_imports.py` scan roots) and the G2 SHA in `MAN/README.md`. Still contradicting the code: `MAN/composition_manifest.json` PENDING entries stating gates are not built although `scripts/gates/not_composed_closed_world.py` and its test cover several; `MAN/layer_manifest.json:13` rule R4 (see DOC-04); the "CURRENT: Critic" statements listed under DOC-02, while the tree at the candidate holds only Critic migration modules (`intergrax/runtime/migration/`), no Critic runtime. `ARCH/PLATFORM_FOUNDATION.md:334-335` is inside a subsection dated to audit snapshot `4c92e0a0` and is not counted. Cause key DOC01-STALE-TEXT. |
| FRZ-DOC-03 | FAIL (LOW) | FAIL (LOW) | P89 @ `efedf6e9`, "left uncorrected" table; `MAN/ownership_manifest.json` | The ownership manifest is unchanged: `:14` and `:66` name surfaces that are not in the tree, `:69` states that no owner list exists. The generator being a held path explains the omission and does not make the document current. Cause key DOC03-OWNERSHIP-MANIFEST. |
| FRZ-DOC-04 | FAIL (MEDIUM) | FAIL (MEDIUM) | P89 @ `efedf6e9`, diff and "left uncorrected" table; `MAN/layer_manifest.json:13` | The stale enforcement bullet (`PLATFORM_FOUNDATION.md:89`) is corrected. The dependency model itself is unchanged: rule R4 forbids all `intergrax.integrations.*` imports and lists six forbidden edges, while the gate it cites (`scripts/maintenance/check_agent_registry_bypass.py`) allows `intergrax.integrations.contracts` leaves. Cause key DOC04-LAYER-MODEL. |

Closing actions for the open rows of this leg (all D-IN; where a manifest is generated, the change goes through its generator `scripts/maintenance/check_arch_freeze_manifest_drift.py`, a held path, followed by the drift check):

- FRZ-DOC-02: correct the CURRENT/TARGET Critic statements at the four `ARCH` lines above, at `plans/CRITIC_VERIFICATION.md:8`, and in the two `ARCH/assets/decision-system-flagship-*.svg` captions (NC-1), so that the Decision System is the only current authority; then re-check those lines at the new SHA.
- FRZ-DOC-01: the same Critic statements; update the `composition_manifest.json` PENDING entries to the existing gates (keeping PENDING only where no gate covers the entry); correct R4 as under DOC-04.
- FRZ-DOC-03: correct `ownership_manifest.json` lines 14, 66 and 69 (real surfaces; reference the R6 semantic-owner list).
- FRZ-DOC-04: give R4 the `intergrax.integrations.contracts` exemption of the gate and remove the six accepted edges.

Package counts after leg 2 (19 rows): 13 PASS / 4 FAIL / 2 NOT DETERMINABLE (FRZ-DOC-06, FRZ-PLG-08).
