# AFS-W7 row audit WP-H at the M3 candidate 9d91c8120c

## 1. Header

- Package WP-H. Families BND (6 rows), CMP (8), CTR (6), TYP (6). Item AFS-W7-05-P78. Owning W7 tasks: AFS-W7-07 (CMP), AFS-W7-08, AFS-W7-09, AFS-W7-20 as assigned in the package order.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Audited SHA: `9d91c8120c83b6de36e1d7f164f78e351ee97002`.
- Documents read at `a804d6593af265adb1da876f7bfa9343d6b3f91d` (differs from the audited SHA under `docs/` only). Run index read at `2767e7304731afb86bbdded982fa1ef046fc3fde` (branch `afs-w7-05-p70-run-index`).
- M3 is not pinned to the audited SHA at the time of this audit. These verdicts are prepared for a pin at exactly `9d91c8120c83b6de36e1d7f164f78e351ee97002`; they become the W7 row verdicts only if M3 is pinned to exactly that SHA.
- I wrote none of the code, tests, documents or evidence audited here.
- This file changes no row status.

## 2. Counts

| Rows | PASS | FAIL | NOT DETERMINABLE | Outside W7 | Recorded exclusions |
| --- | --- | --- | --- | --- | --- |
| 26 | 22 | 3 (CTR-01, CTR-02, CTR-06) | 1 (CTR-04) | 0 | 0 |

Item-level: the G-24 order-dependence analysis of AFS-W7-07 is not closed (section 7).

## 3. Verdicts

Run names: `local:<run>` is a run of the run index (JUnit at the audited SHA). `EBH7` is the JUnit artifact of CI run 51553970662. `CI-GQ` and `CI-RT` are the jobs `gate-tests-shard (governance-quality)` and `gate-tests-shard (runtime)` of `ci full` 51553389970 attempt 2 (job success; these files carry the `gate` marker without `no_ci`, `.github/workflows/unit-tests.yml`; no node-level JUnit exists for them). Test paths under `tests/unit/architecture/` are written `ua/`, under `tests/unit/runtime/architecture/` `ura/`, under `tests/qualification/compat_x/` `cx/` (file prefix `test_compat_x_` omitted).

| FRZ_ID | verdict | evidence at NEW (node, file:line, run) | delta reading (old baseline to NEW) | gap class and closing action |
| --- | --- | --- | --- | --- |
| BND-01 | PASS | Layer model in `docs/project/architecture/PLATFORM_FOUNDATION.md` (Dependency Direction); `ura/test_hardening_3_layer_boundary_gate.py:55` `..._do_not_import_runtime_except_allowlist` (EBH7, 8 passed); ENT-A-BND-01/02 exit 0 in ENT-AUDIT FULL and FREEZE | document delta is one scan-script line | none |
| BND-02 | PASS | Directions stated in `PLATFORM_FOUNDATION.md` (about lines 297-308); `ura/...hardening_3...:72` isolated-tree negative control (EBH7); `ua/test_bnd03_tier0_upward_edges_gate.py:132,157` (CI-GQ) | same | none for the row; document edit owed (6.1) |
| BND-03 | PASS | Scope as ruled by OD-AF-28 R5: `ua/test_bnd03_tier0_upward_edges_gate.py:132` `test_tier0_has_no_static_upward_imports`, `:157` `test_lower_tiers_do_not_import_intergrax_applications`, `ua/test_bnd03b_product_manifest_registry_gate.py:53` (CI-GQ); ENT-A-BND-03; own AST scan found no edge to `agents/` or `applications/` outside `intergrax/applications` | composition changes move imports to `intergrax.applications._shared`; no new upward edge | none |
| BND-04 | PASS | `ua/test_wa_integrations_shared_leakage.py:57` `test_nt_rw_wa_01_...` (CI-GQ); `ua/test_ebh_2a_public_contract_boundary_gate.py:48,67,109` (EBH7, 17 passed); exception pointer OD-AF-38 r2 at matrix line 279 | no new private import across a layer found | none. Observations: `applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py:19-26` imports private names from `intergrax.applications._shared` (same tier, ungated); four agents import the documented build helper in `intergrax.llm_adapters._shared` |
| BND-05 | PASS | `ua/test_rw_gates_construction_ownership.py:257,297`; `ua/test_rw_bnd05_provider_switch_gate.py:161` and `..._negative_control.py:45`; `ua/test_rw_bnd05_runtime_context_construction.py:216,328` (all CI-GQ) | legal wiring builds `SkillProfile` in Tier-3 composition; no new unsanctioned construction | none |
| BND-06 | PASS | `ua/test_rw_gates_transport_semantics.py:384` `test_nt_bnd_06_1_...`, `:622` `test_nt_bnd_06_3_...` (CI-GQ); `ura/test_harness_w5_typed_observability_transport_gate.py:135-190` (CI-RT); MCP-SERVER-X limitation OD-AF-38 r3 | queueing, fastapi, interactions, human-pause changes are inside the computed inventory gate | none for the row; stale checklist claim (6.2) |
| CMP-01 | PASS | `cx/inventory_gates.py:105` `test_cx_p0_r1_q05_no_parallel_authority_in_production_inventory`, `:207` adversarial_08 (local:compatx_1) | accepted re-pin only (raw candidates 7640 to 7642; two paths accepted by OD-AF-49) | none |
| CMP-02 | PASS | `cx/persisted_r2_final_gates.py:119` `test_cx_r2_final_probe_d_version_owner_drift_fails` (local:compatx_0); `cx/versioning_r1_gates.py:83` adversarial_a missing version (local:compatx_2) | same | none |
| CMP-03 | PASS | `cx/persisted_r2_r1_gates.py:44` `..._no_missing_version_semantic_families`; `cx/persisted_r2_p0_gates.py:139` adversarial_c; `cx/persisted_schema_reconciliation.py:61` unversioned stays blocker (local:compatx_1..3). PDC-D8-R003: `tests/qualification/pdc_x/d8/test_d8_versioning_and_durable_store.py:40` and `:139` (local:pdcx_1, 15 passed). The later row audit `PDC_P7_D8_AUDIT_REPORT.md:39` replaces the baseline PARTIAL of the matrix snapshot for this row's purpose. PDC-D5-R002 is out of scope by OD-AF-41 ruling 2 | `idempotency_store.py` adds a typed unreadable-record error; no schema added without a version (compat_x inventory green) | none |
| CMP-04 | PASS | `cx/event_evolution_r3_p0_gates.py:192` probe_a unclassified payload fails, `:144` `q10_envelope_missing_unknown_fail_closed` (local:compatx_1) | line shift in one reconciliation entry only | none |
| CMP-05 | PASS | `cx/plugin_provider_r4_gates.py:112` probe_a shadow evaluator, `:329` `..._catalog_authority_exactly_one` (local:cxr4_0..3, 108 passed) | none for this surface | none |
| CMP-06 | PASS | `cx/persisted_r2_final_gates.py:128` probe_e migration owner drift fails (local:compatx_0); `cx/persisted_schema_reconciliation.py:61` | none for this surface | none |
| CMP-07 | PASS | `cx/deprecation_r5_p0_gates.py:182` probe_g temporary without removal condition (local:cxr5_0..4, 185 passed) | accepted shim delta fixture changed (OD-AF-49) | none |
| CMP-08 | PASS | `cx/inventory_gates.py:200` adversarial_07 shim discovered, `:276` registry-ownership probe (local:compatx_1); `cx/deprecation_r5_shim_reconciliation_pure.py:27` unexpected addition fails (local:compatx_2) | shim hits 29 to 31, both heuristic hits accepted by name (OD-AF-49) | none |
| CTR-01 | FAIL | Holds elsewhere: `ua/test_ebh_2a...:48` (EBH7), PDC D3-R022, R006, R009 nodes (local:pdcx_2, pdcx_4, pdcx_0; one `langchain_ollama` parameter skipped). Contradicted by section 4, cause K2 | provider loaders unchanged | code change or recorded Operator scope ruling (section 4) |
| CTR-02 | FAIL | Section 4, causes K1 and K2 | contract file unchanged | section 4 |
| CTR-03 | PASS | `ua/test_rw_ctr03_pseudo_contract_dicts.py:128,145` (CI-GQ); opaque exception list ratified by OD-AF-28 R7 | the two changed contract files add no pseudo-contract dict | none |
| CTR-04 | NOT DETERMINABLE | `arch_freeze_program/manifests/contract_manifest.json` covers the 869 modules of its two roots (`intergrax/contracts`, `intergrax/applications/contracts`); it states it holds no hand-reviewed public/internal split and claims no acceptance. 236 modules of other `*/contracts` packages are outside it | manifest roots cover the two changed contract files | class P: publish the contract manifest extended to every `*/contracts` package (or a ruling that limits the row to the two roots) with the reviewed public/internal classification |
| CTR-05 | PASS | Qualitative independent-auditor judgement under OD-AF-28 R8, rubric and census in section 7.2 | two contract files changed, neither widens a port | none |
| CTR-06 | FAIL | Section 4, cause K1; `ua/test_ebh_2i_final_rescan_gate.py:56` passes (EBH7) but reads module-level imports only | unchanged | section 4 |
| TYP-01 | PASS | DP-36 (Q2-D2) repair: `tests/qualification/ebh_6/test_ebh_6_q2d2_dual_path.py:72` (local:x_qualification_ebh_6, 8 passed); frozen-surface ratchet `ua/test_rw_typ_ratchet_baseline_unchanged_passes.py:16` (CI-GQ); own measurement: files 796, any 92, object 346, getattr 0, setattr 0, hasattr 3, equal to the baseline | two new typed members (`HumanApproverEvidence`, typed error) | none. Observations: `nexus_loop.py` has two `object`-typed event/outcome parameters older than Q2-D2; `acp_budget_enforcement.py:90-94` reads an outcome reflectively |
| TYP-02 | PASS | 92 `Any` equals the ceiling accepted by OD-AF-41 ruling 9; `ua/test_rw_typ_ratchet_new_any_fails.py:18`, `ua/test_afs_w3_16_typ_ratchet_no_headroom.py:57` (CI-GQ) | no increase | none |
| TYP-03 | PASS | Scope per DP-36 and OD-AF-11: Q2-D2 nodes as TYP-01; `ua/test_rw_typ_ratchet_new_object_fails.py:19` (CI-GQ) | no increase | none. The 346 `object` annotations have a count ratchet, no per-site inventory; the sampled ones are input validators (253 parameters named `value`) |
| TYP-04 | PASS | 3 `hasattr` refusal guards listed (OD-AF-28 R15); ratchet as above; `ua/test_ebh_2i...:56` | no increase | none |
| TYP-05 | PASS | `ua/test_rw_typ05_string_dispatch_reduction.py:106,164`, `ua/test_afs_w2_04_typ_baseline_consumed.py:40` (CI-GQ); baseline accepted by OD-AF-28 R16 | no increase | none |
| TYP-06 | PASS | `ua/test_typ06_type_ignore_cast_ratchet.py:94` (CI-GQ); ceilings `cast` 0, `type_ignore` 0 on `intergrax/contracts` (OD-AF-11 surface) | no new site | none |

No row above relies on any of the 22 nodes that were red in the run index for missing provider SDK extras (20) or without a classification (the two ECS `s5_27` nodes).

### Carry-over of runs that ended on a modified tree (specification 1.8a rule 2)

Relied runs marked `modified`: `compatx_1`, `compatx_3`. Basis for carry-over, checked in the test code: the compat_x readers enumerate `*.py` sources and `tests/fixtures/compat_x`; no file there names `ai_incident_investigation` or any of the five rewritten output files (`.json`, `.html`). Their inputs do not include those files, so the results carry over. All other relied local runs ended clean.

## 4. FAIL rows

### K1: a public contract module binds concrete tool providers (CTR-02, CTR-06). Severity MEDIUM.

- `intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py` lines 186-194: `assert_sanctioned_class_b_catalog_tool_provenance` imports, inside the function, `intergrax.tools.providers.http.class_b_qualification_provenance`, `intergrax.tools.providers.http.idempotent_post_qual` and `intergrax.tools.registry.runtime.RegisteredTool`. The same file encodes provider ids (`http_rest`, `http_idempotent_post`, `mcp_catalog`, `http.idempotent_post.qual`) in its sanctioned binding tables (about lines 101 and 117).
- Why the gates are green: `testing_support/architecture/public_contract_boundary/import_extraction.py::collect_intergrax_imports` reads module-level statements only.
- Reproduction: walk every node (not only `tree.body`) of every module under `intergrax/contracts`, apply `classify_intergrax_dependency` from the same package; the only function-local violations are these three lines.
- Supporting, not the cause: 8 registered debt entries in `debt_registry.py` (EBH2A-D-069, 076, 077, 079, 080, 095, 125, 140; removal stages EBH_2B and EBH_3); no Operator acceptance of them was found.
- Known-red row: none. No ruling found for this file (OD-AF-35 O3 covers provider switches, not this).
- Note: the matrix sections of these rows name the direct `ollama` SDK use and provider switches. This audit rates the row criterion as written.
- Closing action: move the concrete provenance check out of the contract module (held path, new G2 chain), or a recorded Operator ruling that accepts it.

### K2: media loaders call concrete integration providers directly (CTR-01, CTR-02). Severity MEDIUM.

- `intergrax/multimedia/video_loader.py` lines 9-12, 33-35, 57-58 and `intergrax/multimedia/audio_loader.py` lines 11-14, 17-18, 27 construct whisper and yt_dlp provider configurations and call the provider `opens` functions. Consumers reach them through `video_smart_loader.py` and the RAG `video_smart_parser.py`. No contract or profile resolution is between.
- Why the gates are green: the provider-switch gate scans `intergrax/runtime`, `intergrax/applications`, `applications`, `agents` and the relocated application modules (`ua/test_rw_bnd05_provider_switch_gate.py:24`), not `intergrax/multimedia`.
- Reproduction: AST scan of `intergrax/` outside `integrations/`, `runtime/`, `applications/` for imports from `intergrax.integrations.providers`; 28 modules, most of them adapter or persistence implementations; the two loaders are consumers.
- Known-red row: none found. The package that audits RPL reported the same binding under FRZ-RPL-04 (orchestrator note; its verdict file was not read).
- Closing action: resolve the two capabilities through an integration contract (held path), or a recorded Operator ruling that the loaders are sanctioned provider roots.

## 5. Operator questions

None raised by this package. (FRZ-CTR-05: the X-1 exclusion of OD-AF-35 O9 was stated at the earlier pin `aabbddf4` and is carried by no later ruling or by the X-1 row of the specification, so the row was judged.)

## 6. Document edits owed and unsupported claims

1. `docs/project/architecture/PLATFORM_FOUNDATION.md`, Dependency Direction (about line 302): "Higher tiers import lower tiers only." is contradicted by the code (Tier-0 packages import `intergrax.runtime` in about 1295 statements, ungated). Owed: replace by the scope ruled in OD-AF-28 R5 (`intergrax/` does not import `agents/` or `applications/`; `agents/` does not import `applications/`).
2. Freeze acceptance checklist, FRZ-BND-06 cell: the claim that other transport adapters (hosting, queue, MCP, HTTP) are not covered is outdated; the NT-BND-06 computed inventory gate covers them, with the MCP-SERVER-X limitation of OD-AF-38 r3.
3. Contract manifest and the EBH-2A..2D dossier named by action A4-012: the dossier was not found under `docs/`.
4. PDC requirements matrix snapshot still shows PARTIAL or ABSENT for rows with later evidence (D3-R006, D3-R022, D5-R001, D8-R003); it is a baseline snapshot, not regenerated by this audit.
5. CMP checklist cells state PASS at pre-candidate commits; they are history, not evidence at the audited SHA.

## 7. Family requirements

### 7.1 G-24 order-dependent reds (AFS-W7-07)

- Recorded in `KNOWN_RED_REGISTER.md` (KR-15, FIXED, and the G-24 note), `PDC_DEBT_REGISTER.md` A-13 and the previous CMP row record ("G-24 audit finding": separate runs do not prove order independence).
- Holding at the audited SHA: the schema-id registry part is neutralised by `tests/qualification/compat_x/conftest.py` with `_compat_x_clean_registry_state.py` (inventory reads a clean child process), and every compat_x case is green in per-scope runs (663 cases). The raw-candidate-count part and the `ollama` embedding-slug failure of `test_harness_evaluation_wiring` have no recorded cause; that file is `no_ci` and is in no run at the audited SHA.
- Not closed. Class E: one single-process pytest run of `tests/qualification/compat_x`, `tests/contract/core` and `tests/unit/applications/test_harness_evaluation_wiring.py` at the audited SHA. It exceeds the re-run budget of this audit; no such run exists in the run index or CI.

### 7.2 FRZ-CTR-05 rubric (recorded per OD-AF-28 R8) and census

- Rubric. R1: a port has one nameable responsibility, stated by its name and class or module docstring. R2: all members act on that subject (one lifecycle, or one dispatch surface). R3: a defect is a port that joins unrelated subjects with no shared invariant. Width alone is not a defect; widths are a non-blocking census.
- Census over `intergrax/contracts` and `intergrax/applications/contracts`: 869 modules, 399 Protocol or ABC classes; public methods 0 to 3: 342; 4 to 9: 53; 10 or more: 4; 75 classes have no class docstring.
- Read at member level: the 14 widest classes. `IdempotencyStore` (14), `SuspendedExecutionOperationStore` (12): one record lifecycle each. `EnterpriseReliabilityPluginGateway` (13) and `...PluginRegistry` (10): one dispatch and one resolution surface for the reliability strategy families. `HostOrchestrationApplicationWiringTarget` (9): one host-wiring surface.
- Limits and observations (non-blocking): the other classes were judged by census only. Consumers of one reliability strategy (for example compensation execution) depend on the whole gateway; this and the wiring target are candidates for later narrowing.

## 8. Own runs

No pytest run by this auditor; every relied node is in a run at the audited SHA. Read-only measurements: `scripts/maintenance/measure_frozen_contract_typ.py` (exit 0, figures in TYP-01) and AST scans described in section 4 and 7.2. No JUnit is published.

## 9. Not checked

- The full content of the 399 contract ports beyond the census and the 14 widest.
- Node-level results of the gate files that only `ci full` executes (job result relied on).
- Verdict files of the other audit packages.
- Live or environment sub-rows; none of the 26 rows has one.
