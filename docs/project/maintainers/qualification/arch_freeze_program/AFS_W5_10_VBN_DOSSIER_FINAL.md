# AFS-W5-10 VBN dossier final (sections 2.1-2.7 and SQLite annex)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-10; N5 input).

> **Status: final W5 dossier, NOT independently accepted.** It is the input to AFS-W7-04 (PT-VBN), which is the only step that can give the seven verdicts (N5). Nothing here is a PASS, a freeze claim, an FRZ-RPL promotion, or a closure of FIND-VBN-PARTIAL. "Counted", "present" and "read" describe the tree below and nothing else. It supersedes the W2 draft [`ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md`](../ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md) (left unchanged, still says 39 touchpoints) and the early annex draft [`continuation/W5_VBN_SQLITE_ANNEX_DRAFT.md`](continuation/W5_VBN_SQLITE_ANNEX_DRAFT.md) (see section 4 for what in it is stale). Update 2026-12-21: the independent verdict at M3 (7/7 PASS and the SQLite annex PASS, scoped by OD-AF-26) is published in [`w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md`](w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md); the status text above is the earlier text.

## 0. Pins and method

| Item | Value |
| --- | --- |
| FCS (measured tree, LOCKED by OD-AF-13) | `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` |
| G2 | `bcb445293091656b47c22d6589b23398c0c23666` |
| Re-verified (2026-12-21) | Re-verified by AFS-W7-04 at M3 = FCS `026479a835588a281517cf302e390e6770b725bc`, G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`; see the [verdict record](w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md). The two pins above are the earlier text. |
| Product delta G2..FCS | `git diff --stat G2 FCS -- intergrax agents applications scripts .github` is empty (13 commits, docs/tests/governance records only). The product tree read below is therefore the G2 tree. |
| Test-side delta G2..FCS | `tests/qualification/ebh_5/`: `_sqlite_touchpoint_registry.py` (+6, the `selection_report.py` row, PR #2038) and `test_ebh_5_proof_integrity_gates.py` (+3/-1); `tests/qualification/ent_audit_x/`: no change |
| Method | Pure accessor calls of the EBH-5 register modules (read-only, nothing written to the repository, no pytest run by this item) plus reading and grepping the product files named. Script: scratch only (`.tmp/session/w510/`), not committed. |
| Checkpoint runs at FCS (reused, not repeated) | governance-fast run `49859254992` (JUnit 4908/0/0/2); ci full run `49859389148` (success) |

What the checkpoint runs do and do not show: they are green full-suite runs at FCS. This item did not establish that they execute the EBH-5 / ENT VBN files with `ENT_AUDIT_X_SEMANTIC=1`; no VBN-specific pass is claimed from them. The VBN replay is a W7-04 step.

Changes in the tree since the W2 draft (`332c5217c`) that make draft numbers stale: SQLite touchpoints 39 -> 54 (section 3), and the versioned-store work on the ADAS, accounting and trusted-experience stores (section 3, rows). Counts for 2.1-2.4 and 2.6 are unchanged from the draft.

## 2.1 Vendor/backend dependency inventory

Source: `tests/qualification/ebh_5/_vendor_backend_inventory.py`, `_inventory_closed_world_validation.py`; drift gate `tests/qualification/ent_audit_x/acceptance/test_ent_a_vbn_inventory_drift.py`.

| Measure at FCS/G2 | Value |
| --- | --- |
| Concern records | 69 |
| `unclassified` | 0; `inventory_validation_errors()` returns 0 errors |
| Classification | REPLACEABLE_QUALIFIED 48 / FIXED_SUBSTRATE 17 / INTERNAL 4 / NOT_YET_QUALIFIED 0 |
| `extensibility_promised` | yes 47 / partial-with-evidence 9 / no 13 |
| Conclusion | ACCEPTED 69 (a register field; `production_effective` True 67, False 2) |
| Roadmap domains 1-31 | 25 COVERED, 6 N/A-with-evidence (4 cache, 10 distributed coordination, 19 logging, 20 metrics, 28 network/HTTP, 30 evaluation/analytics); annex [`ANNEX_D_VBN_DOMAINS_1_31.md`](../ent_audit_x/ANNEX_D_VBN_DOMAINS_1_31.md) |
| CONFIG-X historical 54 | reconciliation module `_config_x_reconciliation.py`; equivalence with the 69 is not assumed (unchanged from the draft) |

Open for W7-04: independent replay of `unclassified=0`, domain accounting, drift gate.

## 2.2 Core hardcoding findings register

Gates: `test_ebh_5_mechanical_exit_gates.py`, `test_ebh_5_proof_integrity_gates.py`, `test_ebh_5_l2_integrity_gates.py`; ENT `test_ent_a_vbn_core_hardcoding.py`, `_shadow_selection.py`, `_silent_fallback.py`, `_contract_leakage.py`. Register: [`EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md`](../EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md); engineering evidence [`ARCH_FREEZE_B2_VBN_CURRENT_HEAD_EVIDENCE.md`](../ARCH_FREEZE_B2_VBN_CURRENT_HEAD_EVIDENCE.md).

| Input | State at FCS |
| --- | --- |
| A4-018 (direct `ollama` SDK use, 5 import sites at older baseline `7960ae7f6`) | Not re-measured here and not classified here (sanctioned adapter or PROHIBITED is the independent reviewer's call at W7-04). Routed to the RW runtime train; the dispositions of that train are in the register, not re-derived. |
| PDC-D3-R019 (provider `DEFAULT_MODEL` constants, `LLMProfile.lab`, RAG default embedding provider) | Open input; must end fixed, N/A with evidence, or out of scope by Operator decision. Not decided here. |
| ROADMAP-REPLAY-X `vendor_neutrality_replay_failures` | Draft quoted a count of 1 at an older baseline. Not re-proved here: that is the replay gate of AFS-W5-01 / W6. |
| `prohibited_unresolved` | Not measured here (PT-Q13 certifying run). |

## 2.3 Cross-layer replaceability matrix

Source: `_replaceability_matrix.py`, `_dual_slug_rpl_ef_matrix.py`; ENT `test_ent_a_vbn_replaceability_matrix.py`.

| Measure at FCS/G2 | Value |
| --- | --- |
| Matrix rows | 56 (fields `rpl_a`..`rpl_h`, alternate ref, behavioral proof ref, regression gates) |
| RPL-H | REPLACEABLE-QUALIFIED 48 / FIXED SUBSTRATE-RATIFIED 6 / INTERNAL 2; `undocumented_qualified_rows()` empty |
| Inventory vs matrix (reconciliation the draft left open) | 69 inventory records minus 56 matrix rows = 13; the 13 inventory concerns missing from the matrix are exactly the 13 with `extensibility_promised = no` (set equality checked); no matrix row lacks an inventory record. |

## 2.4 Fixed substrate registry

Source: `_fixed_substrate_registry.py`, `_fixed_substrate_rpl_proofs.py`. 5 decision records, `fixed_substrate_validation_errors()` empty. Every record is `RATIFIED - SCOPED QUALIFICATION EVIDENCE` (Operator or PROD-Q scoped), none independent:

| Substrate id | Independent ratification |
| --- | --- |
| `runtime-sqlite-persistence-bundle` | RATIFIED, scoped (AFS-W7-04 record, 2026-12-21; earlier text: REQUIRED, OPEN (W7-04)) |
| `single-node-profile-v1-sqlite-triad` | RATIFIED, scoped (AFS-W7-04 record, 2026-12-21; earlier text: REQUIRED, OPEN (W7-04)) |
| `lab-adaptive-sqlite` | RATIFIED, scoped (AFS-W7-04 record, 2026-12-21; earlier text: REQUIRED, OPEN (W7-04)) |
| `ebh7-conversational-memory-sqlite-lab` | RATIFIED, scoped (AFS-W7-04 record, 2026-12-21; earlier text: REQUIRED, OPEN (W7-04)) |
| `ebh7-integration-single-slug-vendor-slice` | RATIFIED, scoped (AFS-W7-04 record, 2026-12-21; earlier text: REQUIRED, OPEN (W7-04)) |

Gaps unchanged from the draft and still without a record (superseded 2026-12-21: both now have OD-AF-26 R1 and R2): (1) SQLite single writer (EX-G-01 / PDC-D7-R012), see section 3.3 and Pending Operator; (2) in-memory graph defaults (plan section H) has no decision record. Promised-extensible concerns classified fixed or internal (8, confirmed by set difference): `application.composition_root`, `prodq.colocated_runtime_adapter_isinstance` (promise `yes`); `memory.sqlite.conversational`, `integration.billing_meter`, `managed_retrieval`, `ml_inference_host`, `model_serving_runtime`, `vision_serving` (promise `partial`). Each is a confirm-or-withdraw point for the independent reviewer.

## 2.5 Reachability / production-path proofs

Source: `test_ebh_5_reachability_gates.py`, `_runtime_platform_concerns.py`; ENT `test_ent_a_vbn_reachability.py`. The sandbox-provider closed-world figure (24 of 25 provider modules reachable only through lazy imports; no live run) was measured at the older baseline `7960ae7f6` and is not re-measured here; those providers are NOT_CLAIMED as production sandbox providers by OD-AF-18. "Reachable" is an over-approximation. Graph skip removal in the reachability gate (EDER-D-0219) has no recorded run in this item; the recovery claim for SQLite remains with section 3 and W7-04.

## 2.6 Behavioral qualification

Source: `_behavioral_proof_registry.py`; suites `test_ebh_5_behavioral_proofs.py`, `_package_c.py`, `_package_c_v2.py`; ENT `test_ent_a_vbn_obs_ops_coupling.py`.

| Measure at FCS/G2 | Value |
| --- | --- |
| Behavioral registry entries | 56 (`QUALIFIED_CONCERN_IDS`, one proof node each) |
| Qualified matrix rows | 48 |
| Reconciliation the draft left open | The 8 extra registry entries are exactly the 8 promised-extensible concerns classified fixed/internal listed in 2.4 (set difference checked, 0 qualified rows without an entry). The registry therefore covers every qualified row plus those 8; whether the 8 proofs support a promise or a withdrawal is the W7-04 point of 2.4. |

The required level (full matrix at EBH-7 level) is replayed at W6/W7, not here.

## 2.7 Current-head rollup

| Item | State |
| --- | --- |
| ENT VBN domain (L2-VBN-ENT) | 12 modules in the acceptance folder (9 by `test_ent_a_vbn_*.py` plus `test_ent_a_ent_a_vbn_01..03`); 12/12 with `ENT_AUDIT_X_SEMANTIC=1` is required at the M3 replay, not claimed here. SQLite effective gate: `test_ent_a_vbn_sqlite_effective.py`. |
| Targets at M3 | `prohibited_unresolved = 0`, `promised_unqualified = 0`. At FCS the inventory holds 0 NOT_YET_QUALIFIED records; `prohibited_unresolved` not measured. |
| Verdict | Earlier text: none, sign block OPEN (W7-04, evidence SHA = M3). Updated 2026-12-21: the independent verdict at M3 is published in [`w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md`](w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md). |

## 3. SQLite annex (8 questions), measured at FCS/G2

Touchpoint register `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py`; schema [`VENDOR_BACKEND_NEUTRALITY_AND_REPLACEABILITY_EVIDENCE.md`](../VENDOR_BACKEND_NEUTRALITY_AND_REPLACEABILITY_EVIDENCE.md) section 3; prior annex [`EBH_5_SQLITE_ANNEX.md`](../EBH_5_SQLITE_ANNEX.md).

### 3.1 Counts

| Measure | Draft dossier (`332c5217c`) | Annex draft (`736a978d`) | FCS/G2 |
| --- | --- | --- | --- |
| Register entries | 39 | 53 | **54** |
| Closed-world discovery of connect paths under `intergrax/` | 39 | 53 | **54**, symmetric difference with the register empty |
| Classification adapter / fixed substrate / internal / requires decision | 5 / 22 / 12 / 0 | 5 / 24 / 24 / 0 | **5 / 24 / 25 / 0** |

The 54th row is `intergrax/runtime/adaptive/agent_design_search/selection_report.py` (INTERNAL; "ADAS per-run selection report store - tenant-scoped, write-once; no production persistence authority"), added by PR #2038 (AFS-W3-22-P68). It is versioned (below). All 39 and 14 earlier paths remain registered. The count this dossier states, as measured: **54**.

### 3.2 Versioning and migration of the 15 post-draft touchpoints (the 14 of the annex draft plus the 54th), re-read at G2

The annex draft recorded 11 of its 14 as unversioned and flagged F-01..F-12. The product tree changed between `736a978d` and G2 (119 files), and ten of the 14 stores now carry a version (rows 3, 4, 5, 7, 8, 9, 10, 11, 12, 13). Read from code (grep for `schema_version`, `user_version`, `ALTER TABLE`, then reading the check):

| # | File (under `intergrax/`) | At FCS/G2 | Draft finding |
| --- | --- | --- | --- |
| 1 | `runtime/governance/sqlite_execution_metrics_store.py` | **No version**; exact key-set check only, unknown shape raises (fail closed on shape) | F-01 still holds |
| 2 | `runtime/governance/sqlite_stage_approval_store.py` | **No version**, column-only | F-02 still holds |
| 3 | `runtime/adaptive/agent_design_search/sqlite_archive.py` | Versioned and **enforced on read**: `_require_contract_version` raises `AgentDesignArchiveError` on a non-`1.0` record or bundle; deployment state stored with `schema_version` (`SCHEMA_ADAS_DEPLOYMENT_STATE_V1`), unknown version refused, row without the key read as legacy | F-03 closed |
| 4 | `.../agent_design_search/w2_store.py` | `schema_version` written; unknown refused (`W2RecordSchemaError`); missing key read as pre-versioning | F-04 closed |
| 5 | `memory/stores/sqlite_trusted_experience_store.py` | `payload_json` versioned (`SCHEMA_TRUSTED_EXPERIENCE_V1`), unknown refused; the three sibling tables and the container carry no version | F-05 partly holds (siblings) |
| 6 | `memory/stores/sqlite_experience_consent_registry.py` | Container `PRAGMA user_version` only; unknown refused at open | as draft |
| 7 | `.../agent_design_search/sqlite_experience_store.py` | `schema_version` written; unknown refused (`AdasExperienceSchemaError`) | F-06 closed |
| 8 | `runtime/execution/budget/sqlite_accounting_store.py` | `schema_version` key in the payload; unknown refused (`AccountingEventSchemaError`); reserved key rejected on append | F-07 closed |
| 9 | `.../agent_design_search/sqlite_aggregate_accounting.py` | Container `PRAGMA user_version`; unknown refused at open; additive `ALTER TABLE ... ADD COLUMN` migration for two columns (the only migration in this set) | F-08 closed |
| 10 | `.../agent_design_search/sqlite_trial_journal.py` | `schema_version` written; unknown refused; missing key read as legacy | F-09 closed |
| 11-13 | `.../promotion_journal.py`, `promotion_approvals.py`, `promotion_registration.py` | `schema_version` written; unknown refused; missing key read as legacy. Row 11 still binds SQL to `$.state` via `json_extract` (not re-checked for change) | F-10 closed |
| 14 | `runtime/replay/sqlite_replay_store.py` | **No version** (no `schema_version`/`user_version` token in the file); payload rebuilt by constructor, unknown or missing key mapped to `ReplayStoreCorruptRecordError` | F-11 still holds; register class FIXED_SUBSTRATE |
| 15 | `.../agent_design_search/selection_report.py` | `schema_version` written (`SCHEMA_SELECTION_REPORT_V1`), unknown refused, missing key read as pre-versioning | new row, no finding |

Open findings after the re-read: **V-01** rows 1, 2 and 14 carry no version (row 14 in a store the register classes as FIXED_SUBSTRATE); **V-02** row 5's three sibling tables and the container carry no version; **V-03** row 6 versions the container only; **V-04** no row has a general migration framework (`CREATE TABLE IF NOT EXISTS` leaves an existing table unchanged; only row 9 migrates, additively, among the 15 rows of section 3.2; older stores also migrate additively, for example `intergrax/runtime/long_running/store.py:128-256`). A mechanical token scan of all 54 files (`schema_version` / `user_version` / `ALTER TABLE` counts) is the basis of the statement that the remaining 39 older rows were not re-read for versioning in this item: the same question applies to them and is left to W7-04 and [`EBH_5_SQLITE_ANNEX.md`](../EBH_5_SQLITE_ANNEX.md). These findings are recorded, not classified away, and no register or decision is changed by this item.

### 3.3 The eight questions at FCS/G2

| Q | Answer at FCS/G2 | Open for the independent reviewer |
| --- | --- | --- |
| Q1 intentional provider adapter? | 54 touchpoints: 5 provider adapter boundary, 24 ratified fixed substrate, 25 internal mechanism, 0 requiring a decision (register counts; closed-world sets equal) | Re-derive the classification of each path at M3 |
| Q2 canonical persistence contract? | Prior annex: yes where the inventory sets `canonical_contract_or_port`; inventory validation 0 errors (2.1). Not re-proved per touchpoint here | Confirm the contract is the one consumers use |
| Q3 alternate backend via sanctioned composition? | Prior annex: yes for the integration `relational_store` SQLite adapter (REPLACEABLE-QUALIFIED); no for runtime port implementations (fixed substrate) | Replay at M3 |
| Q4 core or application change to switch? | Prior annex: config-only for the integration adapter; adapter-only or BLOCKER for fixed substrates | Replay at M3 |
| Q5 guarantees without SQLite-only semantics? | Expressed on the port contracts (STATE-X evidence), not re-proved here. Section 3.2 adds that a payload or container version is enforced on read in 11 of the 15 post-draft rows (rows 3, 4, 5, 7, 8, 9, 10-13, 15; row 6 container only) | Independent check of the port contracts |
| Q6 configuration-driven? | Prior annex: yes for the integration adapter; fixed paths under the data directory for the single-node triad | Confirm no shadow selection (`vbn_shadow_selection`) |
| Q7 ratified and documented if fixed? | 5 decision records (2.4), all scoped. Update 2026-12-21: SQLite single writer and in-memory graph defaults are recorded in OD-AF-26 R1 and R2 and were ratified within that scope by the independent verdict at M3 (verdict record). Earlier text: none independent, no record for the two | Independent ratification per substrate (W7-04); the two missing records (Pending Operator) |
| Q8 valid under DIST-SCALE-X multi-process claims? | Valid only inside the recorded DIST-SCALE-X envelope: parent stage `CLOSED - OPERATOR SCOPED ACCEPTANCE` with no independent audit ([reconciliation](../DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md)); WL-7 14400 s soak NOT PROVEN, 3600 s substitute is the recorded evidence ([record](../DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md)); SQLite runtime bundle class R, PostgreSQL class M ([matrix](../DIST_SCALE_X_VENDOR_BACKEND_SCALE_MATRIX.md)); DP-62 keeps the C10/C15 freeze. The claim is **single-node, single writer**; multi-process or multi-worker use is outside it | See the guard finding below |

Guard finding (EX-G-01 bounded claim: "a fail-closed multi-instance guard shown on every SQLite touchpoint"; EDER-D-0309). Read at G2: the only instance guard in the tree is `intergrax/hosting/instance/file_guard.py` (`FileHostedApplicationInstanceGuard`, native file lock), wired through `intergrax/hosting/runner.py`; `runner.py` also holds a "private non-exclusive instance guard for multi-instance hosting mode". It guards a hosted application instance, not individual SQLite files. Per-store serialization tokens (`BEGIN IMMEDIATE`, `busy_timeout`, file locks) occur in at least 30 product files and are transaction-level, not an instance guard. No evidence in this item shows a fail-closed guard on every one of the 54 touchpoints, so that part of the claim is **not shown** and the wording must stay "single-node, single writer, not horizontally scalable; multi-instance use outside the claim". A per-touchpoint guard demonstration would be product work and is outside AFS-W5-10.

## 4. What was reused and what is stale

| Source | Used for | Valid at FCS/G2? |
| --- | --- | --- |
| W2 draft dossier (`332c5217c`) | Structure, 2.1-2.4 and 2.6 counts, Q-answers quoting the prior annex | Counts re-measured and equal (69/48/17/4, 56 rows, 5 records, 56 proofs); touchpoint count 39 replaced by 54 |
| Annex draft (`736a978d`) | Row inventory and the 14 files | Rows valid; versioning findings F-03..F-11 stale for 9 stores (3.2); not evidence at G2 on its own terms |
| FCS record `AFS_W4_04_FCS_RECORD.md`, checkpoint runs | Pins and run ids | Cited, not repeated |
| `W7_PT_VBN_PREP_DOSSIER.md` | W7-04 checklist (VBN-1..6) | Reference only |

## 5. N5 input checklist (for AFS-W7-04)

| N5 verdict | Input here | State |
| --- | --- | --- |
| 2.1 inventory | section 2.1 | complete at FCS/G2 |
| 2.2 hardcoding | section 2.2 | complete as inputs; A4-018 and PDC-D3-R019 left to the reviewer/Operator |
| 2.3 matrix | section 2.3 | complete; inventory-to-matrix reconciliation closed |
| 2.4 fixed substrates | section 2.4 | complete; the two formerly missing records are OD-AF-26 R1 and R2 (2026-12-21; earlier text: two decision records missing) |
| 2.5 reachability | section 2.5 | complete as inputs; older-baseline figures marked |
| 2.6 behavioral | section 2.6 | complete; 56/48 reconciliation closed |
| 2.7 rollup | section 2.7 | complete as inputs; no verdict |
| SQLite annex | section 3 | complete at 54 touchpoints; guard on every touchpoint not shown |

## Pending Operator

PENDING OPERATOR (qualification statuses and substrate ratification are Operator-reserved):

1. (Superseded 2026-12-21: OD-AF-26 R1 and R2 record the SQLite single writer and the in-memory graph defaults; the independent verdict at M3 ratified them within that scope.) Earlier text: decision records for the two missing fixed-substrate items of 2.4. Proposed decision line: "Record SQLite single writer as a scoped fixed substrate with the claim 'single-node, single writer, multi-instance use outside the claim', naming `intergrax/hosting/instance/file_guard.py` as the only instance guard and stating that a per-touchpoint fail-closed guard is not claimed; record in-memory graph defaults as a scoped fixed substrate (scope, single-process guarantees, multi-instance exclusion, review policy); both then go to independent ratification at AFS-W7-04."
2. A4-018 and PDC-D3-R019 end states (fixed, N/A with evidence, or out of scope). Proposed decision line: "Leave both to the AFS-W7-04 independent classification; no Operator action before it."
