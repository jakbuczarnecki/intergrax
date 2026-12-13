# AFS-W2-02 documentation batch closure record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-02, legacy refs PT-D01, PT-D03..D08, PT-D12, PT-E00, PT-E01, PT-E03, T-B3-DOC).

Scope: documentation only. This record certifies nothing, promotes no FRZ criterion and changes no stage status. Evidence class V-DOC. Hunk lists are those of the batch tickets and plans under `governance/tickets/`; a hunk counts as closed only when its text was found in the tree at the head of this record.

## Method

1. Hunk or statement list per batch: ticket plan named in each section (`governance/tickets/plans/PLAN_T-IGX-*.md`), the finding lists of `arch_freeze_program/WP12_TICKETS_DRAFT.md` and the residual rows of `arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`.
2. Presence check: for every merge named below, each added line of 40 or more characters was searched in the current file. Result per batch: all added lines present, except where a section names a later rewording.
3. Residuals: closed by a docs fix on this branch, shown closed by a named later commit, or listed as open with the blocking authority.
4. Protected paths: `governance/merge_policy/protected_paths.yaml` was read. No Operator-tier (Control Plane or requirement) file is edited; what only the Operator can do is listed under "Operator items".

Phase 1 of AFS-W2-02 (PR #1435, merge `e01fa8458`) separately closed every broken relative link and every stale cited `.py` path under `docs/project/architecture` and `docs/project/capabilities` and added `tests/unit/docs/test_architecture_residual_guards.py`.

## Summary

| Batch | Legacy ref | Ticket | Status |
|---|---|---|---|
| D01 | PT-D01 (DB-F1) | T-IGX-042-A | CLOSED (hunks H01-H22; 18 by #605, H18-H21 by later commits) |
| D03 | PT-D03 (DB-J) | T-IGX-046-A | Closed by decision on 2026-12-13 (29 files, three digests recorded as lost; row AF-PKG2-D10). As of 2026-12-12: OPEN: 29 of 33 planned files published; 3 files held back by the scan and 1 optional file outside the batch are not in the repository; release is an Operator decision |
| D04 | PT-D04 (DB-C) | T-IGX-046-E, T-IGX-046-F | CLOSED (16 of 16 hunks: 7 notes plus 9 dated gap and custody notes) |
| D05 | PT-D05 (DB-D) | T-IGX-042-C | CLOSED (8 applicable hunks, `EDER label` lines of 12 registers, and of the four decision registers by #1603 `d24968fc9`) |
| D06 | PT-D06 (DB-E) | T-IGX-046-B | CLOSED as documentation (11 of 11 hunks; DB-E-H04 states the decided retention owner and the undetermined period). The retention period is an OPEN Operator decision, not a documentation hunk |
| D07 | PT-D07 (DB-F2) | T-IGX-042-B | CLOSED (36 of 36 planned hunks; H34 closed by a later commit) |
| D08 | PT-D08 (DB-H) | T-IGX-046-D | CLOSED (4 of 4 hunks) |
| D12 | PT-D12 | T-IGX-046-C | CLOSED (5 of 5 files) |
| E00 | PT-E00 | T-IGX-044-A | CLOSED |
| E01 | PT-E01 | T-IGX-044-B | CLOSED |
| E03 | PT-E03 | T-IGX-182-A | Documentation CLOSED; code and test part landed; three named non-documentation items stay open (see E03) |

AFS-W2-02 acceptance was met for every batch except D03 (record of 2026-12-12). Update 2026-12-13: D03 is closed with 29 files by register row AF-PKG2-D10 (see its section). The next sentences are kept as history: D03 stayed OPEN: it needed an Operator release decision, which this record does not make. D04 is complete. The dependency "D03 and D04 complete before AFS-W5-03" is NOT satisfied until the Operator decides on D03; nothing in this record changes that. The D06 retention period is an open Operator decision that does not keep a documentation hunk open.

## D03 (PT-D03, DB-J evidence publication)

Findings: A2-026, A7-026. Ticket `T-IGX-046-A`; merge #618 `010ccbab9` (content `c1aed64e9`).

- Published: 29 of the 33 locally held audit artefacts, byte-for-byte, under `docs/project/maintainers/qualification/iiac_evidence/` with `EQO-A-PT-D03/EVIDENCE_MANIFEST.md` (path, sha256, size, origin, scan result, custody statement). Presence check at head: all added lines present in every published file and in the manifest.
- Reconciliation of "4 of 33" (corrected 2026-12-12): the 33 planned files are 29 published, 3 held back by the scan (4 scan hits in 3 files) and 1 optional file that the manifest lists as "Not published (outside this batch)". The earlier wording "4 held back by a scan" counted the 4 hits or the 4 unpublished files; the manifest is authoritative.
- Search on 2026-12-12 for the names in git history (`git log --all`, `git ls-files`) and in the tree: none of the four files is tracked or was ever committed under these names. Only their sha256 values occur, in `EQO-A-PT-D03/EVIDENCE_MANIFEST.md` and `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`. `.tmp/session/cert-campaign` does not exist in the main checkout. The files are not recreated and the scan is not bypassed.

| File (local, gitignored path) | sha256 / size | Why it is not published | Needed for | Tracked statements that depend on it |
|---|---|---|---|---|
| `.tmp/session/cert-campaign/AUD-QUALXP0/logs/pytest-p0.log` | `9e0a0a7a751f2451d869d8bd8e8c1716a19085c677e5fb77cfafa30be67299e9` / 8599 | line 89: profile user name in a local Windows path | raw log of the QUAL-X-P0 audit; planned `QUAL-X-P0/audit/AUD-QUALXP0/logs/pytest-p0.log` | none found by digest in tracked files other than the manifest |
| `.tmp/session/cert-campaign/SIGNING/DELEGATION_2026-11-07_MASTER.md` | `5264bca38037664e5cfb03cf847305648c5611ea44ca37427406426c7321bdab` / 2558 | line 5: account handle embedding a surname | the delegation record that every delegated signature of the campaign cites | the `Delegation:` lines and the digest checks in `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md` (lines 7, 44, 77, 106, 152, 174, 202 and later): the digest is pinned there, the content cannot be re-verified without the file |
| `.tmp/session/cert-campaign/SIGNING/SIGN-1_QUALX/SIGNED_DECISIONS.md` | `5acbb740f953ff34c6fa684db6cdff7ef9ce0edd7c2cc89cff0695e3fa399931` / 11943 | lines 26 and 53: account handle embedding a surname | signed QUAL-X decisions | `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md` line 39 quotes the content byte-for-byte as its source, so the content is already tracked there; the digest can be re-checked only against the original |
| `.tmp/session/arch-freeze-g6-wave1-audit/G6_WAVE1_INDEPENDENT_AUDIT_REPORT.md` (optional, not a scan case) | `84121b78d13f5177bc2f86257445e5dd52bc211d2e2d991d55b851faee604b4a` / 13189 | not in the PT-D03 findings (A2-015); belongs to the G6 record batch | G6 wave-1 audit record | none found in tracked files other than the manifest |

- Can the D03 hunks close without them? Not by this record. The ticket hunk is "publish all 33 with digests"; 29 are published and verified, and the remaining 3 need either copies matching the digests plus a release decision on the two identifier kinds, or a decision that D03 closes with the 29 files. Both are Operator decisions and neither is recorded as made. The content of the SIGN-1 file is already public in the tracked record cited above, so a release would not add new information there; this is a fact for the decision, not a decision.
- D03 is therefore OPEN. Finding A2-026 keeps its `EXACT_BLOCKER` trace status. The AFS-W5-03 dependency on D03 is not satisfied.
- **Update 2026-12-13: D03 is CLOSED with the 29 published files** (decision as transcribed, relayed by the orchestrator, not Operator-written: `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` row AF-PKG2-D10). The three digests above are recorded as lost: the files are not in the repository and no copy was supplied. The two identifier kinds are not released. Finding A2-026 keeps its `EXACT_BLOCKER` trace status; the decision does not turn it into a PASS and does not say the three files were verified. For AFS-W5-03: the dependency "D03 complete" is met as closed with 29 files; AFS-W5-03 must not cite the three lost files as evidence, and its dependency on D04 is unchanged (D04 was already CLOSED). The text above in this section is the record as of 2026-12-12 and is kept as history.
- A7-026: `ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE` in `ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md`.

## D04 (PT-D04, DB-C stage-record notes)

Findings: A2-007, A2-045, A2-046, A2-040, A2-044, A5-014. Tickets `T-IGX-046-E`, `T-IGX-046-F`.

| Hunk | File | Closed by |
|---|---|---|
| DB-C-H01 | `GOV_X1_GOVERNANCE_AUTHORITY_BOUNDARY_RECERTIFICATION.md` | #656 `cb60f683f` |
| DB-C-H02 | `EBH_4_COMMUNICATION_COMPOSITION_BYPASS_CERTIFICATION.md` | #656 |
| DB-C-H10 | `pre_ent_enterprise_certification/PRE_ENT_ENTERPRISE_CERTIFICATION_FINAL_MATRIX.md` | #656 |
| DB-C-H13 | `mcp_server_x/MCP_SERVER_X_ARCH_FREEZE_HANDOFF.md` | #656 |
| DB-C-H14 | `maintainers/architecture/INT_CONFIG_REAL_X_EXISTING_CAPABILITY_CONFIGURATION_REALIZATION.md` | #656 |
| DB-C-H15 | `maintainers/architecture/S24_GAP_04_EXTERNAL_CONTRACT_SEMANTIC_COMPATIBILITY.md` | #656 |
| DB-C-H16 | `TRACE_X_P6_RESTART_RESUME_TERMINAL_CAUSALITY_CERTIFICATION.md` | #656 |
| DB-C-H03 | `AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md` | #663 `8f7b57557` (`74b0fd3a1`), dated gap note |
| DB-C-H04 | `ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_PARENT_RECERTIFICATION.md` | #663, custody note |
| DB-C-H05 | `ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W5_PARENT_RECERTIFICATION.md` | #663, custody note |
| DB-C-H06 | `ENTERPRISE_RUNTIME_INTELLIGENCE_W6_PARENT_RECERTIFICATION.md` | #663, gap note |
| DB-C-H07 | `HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md` | #663, gap note |
| DB-C-H08 | `HARNESS_W8_BG_01_CURRENT_HEAD_RECERTIFICATION.md` | #663, gap note |
| DB-C-H09 | `pre_ent_enterprise_certification/PRE_ENT_WAVE6_CROSS_AUDIT_REPORT.md` | #663, custody note |
| DB-C-H11 | `ent_audit_x/ENT_AUDIT_X_SHA_LADDER.md` | #663, gap note |
| DB-C-H12 | `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md` | #663, gap note |

Presence check at head: #656 and #663 added lines all present (the register data of the same PR was regenerated later by the debt register). The notes are append-only, quote the roadmap wording, and do not assess or upgrade any status. Held hunks are recorded as dated gap and custody notes with `iiac_evidence/EQO-A-DBC-HELD/EVIDENCE_MANIFEST.md`; the facts they name (digests, node IDs, owners) stay with the owners and the notes say so.

## D01 (PT-D01, DB-F1)

Findings: A4-010, A4-033, A8-010, A4-047, A4-014, A4-023, A4-021 (plus A8-007, A8-011, A7-002, A8-018 in the same hunks). Ticket `T-IGX-042-A`; merge #605 `4dc5502e4`.

| Hunk | File | Closed by |
|---|---|---|
| H01-H03 | `architecture/GOVERNED_EXECUTION.md` | #605 (8 added lines present) |
| H04 | `architecture/GOVERNED_EXECUTION.md` | #605; inbound `DOCUMENTATION_MAP.md` link by PT-D02 #607 `2ab57e36d` |
| H05 | `architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md` | #605 (6 lines) |
| H06-H08, H22 | `capabilities/architecture/MCP_SERVER.md`, `capabilities/plan/MCP_SERVER.md` | #605 |
| H09 | `architecture/CAPABILITY_MARKETPLACE_ENGINE.md` | #605 |
| H10 | `architecture/LLM_ADAPTERS.md` | #605 (7 lines) |
| H11-H13 | `LLM_ADAPTERS.md`, `CONTEXT_ENGINEERING.md`, `MODALITY.md` | #605 |
| H14 | `architecture/DIAGNOSTICS.md` | #605 |
| H15-H16 | `architecture/ENTERPRISE_RELIABILITY_LAYER.md` | #605 |
| H17 | `capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md` | #605 |
| H18, H19 | `TOKEN_OPTIMIZATION_CACHE_PREFIX_STABILIZATION.md`, `ADR_PDC_05_EVALUATION_CONTRACTS.md` (A4-038) | `da953936a` (#1053, `T-IGX-213-A`): status lines now read the roadmap-decided and Accepted wording; the same commit fixed `EVOL_X_CHANGE_SAFETY.md`, `ENT_AUDIT_X_ARCHITECTURE.md` and `PDC_OWNERSHIP_MATRIX.md` |
| H20, H21 | `SCENARIO_FACTORY.md` link and `SFX_SCENARIO_MECHANISM_MAP.md` (A4-047) | Superseded by `994b40380` (`T-IGX-090-A`): section "Existing Repository Scenario Mechanisms vs SFX Boundary" of `capabilities/architecture/SCENARIO_FACTORY.md` maps the four mechanisms; the separate map file is not created |

All 11 files of the plan write set: every added line present at head. Residual: none for the batch. Not claimed: a single owner of the scenario-readiness contracts is still not named anywhere; no hunk of this batch depends on it any more.

## D05 (PT-D05, DB-D registers and matrices)

Findings: A3-002, A2-004, A2-032, A7-001, A7-006, A7-022, A3-028, A2-021, A2-033, A7-002, A7-004, A7-011, A7-024, A7-032. Ticket `T-IGX-042-C`; merge #606 `00f316e42`.

- Applied (8 of 8 applicable hunks), current line at head (paths under `docs/project/maintainers/qualification/` unless given):

| Hunk | Finding | File and current line |
|---|---|---|
| H01 | A3-002 | `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:5` currency note (later extended by `T-AF2-FRZ-MATRIX`, `T-IGX-050-D`; same note) |
| H02 | A2-021 | `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:78` row `FRZ-TRC-11`, `ACCEPTED_EVIDENCE_SHA` cell filled |
| H03 | A7-002 | `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:3` |
| H05 | A2-033 | `EBH_5_OPERATOR_DECISION_REGISTER.md:3` |
| H09 | A7-006 | `EBH_6_CONDITIONAL_REMEDIATION_REGISTER.md:3` |
| H10 | A7-006 | `EBH_6_EVIDENCE_FRESHNESS_LEDGER.md:3` |
| H16 | A7-002, A7-004 | `docs/project/technical/guides/ARCHITECTURE_DEBT_REGISTER.md:3` (row settlement of `P1-ARCH-01` at line 5, `T-IGX-182-A`) |
| H17 | A7-002 | `DIAGNOSTIC_GAP_LEDGER.md:3` |
- H06, H07, H08, H11, H13, H14, H15: planned as needing an owner fact; the files H06-H08 and H11-H15 were covered later by `994b40380` (per `ARCH_FREEZE_NODE_LEDGER.md`).
- H04 (`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`): the replacing decision rows state the supersession of OD-EVOL-11, OD-EVOL-FORMAL and OD-ENT-00; no further note is needed.
- H12 (`DUP_X_FINDINGS_REGISTER.md`): consisted only of the `EDER label` line.
- `EDER label` header lines: applied on 2026-12-11 under the order for this task (the former authorization request AR-24 is not a separate gate; the register data it waited for exists, see `enterprise_debt_register/README.md` sections 7 and 9.5). The value follows each file's own statement about itself: `LIVE` where it declares itself living, operational or is still updated with decisions; otherwise `SNAPSHOT_AS_OF_<sha>` with the commit the file names as its baseline, audited head or note date. A label changes no row and no status; the register owner may revise it.

Applied (12 registers):

| Register | Label | Basis in the file |
|---|---|---|
| `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` | `SNAPSHOT_AS_OF_a0624e28` | `AUDIT_BASELINE_SHA`, currency note |
| `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md` | `SNAPSHOT_AS_OF_3d96691f` | wave-1 `G6 AUDIT HEAD` |
| `EBH_6_APP_TYP_DEBT_DISPOSITION_REGISTER.md` | `SNAPSHOT_AS_OF_646e6395` | currency note |
| `EBH_6_CONDITIONAL_REMEDIATION_REGISTER.md`, `EBH_6_EVIDENCE_FRESHNESS_LEDGER.md` | `SNAPSHOT_AS_OF_202239f7` | pinned baseline |
| `EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md` | `SNAPSHOT_AS_OF_8cf61e97` | `B2 IMPLEMENTATION_SHA`, historical register |
| `DUP_X_FINDINGS_REGISTER.md` | `SNAPSHOT_AS_OF_2325460f` | `WAVE1_IMPLEMENTATION_HEAD` |
| `ent_audit_x/ANNEX_F_GAP_REGISTER.md` | `SNAPSHOT_AS_OF_8a41d320` | `PLAN_BASELINE_SHA` |
| `mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md` | `SNAPSHOT_AS_OF_646e6395` | currency note (P1-era baseline) |
| `historical_certification_campaign/HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md` | `SNAPSHOT_AS_OF_41908e3f` | frozen at that commit |
| `DIAGNOSTIC_GAP_LEDGER.md` | `LIVE` | operational backlog |
| `docs/project/technical/guides/ARCHITECTURE_DEBT_REGISTER.md` | `LIVE` | living register |

The files carry the full 40-character SHA. This batch covers the registers of the D05 hunk list; labels for other registers are not part of it.

Decision registers (closed 2026-12-12): PR #1603, merge `d24968fc9`, added the same header line under the title of the four registers. Verified in the files at line 3 on current `development`:

| Register | Line 3 |
|---|---|
| `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | `**EDER label:** ` `LIVE` |
| `EBH_5_OPERATOR_DECISION_REGISTER.md` | `**EDER label:** ` `SNAPSHOT_AS_OF_258bbf6abb6fdbb92ef0185d058527fbb1e47f04` |
| `EBH_6_OPERATOR_DECISION_REGISTER.md` | `**EDER label:** ` `SNAPSHOT_AS_OF_646e63953ae1a7eb28a229322590c9cdcbb96625` |
| `DUP_X_OPERATOR_DECISION_REGISTER.md` | `**EDER label:** ` `SNAPSHOT_AS_OF_646e63953ae1a7eb28a229322590c9cdcbb96625` |

D05 has no open item.

## D06 (PT-D06, DB-E PDC-X documents)

Findings: A7-012, A2-016, A4-039, A8-001, A8-012, A3-003, A7-016 (plus A4-043, A8-005, A8-017). Ticket `T-IGX-046-B`; merge #621 `ed13dca5a`.

| Hunk | File | Closed by |
|---|---|---|
| DB-E-H05 | `architecture/PROOF_RECEIPTS.md` citation policy (DP-05) | #621 |
| DB-E-H06 | `capabilities/architecture/ARTIFACT_LIFECYCLE.md` | #621 |
| DB-E-H11 | `capabilities/plan/ARTIFACT_LIFECYCLE.md` | #621 |
| DB-E-H09 | `PDC_OWNERSHIP_MATRIX.md` header Locked | #621, again `da953936a` |
| DB-E-H10 | `PDC_OWNERSHIP_MATRIX.md` shim row | #621 |
| DB-E-H01 | matrix row count 168 to 172 | already corrected by the PDC session (plan section 3) |
| DB-E-H02 | `PDC_INDEX.md` P7/P8 rows | rewritten by the PDC session (plan section 3) |
| DB-E-H03 | `PDC_INDEX.md` row for `PDC_GAP_REGISTER.md` | present: the index carries the row and a governance note (`T-IGX-090-B`); DP-47 decided 2026-11-17 |
| DB-E-H04 | `architecture/PROOF_RECEIPTS.md` scope and operating facts | Text CLOSED: section "Scope and operating facts of the platform proof store" (tenant scoping, retention, failure and recovery). Code facts read from `intergrax/proofs/receipts/{contracts,document_store,store}.py`; the retention line names the Operator as retention owner (decision of 2026-12-11, below). Open Operator item: the retention period is undetermined |
| DB-E-H07 | `architecture/CRITIC_VERIFICATION.md` legacy tombstone (A8-001) | present at head: the stub exists ("legacy architecture hub", LEGACY / HISTORICAL banner) and is listed at `PDC_CLOSED_WORLD_INVENTORY.json:582`. Added by `c15588151` (2026-11-21, "restore CRITIC hub stub and FRZ-CTL-05 naming"). The batch plan had dropped it (`61af2f064`) to keep the inventory unchanged; the later commit re-added it with the inventory entry |
| DB-E-H08 | `maintainers/plans/CRITIC_VERIFICATION.md` link mark (A8-001) | present at head: line 11 carries the PDC-D5-R016 note marking the domain LEGACY / HISTORICAL and line 13 links the stub, which resolves (note by `0e92fd812`, 2026-11-12). PR #1435 additionally repaired the other dangling CRITIC links (0 broken links, guard test) |

**Operator decision, 2026-12-11 (decision package item D7, partial acceptance).** English rendering of the Polish text relayed by the orchestrator (this record's author did not see the Operator chat): the Operator accepts responsibility for the retention of evidence; until a retention period is set, evidence is not deleted automatically. Effect: the retention owner is the Operator; the retention period is undetermined; no automatic deletion. This matches the code (`ttl_seconds=None`, no expiry).

Register entry: decision `AF-PKG-D7` in `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (DECIDED for the retention owner, retention period OPEN). `architecture/PROOF_RECEIPTS.md` line 42 states the same and nothing more.

D06 status (closed 2026-12-12): all 11 hunks are in the tree, and DB-E-H04 is a documentation hunk about stating the retention facts truthfully, which it does. The retention period is not decided and no period is stated or implied anywhere. Setting it is an open Operator decision that is not a hunk of this batch; it is listed below so that it is not lost.

## D07 (PT-D07, DB-F2 decision-dependent domain docs)

Findings: A8-004, A8-008, A8-018, A8-013, A8-009, A8-002, A8-016, A4-022, A4-029, A8-005, A8-007, A8-015, A4-038, A8-011, A8-019, A8-023, A8-014. Ticket `T-IGX-042-B`; merge #608 `ddf5d6fcd`.

- Applied: 36 hunks (H01-H33, H35-H37) in 23 files. Presence check: all added lines present in all 23 files; one line in `NEXUS_EXECUTION_FLOW.md` (owner mapping note) was reworded later and still exists in the same form (owner mapping, DP-56).
- H34 (`EVOL_X_CHANGE_SAFETY.md` status line, open question W9:Q5): closed by `da953936a`; line 3 now reads "see the roadmap row `EVOL-X`, which decides stage status; the W1 text below is historical".
- Not in the plan and left to owners as before: concern IDs for A8-014 (concern list), plan stubs (exemption table used instead).

## D08 (PT-D08, DB-H product-path docs)

Findings: A2-012, A4-041. Ticket `T-IGX-046-D`; merge #665 `397580bfe`.

| Hunk | File | Closed by |
|---|---|---|
| DB-H-H01 | `agents/README.md` five missing agents | `f026d4c3c` |
| DB-H-H02 | `intergrax/integrations/providers/graph_store/neo4j/USAGE.md` stale enablement sentence | `1289c9ee4` |
| DB-H-H03 | `agents/README.md` lifecycle values | `552bcdcbc` |
| DB-H-H04 | `agents/README.md` label line | `552bcdcbc` |

Presence check: all added lines present in both files. Both files count as product paths (`PRODUCT_PATH_PREFIXES`); the change landed through #665 and is not touched again here. D08 precedes AFS-W4-01 as required.

## D12 (PT-D12, seam canon documents)

Ticket `T-IGX-046-C`; merge #617 `29c69b1c2` (`df8da51c6`). Files and decisions: `PLATFORM_FOUNDATION.md` (DP-13), `technical/guides/SYSTEM_INVARIANTS.md` (DP-13, DP-16, A3-016), `LLM_ADAPTERS.md` (DP-16, resolver owner), `INTEGRATIONS.md` (DP-18, closed-list rule), `APPLICATION_HOSTING.md` (DP-19, direct-serving declaration). Presence check: all added lines present in all five files. The CTRL-X bypass-claim relabel is part of the `SYSTEM_INVARIANTS.md` notes. Residual: none.

## E00 (PT-E00, T-ENF-0 documentation)

Findings: A2-006 (plus A0-006). Ticket `T-IGX-044-A`; merge #626 `e0aae663d`. Landed: `ent_audit_x/ENT_AUDIT_X_IIAC_MANIFEST_DRAFT_POINT_IN_TIME_RECORD.md` (A2-006 supersession entry), `ent_audit_x/FRZ_AUD_10_LIVE_ENFORCEMENT_AMENDMENT_DRAFT.md` (amendment kept as a DRAFT, not merged as LIVE), the ECAP index entry in `qualification/README.md` and the standing entry in `enterprise_debt_register/README.md` section 9.6. Presence check: all added lines present in all four files. Residual: none.

## E01 (PT-E01, T-ENF-1 workflow prerequisites)

Ticket `T-IGX-044-B`; merge #616 `93b70d744` (content `523dec660`). Head check of the workflow files: `.github/workflows/enterprise-audit.yml` (two jobs) and `.github/workflows/enterprise-audit-nightly.yml` run on `ubuntu-24.04` with `python-version: "3.12"`; the `governance-policy-pin` job in `unit-tests.yml` has no `continue-on-error` (DP-65). The workflow files are `.github/` paths and were not edited here. Residual: none.

## E03 (PT-E03, T-ENF-3)

Findings: A6-001, A6-006. Landed by `T-IGX-182-A` `f5da6ac62` (red-first cases `03d6d1019`, merge #1004 `0251c639b`): acceptance `conftest.py` skip hook, content gate in `check_architecture_debt_register.py`, two `test_e03_*` files; `P1-ARCH-01` settled Closed in `ARCHITECTURE_DEBT_REGISTER.md` (the documentation part, closed). Open, none of them documentation: DP-66 `.github/` automation (A6-006 stays partly open; Operator item: the change is under `.github/workflows/`, which is Operator tier), the `ENT_AUDIT_X_GATE_MATRIX` skip, and any certifying run. The last two are not documentation batch work. They are listed, not worked, here.

## FRZ-DOC evidence links

The six FRZ-DOC criteria are accountable to ARCH-FREEZE B3 (T-B3-DOC) and mapped to PT-D01/D05/D07/D12 in `ARCH_FREEZE_REQUIREMENT_TRACE.md`. This record is the batch evidence for FRZ-DOC-01 to FRZ-DOC-06; the trace points to it (section "AFS-W2-02 batch evidence for FRZ-DOC") and so does the FRZ-DOC family heading in Appendix A of `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`. The status of every FRZ-DOC row stays OPEN: this record closes batches, not criteria, and the independent PASS at the freeze SHA is still missing.

## Operator items

| Batch | Operator item | Why it is the Operator's |
|---|---|---|
| D03 | (Done 2026-12-13, row AF-PKG2-D10: closed with the 29 published.) Decide the release of the three scan-held audit files (or that D03 closes with the 29 published) and supply the files if released | A release decision; the files exist only on the Operator machine and were not found |
| D06 (decision, not a hunk) | Set the retention period of the platform proof store (`AF-PKG-D7`) | Retention period is an Operator decision; until then no automatic deletion |
| E03 (not a documentation item) | Merge the DP-66 `.github/workflows/` automation when it is prepared | `.github/workflows/` is Operator tier (`protected_paths.yaml`) |

D01, D04, D05, D07, D08, D12, E00 and E01 have no open item.

## Later drift closed (2026-12-11)

Later code changes, among them AFS-W3G-09 (`b7b6dce70`, #1543), left statements behind that no longer matched the code. The architecture residual guard failed on `development` `f717a5ad7` (two cited `.py` paths that no longer exist), so the link check of the acceptance criteria did not pass.

| File | Correction |
|---|---|
| `architecture/APPLICATION_HOSTING.md` | direct-serving present state (DP-19): call sites, bind defaults, hosted-runner callers, the existing gate |
| `architecture/satellites/TIER3_APPLICATION_ENVIRONMENT_extended_depth.md`, `architecture/UNIFIED_EXECUTION_IMPLEMENTATION_MAP.md` | moved path of the harness application module |
| `architecture/INTEGRATIONS.md` | provider composition roots (DP-18): the closed list and the seam ledger now exist |
| `architecture/LLM_ADAPTERS.md`, `technical/guides/SYSTEM_INVARIANTS.md` | the Tier-3 LLM resolver delegates to the Tier-1 resolver (DP-16) |
| `architecture/PLATFORM_FOUNDATION.md`, `technical/guides/SYSTEM_INVARIANTS.md` | no `intergrax/runtime` module imports `intergrax.applications` (DP-13) |

These rewordings replace the D12 lines named in the D12 section.

## Checks run on this branch

- `tests/unit/docs/` targeted files and `scripts/docs/check_docs_domain_pairs.py` (results in the pull request).
