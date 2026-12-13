# EDER residual-risk decision packet, AFS-W2-03-P10

Status: PROPOSAL. No row is accepted. This packet changes no lifecycle state, no register row and no test. Merging this PR accepts nothing and closes nothing. An acceptance (EXCEPTION_ACCEPTED) needs the Operator, or a delegate under IIAC Amendment 01 in a dedicated session (register README section 6). The Operator answers per group below; any acceptance is a separate later change.

Checked tree: `db1b95e58` (development with the AFS-W2-08-P42 and AFS-W2-03-P11 changes). Verdicts: STILL TRUE AS RESIDUAL (the source text still holds on the tree), ALREADY RESOLVED (a later commit removed the cause; a closure candidate for a non-implementer reviewer, not an acceptance), LIVE DEFECT (none found), CANNOT BE CHECKED, NOT VERIFIED (read, but no per-row verdict was made; nothing to rely on).

## 1. Decision table

| Group | Rows (verdicts) | What would be accepted, in plain words | Worst consequence | Recommendation | Reopen condition |
|---|---|---|---|---|---|
| A. PROD-Q live-qualification deferrals | 16 (16 STILL TRUE AS RESIDUAL) | Live production, provider and capacity qualification (FRZ-PRD/REL/SEC items) is not done and stays outside the architecture freeze; no live claim is made. | A production or provider claim made without live qualification would be unbacked. | Accept as residual | PROD-Q-P1 / PROD-Q-R1 is scheduled, or any document claims live qualification, or D-0060 capacity evidence appears. |
| B. Open-decision and gap rows (EBH, DUP-X; D-0171 is listed separately) | 5 (5 STILL TRUE AS RESIDUAL) | Open or recommended operator decisions and owned gaps stay recorded but unresolved (GAP-FRZ-IMPACT, F-H4-03, OD-DUPX-03..07, OD-EBH5-05, OD-EBH5-06). | Impact records stay incomplete (W8); the authorship rule stays process-enforced only. | Accept D-0039 and D-0075 as residual (verified true, narrowed); D-0158, D-0160, D-0161 hold (not verified) | The W8 impact work lands, mechanical authorship enforcement ships, or an EBH5/DUP-X stage is requalified. |
| C. Verified by-design and ratified rows (MCP-SERVER-X, DUP-X) | 18 (17 STILL TRUE AS RESIDUAL, 1 ALREADY RESOLVED) | Features deliberately unsupported in v1 (stdio/SSE, resources, prompts, other transports), tenant_id as assertion only, ratified DUP-X candidates and the lab-only COMPAT-R3 fence. | None beyond the documented limits; the text was re-read on current development and is unchanged. D-0660 is a closure candidate instead. | Accept as residual, except D-0660 (send to a non-implementer reviewer for closure) | The stated design limit changes, a signature change triggers requalification, or the lab-only mechanism is used outside the lab. |
| D. Recorded decisions and limits, not yet re-read (impact NONE) | 19 (18 STILL TRUE AS RESIDUAL, 1 ALREADY RESOLVED) | Operator or delegate decisions and scope statements already recorded in the stage registers. | Unknown until re-read: this packet has no per-row verdict for them. | Hold until verified; low risk (impact NONE) | Any cited evidence path changes. |
| E. Nine individually decided MEDIUM rows (section 3) | 9 (6 STILL TRUE AS RESIDUAL, 1 CANNOT BE CHECKED, 2 ALREADY RESOLVED) | Per row, see section 3. Two are closure candidates (D-0759, D-0769), one cannot be checked (D-0750), six are still true. | D-0750 hides up to 47 failures with no node ids; D-0779 depends on the missing required checks. | Decide each row alone: D-0759 and D-0769 to a non-implementer reviewer for closure; D-0750 needs the QUAL-X owner or an Operator unrecoverable-count decision; the other six may be accepted with their reopen condition | Per row, see section 3. |
| F1. Audit and evidence-form claims of closed stages, not yet re-read | 39 (37 NOT VERIFIED, 2 STILL TRUE AS RESIDUAL) | Closed stages whose audit report, auditor identity, run log or replay is absent, text-only or untracked. | A closure rests on an assertion the repository cannot re-check. | Hold; do not accept before the rows are re-read. Hint only: a search found no audit report naming the HARNESS-W5/W6, INT-EXTCOMP-X, S24-GAP-04 or HARNESS-FINAL SHAs; reports exist for QUAL-X-P0, QUAL-X, SKILL-X, EBH-5 and DUP-X | An independent audit or run log at an exact SHA is committed. |
| F2. Delegated and operator decisions of the certification campaign, not yet re-read | 31 (29 STILL TRUE AS RESIDUAL, 2 CANNOT BE CHECKED) | Decisions signed by delegated sessions (SIGN-1..5, OD-* rows, skips marked ACCEPTED_NA) and their recorded scope. | Delegated decisions rest on a gitignored delegation record; each decision text was not checked here. | Hold until verified | Operator ratification by name, or the delegation record is tracked. |
| F3. Scope-limit statements of closed stages, not yet re-read | 30 (21 NOT VERIFIED, 9 STILL TRUE AS RESIDUAL) | Closed-stage notes that FRZ rows stay open, scoped closure only, and similar limits. | Unknown until re-read. | Hold until verified | The stage is requalified or the FRZ row closes. |
| K. EDER-D-0171 (BLOCKS), section 2 | 1 (1 STILL TRUE AS RESIDUAL) | Branch protection with required checks is not live on development; the compensating control stands in. | Direct push to development without required checks or review. | Operator decision on its own, not a routine acceptance. | Required status checks go live (PT-S01..S06) or the compensating control changes. |
| N. Twelve named P5 rows, section 7 | 12 | Nothing is proposed. | The evidence is missing; an acceptance would not supply it. | Not proposed. | Not applicable. |

Verdict counts over the 180 rows of the operator list recommended for acceptance: STILL TRUE AS RESIDUAL 103, ALREADY RESOLVED 4, CANNOT BE CHECKED 3, NOT VERIFIED 70 (the 12 named rows are counted as NOT VERIFIED here and are not proposed). LIVE DEFECT: 0.

Answer format, for example: "accept A and C; not B; hold F1".

## 2. EDER-D-0171 (impact BLOCKS)

Title: Branch protection (CI enforcement). Closure condition (register): live branch protection with the required ENT checks on development, or an Operator acceptance of the compensating control OPEN-BP-01 with scope, impact and reopen trigger.

- Live state, checked 2026-12-13: `gh api repos/jakbuczarnecki/intergrax/branches/development/protection` returns 404 "Branch not protected". The active ruleset "Protect development" (id 26771061, includes `refs/heads/development`, no bypass actors) contains only `deletion` and `non_fast_forward`. It has no required status checks and no required pull request. A ruleset "Protect main" also exists (not read).
- What it exposes: a direct push to development without any required CI check or review. Force push and branch deletion are blocked. The local gates are not equivalent to live branch protection (finding N-06).
- Compensating control: `docs/project/maintainers/qualification/ent_audit_x/OD_ENT_02_THREAT_MODEL.md` (status DRAFT) lists pre-push hooks and `igx_gov ticket`, documented CI jobs on development, `verify_od_ent_02_compensating_control.py`, and auditor session, manifest and role-separation validators. `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:30` records OD-ENT-02 as COMPENSATING, live enforcement not in place; live required checks are planned as PT-S01..S06. Related rows: EDER-D-0016, D-0021, D-0779.
- Verdict: STILL TRUE AS RESIDUAL. It is a live exposure, not a code defect. Recommendation: the Operator decides it on its own; the alternative is to enable required checks (a GitHub setting reserved to the Operator).

## 3. The nine individually decided MEDIUM rows (group E)

| Row | Verdict | Evidence (path:line@sha) |
|---|---|---|
| EDER-D-0729 Dependency records W7/W8/SCHED-01 not stamped | STILL TRUE AS RESIDUAL | roadmap SCHED-01 row (L472@db1b95e58) still "no independent SCHED-01 acceptance stamp"; W7/W8 rows (L2074/L2075) now CLOSED; HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:31 calls SCHED-01 CLOSED (record conflict). Narrowed to SCHED-01 |
| EDER-D-0748 R5 closure on one gate; full COMPAT suite NOT RUN | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:1040: one R5 gate, 1 passed, full COMPAT suite NOT RUN; roadmap COMPAT-X row still CLOSED |
| EDER-D-0749 Live Redis behavioral matrix is tracked freeze debt | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:506 "TRACKED FREEZE DEBT" and :470 (live matrix skipped when Redis is absent) |
| EDER-D-0750 47 failed / 1633 passed targeted run at R2-P0-R2 never dispositioned | CANNOT BE CHECKED | docs/project/maintainers/qualification/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:443 is the only record (5 failure categories, no node ids). Capture .tmp/session/compat-x-r2-p0-r2/pytest-targeted.log was never tracked; enterprise_campaign/ECS-S5-27/doable_work/DW2_A2-051_SELECTION_SEARCH.md documents that the selection and the 47 ids exist nowhere in the repo or its history. A guessed rerun would not reproduce them. Needs the QUAL-X owner to supply the capture, or an Operator decision that it is an unrecoverable historical count |
| EDER-D-0759 Lifecycle scope install/bind/enable only at acceptance; surface cha... | ALREADY RESOLVED | intergrax/skills/host_lifecycle.py (429 lines, extended in bc7739c07); roadmap SKILL-X row (L570@db1b95e58) now carries a scope note that disable/remove/upgrade were outside the 2026-10-23 acceptance (added by b78241673, 2026-12-10); tests/qualification/pdc_x/d1/test_d1_skill_lifecycle.py 17 passed @db1b95e58. Matches the row alternative closure (roadmap restricts the claim). Closure candidate for a non-implementer reviewer |
| EDER-D-0760 No per-certification GOV-X2 replay; catalog-witness supply chain only | STILL TRUE AS RESIDUAL | roadmap SKILL-X row L570@db1b95e58: "no per-certification full GOV-X2 replay (EC2)"; acceptance is delegate sub-decision OD-SKILLX-A in CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md; the delegation record stays gitignored (line 7); Operator ratification by name still missing |
| EDER-D-0769 Global NPSC allowlist FAIL accepted as DUP-X-scope exclusion; later... | ALREADY RESOLVED | tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py + tests/qualification/dup_x/test_dup_x_b4_npsc_orchestration_backend_negative_boundary.py: 31 passed @db1b95e58; HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:310 records non-reproduction at 3b074fe19. Not closed: no committed log, no non-author reviewer, roadmap DUP-X row (L575) still says allowlist FAIL retained. Closure candidate |
| EDER-D-0778 Implementer identity is a role label; role separation is a 3-string... | STILL TRUE AS RESIDUAL | scripts/governance/iiac_verifier_common.py:195-241@db1b95e58 (check_roles, 00c5da6b8) now adds normalized-identity equality, component-overlap and agent-id equality checks; identities remain self-declared labels, no cryptographic proof. Narrowed, not resolved |
| EDER-D-0779 FRZ-AUD-10 rests on compensating control (OD-ENT-02) while required... | STILL TRUE AS RESIDUAL | verified live 2026-12-13: classic branch protection API for development returns 404; active ruleset "Protect development" (id 26771061) holds only deletion and non_fast_forward, no required status checks, no required pull request. Compensating control OD-ENT-02 unchanged (see EDER-D-0171) |

## 4. The MEDIUM rows of the operator list recommended for acceptance

26 rows by id and title; each is in a table of this packet with its verdict:

- EDER-D-0039: GAP-FRZ-IMPACT: FRZ impact records only, OWNED (W8) (STILL TRUE AS RESIDUAL)
- EDER-D-0075: F-H4-03: Operator-written authorship is only process_enforced; mechanical enforcement (T-IGX-021-B) was spe... (STILL TRUE AS RESIDUAL)
- EDER-D-0043: FRZ-PRD-01: Independent production qualification evidence; acceptance owner PROD-Q live gate / SCENARIO-GATE. (STILL TRUE AS RESIDUAL)
- EDER-D-0044: FRZ-PRD-02: Per-provider live qualification (PROD-Q-P1, operator profiles). (STILL TRUE AS RESIDUAL)
- EDER-D-0045: FRZ-REG-08: build_r1_sqlite_disposition for live HTTP / GCA is NOT_EXECUTED and owned by PROD-Q Dimension B... (STILL TRUE AS RESIDUAL)
- EDER-D-0050: FRZ-SEC-09: Operator/infra retention config (not platform). (STILL TRUE AS RESIDUAL)
- EDER-D-0052: FRZ-REL-05: Provider native termination live behaviour. (STILL TRUE AS RESIDUAL)
- EDER-D-0053: FRZ-REL-08: Production capacity (see PRD-11). (STILL TRUE AS RESIDUAL)
- EDER-D-0054: FRZ-REL-09: Production capacity (see PRD-11). (STILL TRUE AS RESIDUAL)
- EDER-D-0055: FRZ-REL-10: Production capacity (see PRD-11). (STILL TRUE AS RESIDUAL)
- EDER-D-0056: FRZ-REL-11: Production capacity (see PRD-11). (STILL TRUE AS RESIDUAL)
- EDER-D-0058: FRZ-PRD-04: Live HTTP/GCA reproduction (R1-SQLITE-ENV-01 / PROD-Q-R1 mandatory child, roadmap places PROD-Q... (STILL TRUE AS RESIDUAL)
- EDER-D-0060: FRZ-PRD-11: Load-level capacity of live deployment. (STILL TRUE AS RESIDUAL)
- EDER-D-0061: FRZ-PRD-12: Operator runbook for live environments. (STILL TRUE AS RESIDUAL)
- EDER-D-0729: Dependency records W7/W8/SCHED-01 not stamped (STILL TRUE AS RESIDUAL)
- EDER-D-0748: R5 closure on one gate; full COMPAT suite NOT RUN (STILL TRUE AS RESIDUAL)
- EDER-D-0749: Live Redis behavioral matrix is tracked freeze debt (STILL TRUE AS RESIDUAL)
- EDER-D-0750: 47 failed / 1633 passed targeted run at R2-P0-R2 never dispositioned (CANNOT BE CHECKED)
- EDER-D-0759: Lifecycle scope install/bind/enable only at acceptance; surface changed since (host_lifecycle.py +236 lines) (ALREADY RESOLVED)
- EDER-D-0760: No per-certification GOV-X2 replay; catalog-witness supply chain only (STILL TRUE AS RESIDUAL)
- EDER-D-0769: Global NPSC allowlist FAIL accepted as DUP-X-scope exclusion; later gate refresh is unreconciled with the c... (ALREADY RESOLVED)
- EDER-D-0778: Implementer identity is a role label; role separation is a 3-string inequality check (STILL TRUE AS RESIDUAL)
- EDER-D-0779: FRZ-AUD-10 rests on compensating control (OD-ENT-02) while required status checks remain absent (OPEN-BP-01) (STILL TRUE AS RESIDUAL)
- EDER-D-0633: DUPX-F-COMPAT-R3-FENCE: COMPAT-R3 bypass ratified as lab-only fenced residual (DUP-08/09, Major) (STILL TRUE AS RESIDUAL)
- EDER-D-0650: REQ-MCP-P-04: Reference cancel/disconnect/unknown on P5 batch (STILL TRUE AS RESIDUAL)
- EDER-D-0660: Graceful worker shutdown with host drain (ALREADY RESOLVED)

## 5. Per-row tables

### A. PROD-Q live deferrals

| Row | Impact | Title | Verdict | Evidence (path:line@sha) |
|---|---|---|---|---|
| EDER-D-0043 | NONE | FRZ-PRD-01: Independent production qualification evidence; acceptance owner P... | STILL TRUE AS RESIDUAL | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read |
| EDER-D-0044 | NONE | FRZ-PRD-02: Per-provider live qualification (PROD-Q-P1, operator profiles). | STILL TRUE AS RESIDUAL | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read |
| EDER-D-0045 | CONDITIONS | FRZ-REG-08: build_r1_sqlite_disposition for live HTTP / GCA is NOT_EXECUTED a... | STILL TRUE AS RESIDUAL | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read |
| EDER-D-0050 | CONDITIONS | FRZ-SEC-09: Operator/infra retention config (not platform). | STILL TRUE AS RESIDUAL | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read |
| EDER-D-0052 | CONDITIONS | FRZ-REL-05: Provider native termination live behaviour. | STILL TRUE AS RESIDUAL | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read |
| EDER-D-0053 | CONDITIONS | FRZ-REL-08: Production capacity (see PRD-11). | STILL TRUE AS RESIDUAL | depends on D-0060 (FRZ-PRD-11 OPEN); parent-level check as D-0043 |
| EDER-D-0054 | CONDITIONS | FRZ-REL-09: Production capacity (see PRD-11). | STILL TRUE AS RESIDUAL | depends on D-0060 (FRZ-PRD-11 OPEN); parent-level check as D-0043 |
| EDER-D-0055 | CONDITIONS | FRZ-REL-10: Production capacity (see PRD-11). | STILL TRUE AS RESIDUAL | depends on D-0060 (FRZ-PRD-11 OPEN); parent-level check as D-0043 |
| EDER-D-0056 | CONDITIONS | FRZ-REL-11: Production capacity (see PRD-11). | STILL TRUE AS RESIDUAL | depends on D-0060 (FRZ-PRD-11 OPEN); parent-level check as D-0043 |
| EDER-D-0058 | CONDITIONS | FRZ-PRD-04: Live HTTP/GCA reproduction (R1-SQLITE-ENV-01 / PROD-Q-R1 mandator... | STILL TRUE AS RESIDUAL | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read |
| EDER-D-0060 | CONDITIONS | FRZ-PRD-11: Load-level capacity of live deployment. | STILL TRUE AS RESIDUAL | PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:94 and :259@db1b95e58: FRZ-PRD-11 OPEN, measured production capacity absent |
| EDER-D-0061 | CONDITIONS | FRZ-PRD-12: Operator runbook for live environments. | STILL TRUE AS RESIDUAL | PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:95 and :260@db1b95e58: FRZ-PRD-12 OPEN, recovery not exercised on production backends; docs/project/maintainers/runbooks/EXECUTION_ENGINE_PRODUCTION_RUNBOOKS.md (2026-09-14) covers the engine, not live environments |
| EDER-D-0093 | NONE | PROD-Q-P2 / P3 / PROD-Q: CLOSED BY OPERATOR - SCOPED (live qualification NOT ... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md:62@db1b95e58 PROD-Q-P2/P3/PROD-Q row still "CLOSED BY OPERATOR - SCOPED (live qualification NOT QUALIFIED)", PATH_B_LIVE_DEFERRED; roadmap L259 PROD-Q parent OPEN for the live slice |
| EDER-D-0100 | NONE | REQ-MCP-P-02: Negotiation deferred to FastMCP single transport | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:16@db1b95e58 "Negotiation deferred to FastMCP single transport"; :95 "none (DEFERRED)"; no second transport in the gap register (:17 stdio/SSE by design) |
| EDER-D-0108 | NONE | REQ-MCP-O-01: No separate MCP readiness probe | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:55 and :108@db1b95e58 DEFERRED, no delivery claimed; no readiness probe in intergrax/applications/_shared/mcp_application_server.py or fastapi_mcp.py (grep for readiness/ready: none) |
| EDER-D-0159 | CONDITIONS | OD-EBH5-03: allow L4 physical/live vendor tests | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:11@db1b95e58 OD-EBH5-03 "OPEN (default: deferred)"; no L4 decision recorded |

### B. Open decisions and gaps

| Row | Impact | Title | Verdict | Evidence (path:line@sha) |
|---|---|---|---|---|
| EDER-D-0039 | CONDITIONS | GAP-FRZ-IMPACT: FRZ impact records only, OWNED (W8) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_7_GAP_REGISTER.md:12 unchanged ("OWNED, impact records only, W8") |
| EDER-D-0075 | CONDITIONS | F-H4-03: Operator-written authorship is only process_enforced; mechanical enf... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/HIST04_DELTA_ADDENDUM_64ce093.md:59: narrowed for ENT OD-ENT-01 only; still open for the EVOL-X preflight and the general case |
| EDER-D-0158 | CONDITIONS | OD-DUPX-03..07: Class C architecture reopen (per finding) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_OPERATOR_DECISION_REGISTER.md:11@db1b95e58 OD-DUPX-03..07 still "TRACKED"; the closure condition (APPROVED or NOT_NEEDED per ID) is not met |
| EDER-D-0160 | CONDITIONS | OD-EBH5-05: accept DIST-SCALE historical vendor proofs @ scoped SHA (RECOMMEN... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:16@db1b95e58 OD-EBH5-05 still "RECOMMENDED", not approved |
| EDER-D-0161 | CONDITIONS | OD-EBH5-06: PROD-Q F02-14 helper isinstance debt disposition (tracked debt) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:17 "TRACKED DEBT" and PROD_Q_R1_R7_Q_B6_INDEPENDENT_AUDIT_HANDOFF.md:251 UF-05 "TRACKED FREEZE DEBT"@db1b95e58; the helper fix with a committed test was not looked for |

### C. Verified by-design and ratified rows

| Row | Impact | Title | Verdict | Evidence (path:line@sha) |
|---|---|---|---|---|
| EDER-D-0633 | NONE | DUPX-F-COMPAT-R3-FENCE: COMPAT-R3 bypass ratified as lab-only fenced residual... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:27 DUPX-F-COMPAT-R3-FENCE RATIFIED lab-only; tests/qualification/dup_x/test_dup_x_wave_b_authority_gates.py passed @db1b95e58 (run together with the D-0660 file, 7 passed) |
| EDER-D-0634 | NONE | DUPX-CAND-02: registry_v2 projection — see delta dossier (DUP-03, DUP-13) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:34@db1b95e58 RATIFIED, text unchanged |
| EDER-D-0635 | NONE | DUPX-CAND-03: CANONICAL Class D — caller matrix (DUP-10) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:35@db1b95e58 RATIFIED, text unchanged |
| EDER-D-0636 | NONE | DUPX-CAND-04: Harness projection — delta dossier (DUP-03, DUP-11, DUP-14) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:36@db1b95e58 RATIFIED, text unchanged |
| EDER-D-0637 | NONE | DUPX-CAND-06: context dedup wrapper — delta dossier (DUP-01, DUP-05) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:38@db1b95e58 RATIFIED, text unchanged |
| EDER-D-0638 | NONE | DUPX-CAND-09: DISTINCT observability export routing — delta dossier (DUP-10, ... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:41@db1b95e58 RATIFIED, text unchanged |
| EDER-D-0639 | NONE | DUPX-CAND-13: Ephemeral store — delta dossier (DUP-01) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:45@db1b95e58 RATIFIED, text unchanged |
| EDER-D-0640 | NONE | DUPX-CAND-15: COMPAT-R3 lab-only (DUP-08, DUP-09) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:47@db1b95e58 RATIFIED, text unchanged |
| EDER-D-0649 | NONE | REQ-MCP-P-03: stdio/SSE not attached to host | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:17@db1b95e58 "By design v1" |
| EDER-D-0650 | NONE | REQ-MCP-P-04: Reference cancel/disconnect/unknown on P5 batch | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:18@db1b95e58 text unchanged ("Medium, scoped qualified P5"); the P7 test files could not be collected here (fastmcp not installed in this environment), so the tests were not run |
| EDER-D-0651 | NONE | Capability Resources: UNSUPPORTED_BY_DESIGN v1 | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:34@db1b95e58 UNSUPPORTED_BY_DESIGN v1 |
| EDER-D-0652 | NONE | Capability Prompts: UNSUPPORTED_BY_DESIGN v1 | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:35@db1b95e58 UNSUPPORTED_BY_DESIGN v1 |
| EDER-D-0653 | NONE | Capability Other transports: UNSUPPORTED_BY_DESIGN v1 | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:37@db1b95e58 UNSUPPORTED_BY_DESIGN v1 |
| EDER-D-0654 | NONE | REQ-MCP-SEC-02: Client tenant_id is assertion only | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:46@db1b95e58 row unchanged |
| EDER-D-0655 | NONE | REQ-MCP-X-01: run_agent path exists | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:47@db1b95e58 row unchanged |
| EDER-D-0656 | NONE | REQ-MCP-X-02: Child execution per ADR TL11 exists | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:48@db1b95e58 row unchanged |
| EDER-D-0657 | NONE | REQ-MCP-X-03: Retry/deadline owner unchanged | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:49@db1b95e58 row unchanged |
| EDER-D-0660 | NONE | Graceful worker shutdown with host drain | ALREADY RESOLVED | second-consumer-after-stop part (PDC-D7-R014 / EX-L-06) fixed in 3225fdb64 (ancestor of db1b95e58), AFS_W3_11_RECOVERY_RECORD.md:25; tests/unit/queueing/test_rw_recovery_no_double_execution.py 3 passed @db1b95e58. The host-drain half: tests/qualification/pdc_x/d4/test_xd05_drain_background_work.py passed @db1b95e58 (run together with the dup_x file, 7 passed); PDC_GAP_REGISTER.md:189 names xd_05 drain as the closing test. Closure candidate for a non-implementer reviewer |

### D. Recorded decisions, not yet re-read

| Row | Impact | Title | Verdict | Evidence (path:line@sha) |
|---|---|---|---|---|
| EDER-D-0643 | NONE | EBH6-DEBT-Q2-D2: class F typed-seam debt, REQUIRES ARCHITECTURE DECISION, sta... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md:48@db1b95e58 EBH6-DEBT-Q2-D2 still "REQUIRES ARCHITECTURE DECISION / RATIFIED"; no ADR link in the row; ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:110 (OD-AF-CLOSE-B3) concerns the FRZ-TYP gate inversion, its effect on the seam was not traced |
| EDER-D-0644 | NONE | EBH6-DEBT-BND-COMPAT-R3: lab-only compat mechanism ALLOWED - internal non-ext... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md:49@db1b95e58 EBH6-DEBT-BND-COMPAT-R3 "ALLOWED, INTERNAL NON-EXTENSIBLE MECHANISM, RATIFIED", lab-only; same fence as D-0633 (dup_x authority gates test passed @db1b95e58) |
| EDER-D-0645 | NONE | B6-F11: final dossier/traceability sync PASS (SCOPED), aligned with independe... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_7_B6_BLOCKER_REGISTER.md:16@db1b95e58 B6-F11 "PASS (SCOPED)"; independent pass record exists: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md (634 tests, 625 passed, 9 ACCEPTED_NA skips, 0 failed) |
| EDER-D-0647 | NONE | GAP-WL7-4H: WL7 4h item N/A, deferral verified by Operator | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_7_GAP_REGISTER.md:15@db1b95e58 "GAP-WL7-4H / LOW / Operator / N/A - deferral verified / W8"; the line does not show who verified or when, and no tracked record of the verification was found |
| EDER-D-0648 | NONE | aud-030a: PASS_SCOPED (conditions C-1/C-2 only; does not close TOOL-LIFE-X; O... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_INDEPENDENT_AUDIT_REGISTER.md:12@db1b95e58 aud-030a PASS_SCOPED; report tracked at audits/aud-030a/AUDIT_REPORT.md (implementation SHA 683f955727fb, tests only); OD-TLX-A/C authority is stated as not verifiable from the repo |
| EDER-D-0659 | NONE | Lease/fencing proven across processes (today: two schedulers in one process) | ALREADY RESOLVED | two-process fencing proof now exists: tests/qualification/pdc_x/d7/test_d7_fencing_two_process.py, 2 passed @db1b95e58 (added in f01721ac6); PDC_GAP_REGISTER.md:132 row PDC-D7-R012 names exactly that test; scope stays SQLite only (PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:32 EX-G-01). The row text "today: two schedulers in one process" is outdated. Closure candidate for a non-implementer reviewer |
| EDER-D-0664 | NONE | Route decisions DS-0..DS-4 (SIGN-5), aggregate index row; no roadmap edit | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:21 index and :241-:373 signed lines@db1b95e58: OD-ROUTE-DS0..DS4 SIGNED 2026-11-07T18:24:31+01:00. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carries an operator-signed line. No tracked record names the Operator. |
| EDER-D-0666 | NONE | SSOT patch 07: eight TRACE-X rows recorded as lineage only (SIGN-5 D1) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:23 and :373@db1b95e58: OD-SSOT-D1 SIGNED, eight TRACE-X rows as lineage only. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carries an operator-signed line. No tracked record names the Operator. |
| EDER-D-0667 | NONE | SSOT D2: exact-SHA audits for L395/L404; absorption not adopted; patch 10 not... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:24 and :395@db1b95e58: OD-SSOT-D2 SIGNED, exact-SHA audits, absorption not adopted, patch 10 not applied. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carries an operator-signed line. No tracked record names the Operator. |
| EDER-D-0673 | NONE | Route decision DS-0 (wording tightened, not widened) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:208 and :241@db1b95e58: OD-ROUTE-DS0 SIGNED, wording tightened not widened. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carries an operator-signed line. No tracked record names the Operator. |
| EDER-D-0674 | NONE | DS-1: ratifies AUD-QUALX audit as performed | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:209 and :263@db1b95e58: OD-ROUTE-DS1 ratifies AUD-QUALX as performed; AUD-QUALX artefacts are now tracked (c1aed64e9). Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carries an operator-signed line. No tracked record names the Operator. |
| EDER-D-0675 | NONE | DS-2: ratifies AUD-SKILLX audit as performed | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:210 and :285@db1b95e58: OD-ROUTE-DS2 ratifies AUD-SKILLX as performed; AUD-SKILLX artefacts are now tracked (c1aed64e9). Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carries an operator-signed line. No tracked record names the Operator. |
| EDER-D-0677 | NONE | DS-4: WL-7 wording judged not to be a waiver | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:212 and :329@db1b95e58: OD-ROUTE-DS4 judges WL-7 wording not a waiver. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carries an operator-signed line. No tracked record names the Operator. |
| EDER-D-0690 | NONE | Skip W9 dossier gate test_ebh7_w9_proof_staging_dir_exists: ACCEPTED_NA, not ... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:19@db1b95e58 skip 9 ACCEPTED_NA; tests/qualification/ebh_7/test_ebh_7_w9_dossier_gates.py:23 test still exists; EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 "9 ACCEPTED_NA, 0 unregistered, 0 stale" |
| EDER-D-0691 | NONE | OD-DUPX-02: independent audit of final parent closure master plan | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_OPERATOR_DECISION_REGISTER.md:9@db1b95e58 OD-DUPX-02 "APPROVED - 2026-10-29". The register records the approval; who signed is not shown in the line |
| EDER-D-0693 | NONE | OD-EBH5-02: approve SAC-EBH-5-v1 freeze | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:10@db1b95e58 OD-EBH5-02 APPROVED 2026-10-28 with phrase "OPERATOR APPROVED - EBH-5 SAC FREEZE"; packet EBH_5_OD_EBH5_02_SAC_FREEZE_PACKET.md exists. Record names the Operator; signer authenticity is process-level |
| EDER-D-0701 | NONE | OD-EBH6-02: accept EBH-6 plan/scope (L9 evidence execution); not code accepta... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_6_OPERATOR_DECISION_REGISTER.md:11@db1b95e58 OD-EBH6-02 APPROVED 2026-10-28, phrase "OPERATOR APPROVED - EBH-6 L9 EVIDENCE EXECUTION", states it is not code acceptance or Protocol 03 PASS |
| EDER-D-0705 | NONE | OD-EBH7-01: program entry @ 81679e672 (canonical roadmap + qualification; sta... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_7_OPERATOR_DECISION_REGISTER.md:7@db1b95e58 OD-EBH7-01 APPROVED; entry readiness record EBH_7_OD_EBH7_01_ENTRY_READINESS_RECORD.md exists |
| EDER-D-0706 | NONE | W0-RC04-D: TEN-04 route integrate-test-first vs ADR | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_7_OPERATOR_DECISION_REGISTER.md:8@db1b95e58 W0-RC04-D recorded as "integrate-test-first", ADR only if the integrated test fails |

### F1. Audit and evidence-form claims, not yet re-read

| Row | Impact | Title | Verdict | Evidence (path:line@sha) |
|---|---|---|---|---|
| EDER-D-0709 | CONDITIONS | Independent audit asserted in the record header; no audit report or auditor i... | NOT VERIFIED |  |
| EDER-D-0710 | CONDITIONS | Replay logs in gitignored .tmp (not in repo) | NOT VERIFIED |  |
| EDER-D-0712 | CONDITIONS | Independent audit asserted in the record; no audit report or auditor identity | NOT VERIFIED |  |
| EDER-D-0713 | CONDITIONS | Record omits the test results that the roadmap quotes | NOT VERIFIED |  |
| EDER-D-0715 | CONDITIONS | Independence basis and audit report not in repo | NOT VERIFIED |  |
| EDER-D-0716 | CONDITIONS | Tests not re-executed (parent does E4) | NOT VERIFIED |  |
| EDER-D-0717 | CONDITIONS | No stored CERT run log | NOT VERIFIED |  |
| EDER-D-0718 | CONDITIONS | Ledger-only acceptance | NOT VERIFIED |  |
| EDER-D-0719 | CONDITIONS | Checkbox misuse already raised mechanically by parent | NOT VERIFIED |  |
| EDER-D-0720 | CONDITIONS | Parent reconciliation of child results | NOT VERIFIED |  |
| EDER-D-0721 | CONDITIONS | Child verification belongs to child batches | NOT VERIFIED |  |
| EDER-D-0722 | CONDITIONS | Tests not executed by auditor | NOT VERIFIED |  |
| EDER-D-0723 | CONDITIONS | No stored run log | NOT VERIFIED |  |
| EDER-D-0724 | CONDITIONS | Audit report not in repo | NOT VERIFIED |  |
| EDER-D-0726 | CONDITIONS | Audit artifact external; independence basis not formalised | NOT VERIFIED |  |
| EDER-D-0727 | CONDITIONS | Test results are textual counts, no log/digest in repo | NOT VERIFIED |  |
| EDER-D-0731 | CONDITIONS | Text-only test evidence | NOT VERIFIED |  |
| EDER-D-0733 | CONDITIONS | Auditor identity not stated | NOT VERIFIED |  |
| EDER-D-0735 | CONDITIONS | Text-only test evidence | NOT VERIFIED |  |
| EDER-D-0738 | CONDITIONS | Auditor identity not stated | NOT VERIFIED |  |
| EDER-D-0740 | CONDITIONS | Not re-executed by EQOA-A (E4 only by parent) | NOT VERIFIED |  |
| EDER-D-0741 | CONDITIONS | Auditor identity not stated | NOT VERIFIED |  |
| EDER-D-0743 | CONDITIONS | Closed-world scope only; FRZ-CFG-05 is not a global literal/secret audit | NOT VERIFIED |  |
| EDER-D-0744 | CONDITIONS | Test results (24/97 passed) and pyright log live only under untracked .tmp | NOT VERIFIED |  |
| EDER-D-0745 | CONDITIONS | Independence unattributed (no auditor or OD record) | NOT VERIFIED |  |
| EDER-D-0752 | CONDITIONS | Independence unattributed | NOT VERIFIED |  |
| EDER-D-0753 | CONDITIONS | Table/ledger dual status for R2-R2 and R3-P0 (raised by parent) | NOT VERIFIED |  |
| EDER-D-0755 | CONDITIONS | Independent audit artefacts (AUD-QUALX, delegation record) are gitignored ses... | STILL TRUE AS RESIDUAL | narrowed: AUD-QUALX artefacts are now tracked (iiac_evidence/QUAL-X/audit/AUD-QUALX, published c1aed64e9, 2026-11-16); the delegation record stays gitignored (CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7) |
| EDER-D-0758 | CONDITIONS | Acceptance conditional on QUAL-X regularisation (OD-ROUTE-DS5); void if QUAL-... | NOT VERIFIED |  |
| EDER-D-0761 | CONDITIONS | Audit artefacts and delegation record untracked; delegated acceptance not IIA... | STILL TRUE AS RESIDUAL | narrowed: AUD-SKILLX artefacts are now tracked (iiac_evidence/SKILL-X/audit/AUD-SKILLX, c1aed64e9); the delegation record stays gitignored (CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7) |
| EDER-D-0763 | CONDITIONS | Independence is an external model session (ChatGPT); no auditor transcript or... | NOT VERIFIED |  |
| EDER-D-0767 | CONDITIONS | External auditor performed log inspection only; no independent pytest re-exec... | NOT VERIFIED |  |
| EDER-D-0768 | CONDITIONS | Evidence bundle and logs (.tmp/proof/...) are gitignored and absent at baseline | NOT VERIFIED |  |
| EDER-D-0774 | CONDITIONS | TES 3c4a641b is not the final tree: B-4 fix fdb1e7a6 re-audited by separate d... | NOT VERIFIED |  |
| EDER-D-0776 | CONDITIONS | Auditor evidence content (290/290, CI run) documented but not re-read by A2 | NOT VERIFIED |  |
| EDER-D-0777 | CONDITIONS | Roadmap and ledger 'B6 add6a6ce' is an earlier phase-1 audit of TES b5c2481d;... | NOT VERIFIED |  |
| EDER-D-0782 | CONDITIONS | Runner outputs (85/85/0, Matrix C 75/75) not replayed by A2 | NOT VERIFIED |  |
| EDER-D-0783 | CONDITIONS | Campaign process closure only; ALL_PRE_ENT_PREDECESSORS_INDEPENDENTLY_CERTIFI... | NOT VERIFIED |  |
| EDER-D-0786 | CONDITIONS | Supporting audit log not committed | NOT VERIFIED |  |

### F2. Delegated and operator decisions, not yet re-read

| Row | Impact | Title | Verdict | Evidence (path:line@sha) |
|---|---|---|---|---|
| EDER-D-0632 | CONDITIONS | FIND-PATHB-LIVE: No false global PASS (FRZ-PRD-01/02) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:27@db1b95e58 FIND-PATHB-LIVE INFO, FRZ-PRD-01/02, "Dimension B deferred", owner operator; live qualification still deferred (roadmap L259) |
| EDER-D-0661 | CONDITIONS | QUAL-X Population A independent acceptance (scoped), delegated signature SIGN-1 | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:18 and :76@db1b95e58 OD-QUALX-ACCEPT SIGNED 2026-11-07T18:20:51+01:00; AUD-QUALX artefacts tracked (c1aed64e9). Delegated: signer is the SIGN-1 (QUAL-X) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carri... |
| EDER-D-0662 | CONDITIONS | QUAL-X-P0 separate verification accepted (not absorbed), SIGN-1 | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:19 and :105@db1b95e58 OD-QUALXP0-VERIFIED SIGNED, separate verification; audit report iiac_evidence/QUAL-X-P0/audit/AUD-QUALXP0/AUDIT_REPORT.md tracked. Delegated: signer is the SIGN-1 (QUAL-X) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_EARLY_AUTHORITY_NOTE.md:10... |
| EDER-D-0663 | CONDITIONS | SKILL-X parent acceptance, SIGNED_WITH_CONDITIONS (conditional on QUAL-X regu... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:20, :173 and :190@db1b95e58 OD-SKILLX-ACCEPT SIGNED_WITH_CONDITIONS (conditional on QUAL-X regularisation); AUD-SKILLX artefacts tracked (c1aed64e9). Delegated: signer is the SIGN-2 (SKILL-X) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_EARLY_AUTHORITY_NOTE.md:10 s... |
| EDER-D-0665 | CONDITIONS | DS-5 QUAL-X predecessor deviation regularisation (SKILL-X entered before QUAL... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:22 and :351@db1b95e58 OD-ROUTE-DS5 SIGNED_WITH_CONDITIONS (effective only once OD-QUALX-ACCEPT is recorded in the repository; it is, :76). Delegated: signer is the SIGN-5 (route) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no... |
| EDER-D-0668 | CONDITIONS | SSOT D3: operator-scoped acceptance only (PROD-Q-P0 row precedent L466); audi... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:25 and :417@db1b95e58 OD-SSOT-D3 SIGNED, operator-scoped acceptance only; the audit obligation stays attached. Delegated: signer is the SIGN-5 (route) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delegation carries... |
| EDER-D-0669 | CONDITIONS | OD-SKILLX-A: accept EC9 catalog-witness supply-chain model and no full GOV-X2... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:146 and :159@db1b95e58 OD-SKILLX-A accept (recommended option); same fact as D-0760: no per-certification GOV-X2 replay. Delegated: signer is the SIGN-2 (SKILL-X) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign delega... |
| EDER-D-0670 | CONDITIONS | OD-SKILLX-B: no original external SKILL-X review artefact; AUD-SKILLX serves ... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:147 and :160@db1b95e58 OD-SKILLX-B accept; AUD-SKILLX serves as re-acceptance; the audit artefacts are tracked (c1aed64e9), no original external SKILL-X review artefact exists. Delegated: signer is the SIGN-2 (SKILL-X) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_E... |
| EDER-D-0671 | CONDITIONS | F-03: SKILL-X L2 replay record debt (ROADMAP-REPLAY-X L2 row 222 has no SKILL... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:148 and :161@db1b95e58 F-03 accepted as record debt (recommended option); the document states the L2 gap is a missing record, not a defect. Delegated: signer is the SIGN-2 (SKILL-X) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that... |
| EDER-D-0676 | CONDITIONS | DS-3: TOOL-LIFE-X neither accepted nor waived; re-audit authorised after corr... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:211 and :307@db1b95e58 OD-ROUTE-DS3 TOOL-LIFE-X neither accepted nor waived, re-audit authorised after correctives C-1/C-2. Delegated: signer is the SIGN-5 (route) designated signing session ("operator-delegate" line), authority is the delegation record in .tmp (gitignored, sha256 5264bca3..., CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7); HIST04_EARLY_AUTHORITY_NOTE.md:10 states that no campaign deleg... |
| EDER-D-0682 | CONDITIONS | Skip EBH7-TEN-E2E-04 (Exec->Tool DENY cross-tenant tool scope): ACCEPTED_NA, ... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:11@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_ten_e2e_04_exec_tool_tenant_boundary_tool_runtime; node passed @db1b95e58 (37 tests of the two platform files, 35 passed). Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 ACCEPTED_NA, 0 unregistered). |
| EDER-D-0683 | CONDITIONS | Skip EBH7-TEN-E2E-07 (Persistence->Cache DENY cross-tenant durable load): ACC... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:12@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_w6_tenant_e2e_scenario_07_durable_cross_tenant; node passed @db1b95e58 (3 passed). Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 ACCEPTED_NA, 0 unregistered). |
| EDER-D-0684 | CONDITIONS | Skip EBH7-TEN-E2E-11 (Trace->Evidence REJECT cross export): ACCEPTED_NA, mand... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:13@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_ten_e2e_11_trace_attribution_cross_tenant_rejected; node passed @db1b95e58. Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 ACCEPTED_NA, 0 unregistered). |
| EDER-D-0685 | CONDITIONS | Skip EBH7-TEN-E2E-14 (Provider->Persistence PRESERVE tenant on backend switch... | CANNOT BE CHECKED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:14@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_ten_e2e_14_backend_switch_preserves_tenant; the node fails here with "mandatory dependency duckdb missing", an environment gap (extras not installed), not a defect; not re-run with duckdb. Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 ACCEPTED_NA, 0 unregistered). |
| EDER-D-0686 | CONDITIONS | Skip EBH7-XDM-010 (Backend x Persistence REJECT sqlite bleed): ACCEPTED_NA, m... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:15@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_w7_cross_domain_xdm_010_sqlite_behavioral and test_ebh7_xdm_010_backend_persistence_sqlite_behavioral; both passed @db1b95e58. Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 ACCEPTED_NA, 0 unregistered). |
| EDER-D-0687 | CONDITIONS | Skip EBH7-XDM-016 (VBN x Composition REJECT hardcoded slug): ACCEPTED_NA, man... | CANNOT BE CHECKED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:16@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_xdm_016_vbn_composition_factory_behavioral; the node fails here with "mandatory dependency duckdb missing", an environment gap, not a defect; not re-run with duckdb. Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 ACCEPTED_NA, 0 unregistered). |
| EDER-D-0688 | CONDITIONS | Skip EBH7-XDM-017 (Failure x Diagnostics REJECT tenant leak): ACCEPTED_NA, ma... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:17@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_xdm_017_failure_diagnostics_tenant_leak; node passed @db1b95e58. Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 ACCEPTED_NA, 0 unregistered). |
| EDER-D-0689 | CONDITIONS | Skip EBH7-XDM-029 (Integration x External DENY DI bypass): ACCEPTED_NA, manda... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:18@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_w7_cross_domain_xdm_029_integration_external_di_boundary and test_ebh7_xdm_029_integration_external_di_boundary; both passed @db1b95e58. Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 ACCEPTED_NA, 0 unregistered). |
| EDER-D-0692 | CONDITIONS | OD-DUPX-08: formal DUP-X closure and roadmap section 5 ledger | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/DUP_X_OPERATOR_DECISION_REGISTER.md:12 and DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md:5-6@db1b95e58 OD-DUPX-08 APPROVED 2026-10-29, "Operator explicit chat authorization", phrase OPERATOR APPROVED - DUP-X CLOSED. Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0694 | CONDITIONS | OD-EBH5-04: runtime SQLite extensibility vs FIXED ratification (parent of -A/... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:12@db1b95e58 OD-EBH5-04 APPROVED 2026-10-28. Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0695 | CONDITIONS | OD-EBH5-04-A: runtime SQLite persistence bundle as scoped FIXED substrate | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:13@db1b95e58 OD-EBH5-04-A APPROVED 2026-10-28, phrase "OPERATOR APPROVED - OD-EBH5-04 RUNTIME SQLITE FIXED SUBSTRATE (SCOPED)" (:25). Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0696 | CONDITIONS | OD-EBH5-04-B: lab adaptive SQLite as lab-only FIXED substrate | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:14@db1b95e58 OD-EBH5-04-B APPROVED 2026-10-28 (:26 phrase, lab only). Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0697 | CONDITIONS | OD-EBH5-04-C: single-node profile v1 SQLite triad ratified (unchanged prior q... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:15@db1b95e58 OD-EBH5-04-C RATIFIED, unchanged prior qualification; this row records no new approval by itself. |
| EDER-D-0698 | CONDITIONS | OD-EBH5-08: roadmap section 5 EBH-5 closure publication (scoped) | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:19 and EBH_5_OD_EBH5_08_CLOSURE_SIGNATURE_RECORD.md:14,18,23@db1b95e58 OD-EBH5-08 APPROVED 2026-10-28, explicit operator approval received, phrase OPERATOR APPROVED - EBH-5 FORMAL PARENT CLOSURE PUBLICATION (SCOPED). Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0700 | CONDITIONS | OD-EBH6-01: authorize EBH-6 implementation wave (Q2-D2 Path B remediation sco... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_6_OPERATOR_DECISION_REGISTER.md:10 and :20@db1b95e58 OD-EBH6-01 APPROVED 2026-10-29, phrase OPERATOR APPROVED - EBH-6 IMPLEMENTATION WAVE OPEN, Q2-D2 Path B scope only. Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0702 | CONDITIONS | OD-EBH6-08: formal EBH-6 closure publication (TEST_EXECUTION_SHA f27bfaf2f, E... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_6_OPERATOR_DECISION_REGISTER.md:13 and EBH_6_OD_EBH6_08_CLOSURE_SIGNATURE_RECORD.md:1-12@db1b95e58 OD-EBH6-08 APPROVED 2026-10-29 (TEST_EXECUTION_SHA f27bfaf2f); the signature record names no explicit Operator phrase in its header table (only the register row does). |
| EDER-D-0703 | CONDITIONS | OD-EBH6-Q2D2: EBH6-DEBT-Q2-D2 Path A vs Path B for Protocol 03; Path B approved | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_6_OPERATOR_DECISION_REGISTER.md:14 and :21@db1b95e58 OD-EBH6-Q2D2 APPROVED PATH B 2026-10-29, phrase OPERATOR APPROVED - OD-EBH6-Q2D2 PATH B; states it is not Protocol 03 PASS. Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0704 | CONDITIONS | E02-OP-01: scoped APP-TYP typing debt EBH6-DEBT-APP-TYP-01..11 (category A) r... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_6_OPERATOR_DECISION_REGISTER.md:15 and EBH_6_APP_TYP_DEBT_DISPOSITION_REGISTER.md:9-10@db1b95e58 E02-OP-01 OPERATOR RATIFIED 2026-10-29, conditional on E02-AUD-01; E02-AUD-01 ACCEPT (SCOPED) 2026-10-29 exists in EBH_6_E02_AUD_01_INDEPENDENT_ACCEPTANCE_RECORD.md, so the condition is recorded as met. Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0707 | CONDITIONS | OD-EBH7-08: program closure (B6 + evidence dossier), operator approved 2026-1... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/EBH_7_OPERATOR_DECISION_REGISTER.md:12 and EBH_7_OD_EBH7_08_CLOSURE_SIGNATURE_RECORD.md:5-6,20@db1b95e58 OD-EBH7-08 APPROVED 2026-11-01, Operator explicit chat authorization, phrase OPERATOR APPROVED - OD-EBH7-08. Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-D-0708 | CONDITIONS | OD-REPLAYX-08: formal ROADMAP-REPLAY-X closure + roadmap section 5 (approved ... | STILL TRUE AS RESIDUAL | docs/project/maintainers/qualification/ROADMAP_REPLAY_X_OPERATOR_DECISION_REGISTER.md:5 and ROADMAP_REPLAY_X_OD_REPLAYX_08_CLOSURE_SIGNATURE_RECORD.md:5@db1b95e58 OD-REPLAYX-08 APPROVED 2026-10-30, Operator explicit chat authorization. Operator-signed per tracked record (agent-recorded chat authorization, process-level, no cryptographic proof). |
| EDER-F-0169 | CONDITIONS | Closed-world counters of TENANT-X and COMPAT-X were re-pinned after certifica... | STILL TRUE AS RESIDUAL | tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py:204@db1b95e58 the re-pin delta test is unchanged; the independent re-execution that the closure condition names (PT-Q06, PT-Q07) is planned as AFS-W6-05 / AFS-W6-06 (ARCH_FREEZE_DELIVERY_SPECIFICATION.md:1619-1620) and is not done |

### F3. Scope-limit statements, not yet re-read

| Row | Impact | Title | Verdict | Evidence (path:line@sha) |
|---|---|---|---|---|
| EDER-D-0711 | CONDITIONS | FRZ rows remain OPEN | NOT VERIFIED |  |
| EDER-D-0714 | CONDITIONS | FRZ rows remain OPEN | NOT VERIFIED |  |
| EDER-D-0725 | CONDITIONS | Scoped to local CE tenant evidence; not global TENANT-X | NOT VERIFIED |  |
| EDER-D-0728 | CONDITIONS | Security labels D/Q/Z scoped by PDC-D6-R025; FRZ-SEC open | NOT VERIFIED |  |
| EDER-D-0730 | CONDITIONS | Known gate failure at certified SHA (EQOA-A4-003/004) | STILL TRUE AS RESIDUAL | scripts/maintenance/check_intergrax_no_applications_imports.py exit 0 and check_agent_registry_bypass.py exit 0 @db1b95e58; EDER-F-0112 and EDER-F-0113 are still TRIAGED, no exact-SHA log or independent audit tracked. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0732 | CONDITIONS | FRZ-TRC/TEN/TYP not closed | NOT VERIFIED |  |
| EDER-D-0734 | CONDITIONS | Known gate failure at certified SHA (EQOA-A4-003/004) | STILL TRUE AS RESIDUAL | same gates exit 0 @db1b95e58; EDER-F-0112/F-0113 still TRIAGED; no exact-SHA log or independent audit at b233c61b1 tracked. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0736 | CONDITIONS | 15 security qualification tests failing at HEAD deferred to QUAL-X | NOT VERIFIED |  |
| EDER-D-0737 | CONDITIONS | No tenant/state/trace global claims | NOT VERIFIED |  |
| EDER-D-0739 | CONDITIONS | Known gate failure at certified SHA (EQOA-A4-003/004) | STILL TRUE AS RESIDUAL | same gates exit 0 @db1b95e58; EDER-F-0112/F-0113 still TRIAGED; no exact-SHA log or independent audit at 318a4d835 tracked. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0742 | CONDITIONS | state_x tests changed after cert SHA (7 commits) | NOT VERIFIED |  |
| EDER-D-0746 | CONDITIONS | Surface changed after fac9a43f (llm_provider_registry, integrations, config_x... | NOT VERIFIED |  |
| EDER-D-0747 | CONDITIONS | 3 pre-existing pyright errors on execution_bound_integration_resolution.py ac... | NOT VERIFIED |  |
| EDER-D-0751 | CONDITIONS | Closed-world counters re-pinned post-closure (T-IGX-041-L) | NOT VERIFIED |  |
| EDER-D-0754 | CONDITIONS | Population A only; global FRZ-REG-01..10 OPEN | NOT VERIFIED |  |
| EDER-D-0756 | CONDITIONS | Delegated acceptance is process_enforced, not recognised by IIAC | STILL TRUE AS RESIDUAL | HIST04_EARLY_AUTHORITY_NOTE.md:10@db1b95e58 and CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7: delegated acceptance is process_enforced and has no tracked Operator ratification; IIAC does not recognise it. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0757 | CONDITIONS | Acceptance bound to d9ea0d6e8; not carried to later product state | NOT VERIFIED |  |
| EDER-D-0762 | CONDITIONS | Original external-review claim unvalidated (F-03); reconciliation doc section... | NOT VERIFIED |  |
| EDER-D-0764 | CONDITIONS | 67 passed/1 skipped is historical at 33ecf19cc; suite and matrix changed afte... | NOT VERIFIED |  |
| EDER-D-0765 | CONDITIONS | OD-EBH5-03/05/06 remain OPEN/RECOMMENDED/TRACKED at baseline | STILL TRUE AS RESIDUAL | EBH_5_OPERATOR_DECISION_REGISTER.md:11,:16,:17@db1b95e58 still OPEN / RECOMMENDED / TRACKED DEBT (rows EDER-D-0159..0161 verified above). Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0766 | CONDITIONS | Scoped closure only; global FRZ PASS not claimed | NOT VERIFIED |  |
| EDER-D-0770 | CONDITIONS | Scoped closure only | NOT VERIFIED |  |
| EDER-D-0771 | CONDITIONS | Implementer session id HISTORICAL_UNRECORDED (operator exception); implemente... | STILL TRUE AS RESIDUAL | the string HISTORICAL_UNRECORDED appears on the tree only in the register, the triage list and this packet (git grep @db1b95e58); there is no tracked record of the Operator exception or of a verified implementer separation. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0772 | CONDITIONS | process_enforced: no cryptographic session proof | NOT VERIFIED |  |
| EDER-D-0773 | CONDITIONS | FRZ-EVOL-07 qualification-layer only (LIM-05); M-09H NOT_MEASURED (LIM-02); E... | NOT VERIFIED |  |
| EDER-D-0775 | CONDITIONS | Operator lines are plain 'operator @' written by delegated sessions | STILL TRUE AS RESIDUAL | HIST04_EARLY_AUTHORITY_NOTE.md:10@db1b95e58 states that no campaign delegation carries an operator-signed line; no tracked Operator ratification of the plain "operator @" lines found (canonical row EDER-D-0065 not closed). Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0780 | CONDITIONS | OD-ENT-08 signer session differs from delegation's designated session; delega... | STILL TRUE AS RESIDUAL | HIST04_EARLY_AUTHORITY_NOTE.md:10@db1b95e58; the delegation record is untracked and no tracked Operator ratification of the OD-ENT-08 line was found. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0781 | CONDITIONS | FRZ-AUD promotion SCOPED in roadmap vs plain PASS rows 01..09 | STILL TRUE AS RESIDUAL | ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:214-216@db1b95e58 FRZ-AUD-01..03 read "PASS" while PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:579 reads "Formal IIAC closure (SCOPED)" for ENT-AUDIT-X; the two still differ. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. |
| EDER-D-0784 | CONDITIONS | Ledger family parses CLOSED: misreading risk | NOT VERIFIED |  |
| EDER-D-0785 | CONDITIONS | Row cites no artifact inline (NO_ARTIFACT_CITED); owner file carries the evid... | NOT VERIFIED |  |

## 6. Rows without a verdict

58 rows in groups B, D, F1, F2 and F3 were read but not verified one by one against current development in this pass. They carry NOT VERIFIED above and are not proposed for acceptance until they are verified. No verdict was filled from a template.

## 7. The 12 named P5 rows: not proposed

EDER-D-0477, 0481, 0486, 0488, 0491, 0492, 0494, 0496, 0499, 0500, 0535 and 0562: the P5 record names an Operator exception as a possible route, but the evidence is missing and an acceptance would not supply it. What is missing:

- EDER-D-0486 (ADR3-IMP-05): no audit results; roadmap line 2018 says audited while line 396 says no artefact (contradiction not resolved); ECS-S3-08/V_AUD_INDEPENDENT_VERIFICATION.md:41 verifies a ledger line and ancestry only; HARNESS_01_ADR3_ACCEPTANCE.md:65 only requires an audit; AFS-W7-05 not run.
- EDER-D-0488 (HARNESS-01-R5-W3-R1-Q2): no W3-specific commit or record (the SHA b67281105f cited is the ADR3-IMP-05 SHA); AFS-W7-05 not run.
- EDER-D-0491 (EBH-2F (first of two rows)): no child closure named in the parent row with its SHA and a linked audit record; the first ledger row is a rejection, not a closure pin; no matrix, checklist or sha_registry.jsonl entry is an audit record.
- EDER-D-0492 (EBH-2F (second of two rows)): no audit record found.
- EDER-D-0494 (EBH-2G): no child closure named in the parent row with SHA and linked audit record; no audit artefacts exist.
- EDER-D-0496 (EBH-2H): no audit record; DW2_A2-043_CLOSURE_SHA_PER_SURFACE.md:16 only repeats the ledger line.
- EDER-D-0499 (EBH-2I): no audit record found.
- EDER-D-0500 (EBH-2I (parent of four predecessors)): the closure condition asks for a linked audit record per predecessor (EBH-2E, 2F, 2G, 2H) or each predecessor row with its own Operator EXCEPTION_ACCEPTED; no audit record exists.
- EDER-D-0535 (TRACE-X certification, 40 of 48 descendants): no review of the 40 unreviewed descendants (only 8 of 48 were sampled); the "superseded-and-accepted through descendants" wording in the TRACE-X P6 certification text is a status label, not a review.
- EDER-D-0562 (EBH-6, scoped to TEST_EXECUTION_SHA f27bfaf2): no Operator or delegate acceptance exists; EBH_6_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md has a scoped PASS for that SHA by an auditor with a generic identity and states no impact or reopen condition.

EDER-D-0501 stays open: the facts for a decision do not exist (no acceptance record at an exact SHA).

## 8. Left open, with the missing step

- EDER-D-0085: content looks met, but the reader was in the same session; needs a reader from another session who re-runs the guard file and mutation at one exact SHA with the log committed.
- EDER-D-0135: PARTLY (audit trail not composed into a product host; P11 section 5.4).
- EDER-F-0111, F-0112, F-0113, F-0114, F-0115, F-0118, F-0126, F-0144, F-0145: independent audit artefact missing; F-0113 also S2d/S2b clauses not shown.
- EDER-F-0127: audit missing; the condition names agents gates without an ollama entry.
- EDER-F-0128: Operator decision on FRZ-CFG-02/06/08 (OQ-3) plus audit.
- EDER-F-0136: two clauses unmet, plus audit.
- EDER-F-0149: the condition names APPLICATION_HOSTING.md, which does not link the classification (also a pre-G2 fix, P5 part A).
- EDER-F-0157: audit missing; exception list not verified.
- EDER-F-0178: audit missing; clauses unmet. EDER-F-0179: audit missing.
- EDER-D-0072: clause 2 (L2 sets extended) not shown (also pre-G2 fix, P5 part A).
- EDER-F-0140 and F-0141 remain pre-G2 fixes (the F-0141 sandbox leg, `uaep_executor.py:207`).

## 9. Open finding EDER-N-0005 (not added to the register by this PR)

The P9 non-author read (`EDER_NON_AUTHOR_READ_AFS_W2_03_P9.md`) found that the profile pin stores hard-code `is_durable` True (four classes in `intergrax/applications/_shared/profile_resolution/persistence.py`, lines 133-134, 178-179, 223-224, 271-272), a sibling of EDER-D-0085. It is an open finding with no register row. Its fix is in the open PR 1810 (AFS-W2-03-P12), which covers part of it and is not yet in development. The register row is proposed there, not here.

## 10. Not eligible (rows of the operator list left in their state)

| Row | Group | Reason |
|---|---|---|
| EDER-F-0020 | G01-ROW | recommendation prefers evidence (run the compat_x files); accept only if the run is not ordered |
| EDER-F-0136 | G01-ROW | recommendation: do not accept, order the fix (FRZ-TEN-10) |
| EDER-F-0140 | G01-ROW | recommendation: fix (OD-031) |
| EDER-F-0149 | G01-ROW | recommendation splits by entrypoint class; strict-production paths need adoption, not acceptance |
| EDER-F-0184 | G01-ROW | recommendation: SUPERSEDED, not an acceptance |
| EDER-F-0188 | G01-ROW | recommendation: do not accept; order E2E proof |
| EDER-F-0207 | G01-ROW | recommendation: restate closure after D-0163..0166 settle |
| EDER-F-0208 | G01-ROW | recommendation: close after confirming |
| EDER-F-0210 | G01-ROW | recommendation: order the replay of the proofs first |
| EDER-D-0038 | G01-ROW | recommendation: classify impact first; register impact UNKNOWN (schema forbids UNKNOWN for EXCEPTION_ACCEPTED) |
| EDER-D-0040 | G01-ROW | recommendation: not a platform debt, order removal of a tracked generated file |
| EDER-D-0042 | G01-ROW | recommendation: keep open, no acceptance |
| EDER-D-0062 | G01-ROW | recommendation: classify impact first and accept only the live half; row not accepted as a whole |
| EDER-D-0063 | G01-ROW | recommendation: classify impact first and accept only the live half |
| EDER-D-0064 | G01-ROW | recommendation: classify impact first and accept only the live half |
| EDER-D-0072 | G01-ROW | recommendation: authorize the red-first fix (live defect, pre-G2 package A2) |
| EDER-D-0073 | G01-ROW | recommendation: record FIXED after independent re-run |
| EDER-D-0076 | G01-ROW | recommendation: classify impact, run the Q-03 auditor; no acceptance in its place |
| EDER-D-0078 | G01-ROW | recommendation: run the fresh auditor; no acceptance |
| EDER-D-0079 | G01-ROW | recommendation: rate severity first (UNRATED) before accepting |
| EDER-D-0082 | G01-ROW | recommendation is conditional: accept only if the validators block no freeze gate; not checked |
| EDER-D-0083 | G01-ROW | recommendation: record N/A, not acceptance |
| EDER-D-0157 | G01-ROW | recommendation: record N/A |
| EDER-D-0162 | G01-ROW | recommendation: do not accept blind; ADR per finding |
| EDER-D-0163 | G01-ROW | recommendation: retain as accepted residual only together with the W1-PROD-ADR reconciliation result, which is not recorded |
| EDER-D-0164 | G01-ROW | recommendation: FIXED if review ran |
| EDER-D-0165 | G01-ROW | recommendation: verify then FIXED; P8 NOT A PRODUCT DEFECT, log link missing |
| EDER-D-0166 | G01-ROW | recommendation: scoped closure naming each residual; depends on open D-0163/D-0164/D-0165 |
| EDER-D-0167 | G01-ROW | recommendation: record N/A (superseded) |
| EDER-D-0168 | G01-ROW | recommendation: record N/A (superseded) |
| EDER-D-0169 | G01-ROW | recommendation: record N/A (superseded) |
| EDER-D-0170 | G01-ROW | recommendation: record FIXED |
| EDER-D-0172 | G01-ROW | recommendation: record FIXED |
| EDER-D-0173 | G01-ROW | recommendation is a freeze-process decision for the admission row itself, decided at AFS-W8; not a risk acceptance |
| EDER-X-0044 | G01-ROW | recommendation: decide by category rows; not an acceptance in bulk |
| EDER-D-0041 | G02-DEFERRED | recommendation requires impact classification first; register impact UNKNOWN |
| EDER-D-0105 | G02-DEFERRED | recommendation requires impact classification first; register impact UNKNOWN |
| EDER-D-0111 | G02-DEFERRED | recommendation requires impact classification first; register impact UNKNOWN and then "do not accept" |
| EDER-F-0005 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0006 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0026 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0052 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0063 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0066 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0071 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0079 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0087 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0090 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0102 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0105 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0122 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0125 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0133 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0165 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0198 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0204 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0215 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0219 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0237 | G05-S3-06-DECIDED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0152 | G05-S3-06-PENDING-DELIVERED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0233 | G05-S3-06-PENDING-DELIVERED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0238 | G05-S3-06-PENDING-DELIVERED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0196 | G05-S3-06-PENDING-G1 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0019 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0187 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0189 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0193 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0194 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0197 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0202 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0206 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0228 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0230 | G05-S3-06-PENDING-G2 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0162 | G05-S3-06-PENDING-G3 | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0034 | G06-DECISION-MAPPED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0117 | G06-DECISION-MAPPED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0163 | G06-DECISION-MAPPED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0175 | G06-DECISION-MAPPED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0212 | G06-DECISION-MAPPED | recommendation is not an acceptance (execute a recorded decision / owner package A,B,C) |
| EDER-F-0024 | G08-ACCEPT-REFUSE | recommendation: do not accept, fix |
| EDER-F-0129 | G08-ACCEPT-SINGLE-NONE | recommendation is record FIXED with reviewer, not acceptance; P8 verdict PARTLY |
| EDER-F-0043 | G08-ACCEPT-BATCH | cited roadmap lines 1938 and 1962 were reworded since the cited SHA (now qualified, no independence implied, DP-05); the recommendation was written for the old text |
| EDER-D-0658 | G08-ACCEPT-BATCH | describes a live fail-open security path (RAG fallback without profile); a test exists (pdc_x/d6 test_d6_poisoning_default.py), evidence route is the right one, not acceptance |
| EDER-D-0672 | G08-ACCEPT-SINGLE-CONDITIONS | premise outdated: roadmap line now says disable/remove/upgrade were added later (host_lifecycle.py bc7739c07); the stated limit no longer matches the tree |
| EDER-D-0046 | G02-DEFERRED | recommendation is an acceptance, but the row is not ready for one: severity UNRATED (the register never infers a severity; no rated risk to accept); INGESTED, not triaged: blockers SEVERITY_UNRATED, CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0047 | G02-DEFERRED | recommendation is an acceptance, but the row is not ready for one: severity UNRATED (the register never infers a severity; no rated risk to accept); INGESTED, not triaged: blockers SEVERITY_UNRATED, CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0048 | G02-DEFERRED | recommendation is an acceptance, but the row is not ready for one: severity UNRATED (the register never infers a severity; no rated risk to accept); INGESTED, not triaged: blockers SEVERITY_UNRATED, CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0049 | G02-DEFERRED | recommendation is an acceptance, but the row is not ready for one: severity UNRATED (the register never infers a severity; no rated risk to accept); INGESTED, not triaged: blockers SEVERITY_UNRATED, CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0051 | G02-DEFERRED | recommendation is an acceptance, but the row is not ready for one: severity UNRATED (the register never infers a severity; no rated risk to accept); INGESTED, not triaged: blockers SEVERITY_UNRATED, CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0057 | G02-DEFERRED | recommendation is an acceptance, but the row is not ready for one: severity UNRATED (the register never infers a severity; no rated risk to accept); INGESTED, not triaged: blockers SEVERITY_UNRATED, CLOSURE_CONDITION_TEMPLATE |
| EDER-D-0059 | G02-DEFERRED | recommendation is an acceptance, but the row is not ready for one: severity UNRATED (the register never infers a severity; no rated risk to accept); INGESTED, not triaged: blockers SEVERITY_UNRATED, CLOSURE_CONDITION_TEMPLATE |
| EDER-F-0015 | G08-ACCEPT-BATCH | recommendation is an acceptance, but the row is not ready for one: INGESTED, not triaged: blockers CLOSURE_CONDITION_TEMPLATE, AUDIT_NEED_UNDECIDED |
Notes: the G05 and G06 rows recommend executing a recorded decision or an owner package, not accepting a risk. The last 8 rows moved here after the check (UNRATED severity or INGESTED, so the register has no rated, triaged risk to accept) are listed with that reason. EDER-D-0658 is treated as a possible live security defect and keeps its evidence route.
