# Operator delegated rulings on the EDER final disposition, 2026-12-18 (AFS-W2-03 final)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-03).

Follows `OPERATOR_DELEGATED_RULINGS_2026-12-18_EDER_RESIDUAL.md` (PR #2174), which answered the 14 PARTIAL rows. This record covers the remaining 572 UNDISPOSED rows: the six final-wave bucket records in `docs/project/maintainers/qualification/arch_freeze_program/eder_triage/w2_03_final/` (B1 `b1.jsonl`, B2 `b2.jsonl`, B3 `b3.jsonl`, B4 `B4.jsonl`, B5 `B5.jsonl`, B6 `B6.jsonl`; PRs #2182, #2183, #2184, #2185 and their predecessors). It follows the structure and honesty rules of `OPERATOR_DELEGATED_RULINGS_2026-12-18_EDER_RESIDUAL.md` and of `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/OPERATOR_DELEGATED_RULINGS_2026-12-17_W6.md`.

## Delegation

The Operator gave two chat lines, verbatim:

1. 2026-12-17: "wybierz autonomicznie wszystkie rekomendowne opcje" (English gloss: "choose all the recommended options autonomously").
2. 2026-12-18: "Prowadź całą roadmapę w sposób autonomiczny ... bez mojego udziału" (English gloss: "run the whole roadmap autonomously ... without my involvement"; the ellipsis is the Operator's own).

Honest limit: neither line names an EDER row. They delegate the choice of the recommended option; they are not a row-specific acceptance. No row below was put to the Operator as an item-specific question. Each ruling rests on the delegation alone and becomes the Operator's item-specific decision only by the Operator's merge of this PR. The rulings are mechanical applications of the bucket proposals (each verified by the bucket executor at G2 `bcb445293091656b47c22d6589b23398c0c23666`); this record adds no independent verdict, and the PR's independent review-run is the reviewer of record for the rows that require one.

## Ratification

This record is effective on the Operator's merge of this PR (ratification). That merge is the only acceptance claimed. Until then no ruling below is in force, and every register edit in the same PR (`register.jsonl`, `partial_inventory.jsonl`) is a proposal to the Operator, not a decision. The PR changes only files under `docs/project/maintainers/qualification/enterprise_debt_register/` (record, evidence file, `register.jsonl`, `partial_inventory.jsonl`) and tests under `tests/` where a count assertion needed it. It does not edit `severity_rating_log.jsonl`, EDER-D-0473, EDER-D-0573, `governance/tickets/**` or any held path (`intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`, `pyproject.toml`, `uv.lock`).

## Selection rules used

- The option that does not overclaim is chosen. A defect that is real at G2 and cannot be fixed under the freeze (the product tree is frozen at G2) is accepted as a scoped, documented limitation (EXCEPTION_ACCEPTED, C-DEC) with its residual risk and a named closure task; it is never marked CLOSED or PASS.
- No Specification acceptance criterion is weakened. AFS-W2-03 admits FIXED, ACCEPTED-RESIDUAL with qualification, and N/A WITH EVIDENCE; PARTIAL stays only where the sole closing evidence is produced by AFS-W6-11, AFS-W6-13, AFS-W7-04 or AFS-W7-17, each such row carrying an authored closure condition bound to that task (Specification, AFS-W2-03 "Acceptance"). Final PARTIAL = 0 for those rows is verified at AFS-W7-10 (N7 unchanged).
- Qualification of every ACCEPTED-RESIDUAL row (the same five parts for all rows below): (1) residual risk, one line, in the table; (2) severity and ARCH-FREEZE impact unchanged; (3) closure task, an open task of the Specification that will own the closing evidence; (4) review trigger: the closure task records the closing evidence or an ACCEPTED-RESIDUAL backed by a residual qualification record, and the row is reopened if that evidence is absent at the freeze lock (AFS-W7-01); (5) the row's own `closure_condition` and `reopen_condition` stay in force, and the exception is not a closure.
- A closure task that is already done cannot own future evidence. Every row whose bucket named a done task (any W2..W6 task other than AFS-W6-11 and AFS-W6-13; done at development `3e1a49f3fe`: AFS-W3-15, W4-02, W5-01, W5-03, W5-04, W5-06, W5-08, W6-03, W6-04, W6-05, W6-06, W6-07, W6-08) is rebound to the open task that will own the evidence (table "Rebound closure tasks").
- State of the tree: development at `3e1a49f3fe56c0a48ad836ee10ca61341123e85a`; G2 is `bcb445293091656b47c22d6589b23398c0c23666`; AFS-W6-11 and AFS-W6-13 are not done (AFS-W6-11 preconditions and the F10 matrix refresh only).

## Summary

| Outcome | Rows | Register effect |
|---|---|---|
| FIXED (incl. 2 DOCFIX) | 167 | `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED, `closure_evidence` = bucket evidence |
| N/A WITH EVIDENCE | 19 | `lifecycle_state` SUPERSEDED or WITHDRAWN, `closure_evidence`, `superseded_by` for duplicates |
| ACCEPTED-RESIDUAL | 354 | `lifecycle_state` and `disposition` EXCEPTION_ACCEPTED citing this record |
| PARTIAL-BOUND | 32 | row stays non-terminal; authored `closure_condition` and `closure_task` bound to one of AFS-W6-11, AFS-W6-13, AFS-W7-04, AFS-W7-17 |
| Total bucket rows | 572 | |

Rows with `independent_review_required` (or `needs_independent_audit` yes with a CLOSED or SUPERSEDED outcome) name the independent review-run of this PR as the reviewer of record in `reviewed_by`; those without a `independent_audit_ref` carry a `BOUND:AFS-W2-03-FINAL-APPLICATION` reference whose verdict is `PENDING_REVIEW_RUN` until that review-run posts its receipt. The review-run does not close a row by itself: a row it rejects is returned to its prior state by a follow-up.

Six rows (EDER-F-0187, EDER-F-0189, EDER-F-0237, EDER-D-0038, EDER-D-0079, EDER-D-0082) had `frz_arch_freeze_impact` UNKNOWN, which the register schema does not admit for EXCEPTION_ACCEPTED. Their impact is set to CONDITIONS (the conservative class); this is the only field changed by ruling other than the disposition fields.

## Operator decisions: EDER-D-0021 and EDER-D-0105

Both rows are Operator decisions (GitHub settings and an owner decision are reserved). The recommended option is recorded here under the delegation; the register proposes the exception, which the Operator confirms by merging this PR.

| Row | Options | Recommended (recorded) | Register effect |
|---|---|---|---|
| EDER-D-0021 (BLK-CI-ENFORCE, BLOCKER: branch protection and required checks on `development`) | A: accept the compensating control (the local `igx_gov` merge and prepush gates plus CI checks, the terms of EDER-D-0016 and EDER-D-0171 under OD-ENT-02) as ACCEPTED-RESIDUAL until the Operator enables protection. B: Operator enables branch protection and required checks (GitHub settings; reserved). C: leave open. | A. It does not overclaim, keeps severity BLOCKER and impact CONDITIONS unchanged, and leaves B open as the closing path. | EXCEPTION_ACCEPTED, closure task AFS-W8-05 (formal admission decisions), reopen when branch protection is enabled or the compensating control degrades. No GitHub setting is changed by this PR. |
| EDER-D-0105 (capability sampling/roots extensions: DEFERRED_WITH_JUSTIFICATION without justification) | A: accept the gap as a documented limitation and add the written justification (or reclassify UNSUPPORTED_BY_DESIGN citing the OD-MCP decision) by an owner patch. B: leave open. | A, bound to AFS-W6-13 (MCP-SERVER-X predecessor closure, which re-reads the gap register at its closing SHA); the owner patch itself needs the owner decision and is not made here. | EXCEPTION_ACCEPTED, closure task AFS-W6-13, severity INFO unchanged. |

## Rows that differ from their bucket proposal

- EDER-D-0023: bucket b3 proposed RESIDUAL. The earlier ruling `OPERATOR_DELEGATED_RULINGS_2026-12-18_EDER_RESIDUAL.md` (row EDER-D-0023) binds it to AFS-W7-17 and issues no exception; that ruling stands. The row stays PARTIAL-BOUND to AFS-W7-17 with its existing authored closure condition (EDER-D-0024 stays SUPERSEDED by it).
- EDER-D-0190, EDER-D-0191, EDER-D-0192: bucket B4 proposed N/A (duplicates of EDER-D-0185). They are HIGH, and the Operator rule recorded with the P30 B edits (`tests/unit/qualification/test_eder_p30_operator_register.py`, HIGH rows never withdrawn or superseded) forbids superseding them. They become ACCEPTED-RESIDUAL bound to AFS-W7-17, the closure task of the survivor EDER-D-0185.
- Buckets B3 and B4 proposed `EXCEPTION_ACCEPTED_PROPOSED`, B5 and B6 carried placeholders (`PROPOSAL ONLY - not ratified`, `PENDING_INDEPENDENT_REVIEW`). These are replaced by the fields set in this PR (record path above, delegation, review-run as reviewer of record).
- B6 PARTIAL-BOUND rows proposed `lifecycle_state` PLANNED and `disposition` REQUALIFY_PENDING; B5 proposed an invalid `disposition` PARTIAL. Neither state change is applied: the rows keep their current lifecycle and disposition and gain only the closure condition and binding.
- B5 severity proposals equal the register severity for every RESIDUAL row; no severity changes anywhere (`severity_rating_log.jsonl` untouched).

## Rebound closure tasks

Closure tasks named by a bucket that are already done, and the open task now bound (evidence owner chosen from the Specification):

| Done task named by the bucket | Rebound to | Why |
|---|---|---|
| AFS-W3-15 (1 rows) | AFS-W7-10 | AFS-W7-10 DEBT family promotion depends on AFS-W3-15 and the EDER counters |
| AFS-W4-02 (1 rows) | AFS-W8-01 | AFS-W8-01 verifies the post-freeze policy (ACT-N11 product paths) at M3 |
| AFS-W5-01 (1 rows) | AFS-W7-05 | AFS-W7-05 re-accepts historical PASS rows at M3 (carrier inventory) |
| AFS-W5-03 (8 rows) | AFS-W7-11 | AFS-W7-11 DOC family promotion depends on AFS-W5-03..06 and re-reads the roadmap statements at M3 |
| AFS-W5-04 (1 rows) | AFS-W7-08 | row-specific override (list below); the default for this task is in the other line |
| AFS-W5-04 (1 rows) | AFS-W7-10 | row-specific override (list below); the default for this task is in the other line |
| AFS-W5-04 (1 rows) | AFS-W7-15 | row-specific override (list below); the default for this task is in the other line |
| AFS-W5-04 (2 rows) | AFS-W7-21 | row-specific override (list below); the default for this task is in the other line |
| AFS-W5-06 (1 rows) | AFS-W6-11 | AFS-W6-11 final pin owns the B6-F10 matrix evidence |
| AFS-W5-08 (2 rows) | AFS-W7-17 | AFS-W7-17 REL family (engineering debt) |
| AFS-W6-03 (7 rows) | AFS-W6-13 | AFS-W6-13 verifies TOOL-LIFE-X and DIST-SCALE-X closure (10/10) |
| AFS-W6-04 (5 rows) | AFS-W6-13 | AFS-W6-13 verifies ROADMAP-REPLAY-X and DUP-X counters |
| AFS-W6-05 (2 rows) | AFS-W7-05 | AFS-W7-05 requalifies STA/TRC families at M3 |
| AFS-W6-06 (6 rows) | AFS-W6-13 | AFS-W6-13 verifies MCP-SERVER-X and the delta predecessors |
| AFS-W6-07 (3 rows) | AFS-W7-05 | AFS-W7-05 requalifies the verified families at M3 |
| AFS-W6-08 (6 rows) | AFS-W6-13 | AFS-W6-13 verifies ENT-AUDIT-X and the HIST-85 predecessors |
| AFS-W6-08 (1 rows) | AFS-W7-05 | row-specific override (list below); the default for this task is in the other line |
| AFS-W7-04 (1 rows) | AFS-W6-13 | row-specific override (list below); the default for this task is in the other line |
| AFS-W7-04 (1 rows) | AFS-W8-05 | row-specific override (list below); the default for this task is in the other line |

Row-specific overrides: EDER-F-0182 to AFS-W7-10 (FRZ-DEBT inventory), EDER-F-0088 and EDER-F-0016 to AFS-W7-21 (cross-family counters), EDER-F-0120 to AFS-W7-08 (BND), EDER-D-0585 to AFS-W7-15 (PRD), EDER-F-0076 to AFS-W7-05 (CTL), EDER-D-0021 to AFS-W8-05, EDER-D-0105 to AFS-W6-13.

## PARTIAL rows bound to AFS-W6-11, AFS-W6-13, AFS-W7-04 or AFS-W7-17

PARTIAL is ESTABLISHED in `partial_inventory.jsonl` (all 1073 rows assessed). The 32 bucket rows below, plus the existing EDER-D-0023 (this record keeps its earlier ruling) and its duplicate EDER-D-0024, are the only PARTIAL rows; every one carries an authored closure condition on the register row bound to one of the four tasks. No exception is issued for them.

| Row | Bound task | Authored closure condition (register `closure_condition`) |
|---|---|---|
| EDER-D-0023 | AFS-W7-17 | Closes when the AFS-W7-17 evidence either shows B0-B5 pre-execution failures as a typed diagnostic (committed test at an exact SHA with log or JUnit), or carries an ACCEPTED-RESIDUAL disposition for B0-B5 backed by a residual qualification record produced in AFS-W7-17 and accepted independently. A scoped exception without that record does not close it. |
| EDER-D-0010 | AFS-W7-04 | Closes only when AFS-W7-04 produces the closing evidence for this row (P28: assigned to AFS-W7-04 (W204:93,122); closing evidence is a later independent run) or an ACCEPTED-RESIDUAL disposition backed by a residual qualification record produced in AFS-W7-04. Prior condition: Independent acceptance of ECAP 2.1-2.7 (FRZ-RPL-01..04) at FREEZE_SHA is committed (T-B7-VBN-INDEPENDENT-ACCEPT) with auditor and SHA. |
| EDER-D-0177 | AFS-W7-04 | FIND-FORMAL-B6 and FIND-ACCEPTED-BASELINE are confirmed superseded (gap register L5, L67, L68; B6 SHA 1dd76933 / add6a6ce, accepted_baseline_sha 480550d8). FIND-VBN-PARTIAL closes when AFS-W7-04 records 7/7 PASS for VBN 2.1-2.7 plus the SQLite annex at M3. |
| EDER-D-0218 | AFS-W7-04 | Closes when the AFS-W7-04 independent verdict records PASS for the VBN replay re-verification at FREEZE_CERTIFICATION_SHA. |
| EDER-D-0226 | AFS-W6-13 | Closes when the AFS-W6-13 predecessor table records the ENT-AUDIT-X independent audit residual (IIAC PASS_SCOPED is internal) with an independent verdict. |
| EDER-D-0261 | AFS-W6-13 | Closed only when AFS-W6-13 produces the closing evidence or an ACCEPTED-RESIDUAL with a residual qualification record. EXACT_BLOCKERS ONLY matrix open (docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2291). |
| EDER-D-0262 | AFS-W6-13 | Closed only when AFS-W6-13 produces the closing evidence or an ACCEPTED-RESIDUAL with a residual qualification record. Predecessors not independently certified; W6-13 verifies predecessor closure 10/10. |
| EDER-D-0264 | AFS-W6-13 | Closes when the AFS-W6-13 verdict records G-SKILL, F10/T-IGX-034-F, OD-HIST04-A/B/C, T-IGX-034-C/D/G CLOSED with independent exact-SHA evidence at M3. |
| EDER-D-0339 | AFS-W7-17 | Closed only when AFS-W7-17 produces the closing evidence or an ACCEPTED-RESIDUAL with a residual qualification record. Parent D03-A OPEN/BLOCKED (docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2237); survivor row. |
| EDER-D-0340 | AFS-W7-17 | Closed only when AFS-W7-17 produces the closing evidence or an ACCEPTED-RESIDUAL with a residual qualification record. D03-B, D03-C BLOCKED; survivor row. |
| EDER-D-0341 | AFS-W7-17 | Closed only when AFS-W7-17 produces the closing evidence or an ACCEPTED-RESIDUAL with a residual qualification record. OD-D03-A-06/07 unresolved (docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2237). |
| EDER-D-0344 | AFS-W7-17 | Closes when the AFS-W7-17 evidence records OD-D03-A-02, 06 and 07 either ratified by the Operator or as an ACCEPTED-RESIDUAL live-only disposition backed by a residual qualification record produced in AFS-W7-17, and a non-author reviewer confirms that the OD-01 class row and the parent row agree and that the status of 03/04/05/08 in the register matches the direction record. |
| EDER-D-0364 | AFS-W7-17 | Closes when the AFS-W7-17 evidence either shows the trusted history-evidence inventory extended beyond PIS-only with the CREATE gate using it (tracked record audited independently), or carries an ACCEPTED-RESIDUAL disposition for legacy-history CREATE admission backed by a residual qualification record produced in AFS-W7-17 and accepted independently. A scoped exception without that record does not close it. |
| EDER-D-0393 | AFS-W7-17 | Closes when AFS-W7-17 evidence includes an independent audit PASS of the stable CREATE identity at M3. |
| EDER-D-0436 | AFS-W7-04 | Closed only when AFS-W7-04 produces the closing evidence or an ACCEPTED-RESIDUAL with a residual qualification record. Same VBN blockers; independent acceptance needed. |
| EDER-D-0460 | AFS-W7-17 | Closes when the AFS-W7-17 evidence records PROD-Q-P1 (roadmap row 578) as CLOSED or N/A with evidence, or as an ACCEPTED-RESIDUAL live-only disposition under X-1 backed by a residual qualification record produced in AFS-W7-17 and accepted independently. |
| EDER-D-0505 | AFS-W7-17 | Closes when AFS-W7-17 produces the HARNESS-W4 replay at the closure SHA (or a requalification with delta to e8b51e2a1) with the artefact preserved outside gitignored .tmp; verified at AFS-W7-10. |
| EDER-D-0567 | AFS-W6-11 | The final pin replay (AFS-W6-11) passes and MANIFEST current TEST_EXECUTION_SHA equals the replayed pin; last_replay is FAILED_NOT_B6_PASS at HEAD. |
| EDER-D-0568 | AFS-W6-11 | Closes on the AFS-W6-11 F10 normative matrix recomputed at the freeze pin (render AFS-W5-06) with C1 and C4 PASS; verified at AFS-W7-10. |
| EDER-D-0569 | AFS-W6-11 | Closes on the independent B6 re-execution of the suite at the freeze pin recorded by AFS-W6-11, incl. replay dispatch; verified at AFS-W7-10. |
| EDER-D-0570 | AFS-W7-04 | Closes when OD-EBH7-SCOPE-RESIDUAL is decided by the Operator and T-B7-VBN-INDEPENDENT-ACCEPT is executed by AFS-W7-04 (VBN independent acceptance) or withdrawn; verified at AFS-W7-10. |
| EDER-D-0571 | AFS-W6-11 | Closes when the AFS-W6-11 final pin absorbs the later product commits, the re-pinned replay is recorded and the commit count is recomputed at the pin; verified at AFS-W7-10. |
| EDER-D-0592 | AFS-W6-13 | Closes on the AFS-W6-13 predecessor closure verification certifying the five ACCEPT_SCOPED predecessors or closing/accepting their EXACT_BLOCKERs (G-SKILL, F10, OD-HIST04-A/B/C, 034-C/D/G/H); verified at AFS-W7-10. |
| EDER-D-0595 | AFS-W6-13 | Closes when AFS-W6-13 records SKILL-X CLOSED with G-SKILL closed by independent exact-SHA evidence at M3 (RM@499). |
| EDER-F-0025 | AFS-W6-13 | Closed when AFS-W6-13 records independent verification of the predecessor closure at M3 with exact SHA evidence |
| EDER-F-0033 | AFS-W6-13 | Closed when AFS-W6-13 records independent verification of the predecessor closure at M3 with exact SHA evidence |
| EDER-F-0047 | AFS-W6-13 | Closed when AFS-W6-13 records independent verification of the predecessor closure at M3 with exact SHA evidence |
| EDER-F-0050 | AFS-W6-13 | Closed when AFS-W6-13 records independent verification of the predecessor closure at M3 with exact SHA evidence |
| EDER-F-0053 | AFS-W6-13 | Closed when AFS-W6-13 records independent verification of the predecessor closure at M3 with exact SHA evidence |
| EDER-F-0056 | AFS-W6-13 | Closed when AFS-W6-13 records independent verification of the predecessor closure at M3 with exact SHA evidence |
| EDER-F-0064 | AFS-W6-13 | Closed when AFS-W6-13 records independent verification of the predecessor closure at M3 with exact SHA evidence |
| EDER-F-0079 | AFS-W7-04 | Closes when AFS-W7-04 VBN independent verdicts name the independence basis (auditor session distinct from implementer) for CONFIG-X, COMPAT-X and TENANT-X per closing SHA, with the AFS-W6-06 verdict and AFS-W6-07 family suites as inputs. |
| EDER-D-0024 | (follows EDER-D-0023: AFS-W7-17) | SUPERSEDED by EDER-D-0023 with partial true, unchanged |

## N/A WITH EVIDENCE

| Row | State | Superseded by | Evidence (bucket record) |
|---|---|---|---|
| EDER-D-0029 | SUPERSEDED | EDER-D-0027 | field split of DG-003; survivor EDER-D-0027 is CLOSED/CLOSED_VERIFIED in the register |
| EDER-D-0030 | SUPERSEDED | EDER-D-0027 | field split of DG-003; survivor EDER-D-0027 is CLOSED/CLOSED_VERIFIED in the register |
| EDER-D-0076 | WITHDRAWN | - | The fresh independent DIST-SCALE-X audit demanded by OD-ROUTE-DS4 has run: docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md (NOT CLOSED at full... |
| EDER-D-0078 | WITHDRAWN | - | The fresh TOOL-LIFE-X re-audit per OD-ROUTE-DS3 has run as AFS-W6-03: docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md (CONDITIONAL); rulings R-... |
| EDER-D-0193 | SUPERSEDED | EDER-D-0186 | Duplicate of EDER-D-0186 (same R5 one-gate evidence note); EDER-D-0186 closes on ECS-S5-25 DISPOSITION_RECORD.md:12. |
| EDER-D-0224 | SUPERSEDED | EDER-D-0218 | Duplicate of EDER-D-0218 (same VBN independent re-verification); body text of the row says so. |
| EDER-D-0267 | SUPERSEDED | EDER-D-0262 | Exact duplicate of EDER-D-0262 (ALL_PRE_ENT_PREDECESSORS_INDEPENDENTLY_CERTIFIED not claimed; docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2290). Survivor 0262 stays non... |
| EDER-D-0291 | WITHDRAWN | - | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2235-2237 D03-A rows state provider-neutral scope with cloud NOT AUTHORIZED; scope note, not a defect |
| EDER-D-0333 | WITHDRAWN | - | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2237 states cloud execution and provisioning remain NOT AUTHORIZED and D03-A is not closed; the row records a scope limit th... |
| EDER-D-0335 | WITHDRAWN | - | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2237 states offline implementation is authorized by the D03-A direction row, so the row (authority not granted by this row)... |
| EDER-D-0338 | WITHDRAWN | - | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2237 states cloud execution and provisioning remain NOT AUTHORIZED and D03-A is not closed; the row records a scope limit th... |
| EDER-D-0355 | WITHDRAWN | - | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2237 states cloud execution and provisioning remain NOT AUTHORIZED and D03-A is not closed; the row records a scope limit th... |
| EDER-D-0414 | WITHDRAWN | - | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:597,:1309 state SFX closure follows SEF GATE-SEF-FULL + scoped B6 (one-way edge); this is a post-freeze stage condition of S... |
| EDER-D-0423 | WITHDRAWN | - | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:598 SEF-X is a post-freeze track whose ADR-SEF-001 Proposed state is its own entry decision, not an ARCH-FREEZE defect |
| EDER-D-0426 | WITHDRAWN | - | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:597,:1309 state SFX closure follows SEF GATE-SEF-FULL + scoped B6 (one-way edge); this is a post-freeze stage condition of S... |
| EDER-D-0580 | WITHDRAWN | - | Not a debt: row text and closure condition state it is an assessor scope note (B10 brief), not an obligation; the underlying OD register and gap-register state is tracked in the batch B8 rows alrea... |
| EDER-D-0581 | WITHDRAWN | - | Not a debt: row text and closure condition state it is an assessor scope note (B10 brief, status and dependency validity only), not an obligation; the underlying stage status is tracked in its own... |
| EDER-D-0589 | SUPERSEDED | EDER-F-0045 | Search-caveat note of the assessor; the missing audit itself is tracked as EQOA-A2-015 = EDER-F-0045 (open). |
| EDER-F-0230 | SUPERSEDED | EDER-F-0117 | same subject as EDER-F-0117 (P28 route R3) |

## FIXED rows

167 rows (CLOSED, CLOSED_VERIFIED). The evidence for each is the `closure_evidence` field on the row (bucket verification at G2 or at development for documents); the bucket record names file and line. Rows: EDER-D-0015, EDER-D-0018, EDER-D-0019, EDER-D-0035, EDER-D-0036, EDER-D-0037, EDER-D-0073, EDER-D-0074, EDER-D-0077, EDER-D-0080, EDER-D-0081, EDER-D-0083, EDER-D-0084, EDER-D-0085, EDER-D-0102, EDER-D-0106, EDER-D-0111, EDER-D-0112, EDER-D-0137, EDER-D-0146, EDER-D-0157, EDER-D-0174, EDER-D-0180, EDER-D-0184, EDER-D-0186, EDER-D-0188, EDER-D-0189, EDER-D-0196, EDER-D-0201, EDER-D-0202, EDER-D-0203, EDER-D-0206, EDER-D-0208, EDER-D-0210, EDER-D-0211, EDER-D-0212, EDER-D-0216, EDER-D-0217, EDER-D-0222, EDER-D-0229, EDER-D-0233, EDER-D-0234, EDER-D-0236, EDER-D-0237, EDER-D-0238, EDER-D-0242, EDER-D-0244, EDER-D-0248, EDER-D-0257, EDER-D-0259, EDER-D-0266, EDER-D-0280, EDER-D-0350, EDER-D-0375, EDER-D-0376, EDER-D-0390, EDER-D-0402, EDER-D-0403, EDER-D-0405, EDER-D-0408, EDER-D-0413, EDER-D-0433, EDER-D-0435, EDER-D-0440, EDER-D-0441, EDER-D-0442, EDER-D-0443, EDER-D-0444, EDER-D-0445, EDER-D-0446, EDER-D-0449, EDER-D-0450, EDER-D-0456, EDER-D-0458, EDER-D-0459, EDER-D-0474, EDER-D-0476, EDER-D-0482, EDER-D-0487, EDER-D-0503, EDER-D-0509, EDER-D-0512, EDER-D-0514, EDER-D-0515, EDER-D-0517, EDER-D-0518, EDER-D-0521, EDER-D-0523, EDER-D-0524, EDER-D-0528, EDER-D-0532, EDER-D-0559, EDER-D-0560, EDER-D-0574, EDER-D-0660, EDER-D-0672, EDER-D-0742, EDER-F-0001, EDER-F-0003, EDER-F-0004, EDER-F-0005, EDER-F-0006, EDER-F-0009, EDER-F-0010, EDER-F-0011, EDER-F-0012, EDER-F-0013, EDER-F-0014, EDER-F-0017, EDER-F-0018, EDER-F-0021, EDER-F-0022, EDER-F-0027, EDER-F-0029, EDER-F-0030, EDER-F-0032, EDER-F-0037, EDER-F-0038, EDER-F-0040, EDER-F-0041, EDER-F-0044, EDER-F-0048, EDER-F-0051, EDER-F-0055, EDER-F-0057, EDER-F-0060, EDER-F-0061, EDER-F-0063, EDER-F-0068, EDER-F-0070, EDER-F-0077, EDER-F-0082, EDER-F-0085, EDER-F-0089, EDER-F-0095, EDER-F-0098, EDER-F-0100, EDER-F-0111, EDER-F-0112, EDER-F-0113, EDER-F-0114, EDER-F-0115, EDER-F-0116, EDER-F-0118, EDER-F-0123, EDER-F-0124, EDER-F-0126, EDER-F-0127, EDER-F-0130, EDER-F-0136, EDER-F-0139, EDER-F-0141, EDER-F-0144, EDER-F-0145, EDER-F-0151, EDER-F-0154, EDER-F-0157, EDER-F-0161, EDER-F-0179, EDER-F-0184, EDER-F-0202, EDER-F-0212, EDER-F-0222, EDER-F-0224, EDER-F-0226, EDER-F-0234, EDER-F-0238.

## Residual rulings (ACCEPTED-RESIDUAL, one ruling per row)

Every row: ruling EXCEPTION_ACCEPTED; qualification as in "Selection rules used"; severity unchanged. Anchor of each row: the `#<reg_id>` lowercase fragment cited in the row's `acceptance_record`.

| Row | Severity | Closure task | Residual risk (full text on the register row) |
|---|---|---|---|
| EDER-D-0001 | LOW | AFS-W7-10 | Claim not verified at G2; DEBT family promotion (T-B7-PROMOTE-DEBT) owns inventory and promotion of this debt row |
| EDER-D-0002 | LOW | AFS-W7-04 | Docs: the R1-R13 historical registers are not enumerated; the claim "no new OPEN blocker" is not re-readable. |
| EDER-D-0003 | INFO | AFS-W7-10 | Claim not verified at G2; DEBT family promotion (T-B7-PROMOTE-DEBT) owns inventory and promotion of this debt row |
| EDER-D-0004 | INFO | AFS-W7-10 | Claim not verified at G2; DEBT family promotion (T-B7-PROMOTE-DEBT) owns inventory and promotion of this debt row |
| EDER-D-0006 | INFO | AFS-W7-10 | Claim not verified at G2; DEBT family promotion (T-B7-PROMOTE-DEBT) owns inventory and promotion of this debt row |
| EDER-D-0007 | INFO | AFS-W7-10 | Claim not verified at G2; DEBT family promotion (T-B7-PROMOTE-DEBT) owns inventory and promotion of this debt row |
| EDER-D-0008 | INFO | AFS-W7-10 | Claim not verified at G2; DEBT family promotion (T-B7-PROMOTE-DEBT) owns inventory and promotion of this debt row |
| EDER-D-0009 | HIGH | AFS-W7-10 | open code debt |
| EDER-D-0011 | BLOCKER | AFS-W7-04 | FRZ rows depend on an Operator-signed record that is not yet tracked. |
| EDER-D-0012 | BLOCKER | AFS-W7-04 | FRZ rows depend on an Operator-signed record that is not yet tracked. |
| EDER-D-0021 | BLOCKER | AFS-W8-05 (was AFS-W7-04) | branch protection not enabled |
| EDER-D-0028 | INFO | AFS-W7-04 | DG-003 outcome recorded (DIAGNOSTIC_GAP_LEDGER.md:5, DIAGNOSTICS.md:441) but the non-author read is not recorded. |
| EDER-D-0031 | LOW | AFS-W7-17 | DG-005 cross-process test fails on the Windows 260-char path limit from a long worktree path; needs a short path or CI run with committed log. |
| EDER-D-0038 | MEDIUM | AFS-W7-06 | Heuristic may admit a mismatch outside tested shapes; severity unchanged. |
| EDER-D-0041 | MEDIUM | AFS-W7-15 | Path B live production slice (X-1) is not provable offline; PROD-Q live parts stay open. |
| EDER-D-0042 | MEDIUM | AFS-W7-04 | L9 attestation rests on reused evidence; severity unchanged. |
| EDER-D-0046 | HIGH | AFS-W7-19 | Live IdP, multi-instance trust anchor and provider sandboxes (X-1/X-2) are not provable offline; claim stays NOT_CLAIMED. |
| EDER-D-0047 | HIGH | AFS-W7-19 | Live IdP, multi-instance trust anchor and provider sandboxes (X-1/X-2) are not provable offline; claim stays NOT_CLAIMED. |
| EDER-D-0048 | HIGH | AFS-W7-19 | Live IdP, multi-instance trust anchor and provider sandboxes (X-1/X-2) are not provable offline; claim stays NOT_CLAIMED. |
| EDER-D-0049 | HIGH | AFS-W7-19 | Live IdP, multi-instance trust anchor and provider sandboxes (X-1/X-2) are not provable offline; claim stays NOT_CLAIMED. |
| EDER-D-0051 | HIGH | AFS-W7-17 | Multi-instance global first-writer PIS needs live infrastructure (Decision-03). |
| EDER-D-0057 | HIGH | AFS-W7-15 | Path B live production slice (X-1) is not provable offline; PROD-Q live parts stay open. |
| EDER-D-0059 | HIGH | AFS-W7-15 | Path B live production slice (X-1) is not provable offline; PROD-Q live parts stay open. |
| EDER-D-0069 | INFO | AFS-W7-04 | Operator-decision part (SEC-05, Decision-03/D03-A) is NOT_SIGNED; docs only. |
| EDER-D-0070 | HIGH | AFS-W7-04 | The green P2-C HTTP admission run has no committed log/JUnit at an exact SHA. |
| EDER-D-0071 | INFO | AFS-W7-16 | FRZ-REG promotion split decision not cited by the checklist; checklist rows FRZ-REG-01/10 are OPEN. |
| EDER-D-0079 | UNRATED | AFS-W7-17 | Chaos-script defect may persist; UNRATED. |
| EDER-D-0082 | LOW | AFS-W7-17 | Delegated closure publication would be refused by the preflight; LOW. |
| EDER-D-0094 | INFO | AFS-W7-04 | EBH-4 R1 gate log is not committed at an exact SHA. |
| EDER-D-0097 | MEDIUM | AFS-W7-05 (was AFS-W6-07) | replay not run |
| EDER-D-0098 | MEDIUM | AFS-W7-04 | The green P2-C HTTP admission run has no committed log/JUnit at an exact SHA. |
| EDER-D-0099 | MEDIUM | AFS-W7-04 | protocol revision not pinned |
| EDER-D-0103 | HIGH | AFS-W7-17 | L2 MCP exposure test needs the fastmcp extra, which is not installed in this environment; L1 evidence only. |
| EDER-D-0105 | INFO | AFS-W6-13 (was AFS-W7-04) | owner decision pending |
| EDER-D-0107 | HIGH | AFS-W6-13 (was AFS-W6-06) | R-P8-01 open |
| EDER-D-0110 | MEDIUM | AFS-W6-13 (was AFS-W6-06) | open audit conditions |
| EDER-D-0113 | MEDIUM | AFS-W7-19 | in-process generated keys remain |
| EDER-D-0114 | LOW | AFS-W7-19 | empty revocation source in lab composition |
| EDER-D-0115 | LOW | AFS-W7-19 | revocation feed subscriber missing |
| EDER-D-0116 | MEDIUM | AFS-W7-17 | lifecycle verb unused in production |
| EDER-D-0117 | LOW | AFS-W7-17 | lifecycle verbs unused in production |
| EDER-D-0119 | MEDIUM | AFS-W7-19 | no egress classifier or redaction |
| EDER-D-0121 | LOW | AFS-W7-04 | refusal normalization not proven for the Claude stream path |
| EDER-D-0123 | MEDIUM | AFS-W7-17 | XD-05 proof uses a test double |
| EDER-D-0124 | MEDIUM | AFS-W7-17 (was AFS-W5-08) | claim limited only in a draft manifest |
| EDER-D-0125 | LOW | AFS-W7-04 | closing evidence not independently reviewed |
| EDER-D-0126 | LOW | AFS-W7-17 | admission not called in production |
| EDER-D-0127 | MEDIUM | AFS-W7-17 | evaluator not constructed in production |
| EDER-D-0128 | MEDIUM | AFS-W7-17 (was AFS-W5-08) | no groundedness evaluator |
| EDER-D-0130 | MEDIUM | AFS-W7-17 | authorization gate not enforced in CI |
| EDER-D-0131 | LOW | AFS-W7-04 | secret-handling audit findings partially open |
| EDER-D-0132 | MEDIUM | AFS-W7-19 | R009 not composed in a production host |
| EDER-D-0134 | MEDIUM | AFS-W7-19 | bytecode-cache limit; audit pending |
| EDER-D-0135 | MEDIUM | AFS-W7-04 | closing evidence not independently reviewed |
| EDER-D-0136 | MEDIUM | AFS-W7-04 | independent acceptance open |
| EDER-D-0138 | LOW | AFS-W7-04 | closing evidence not independently reviewed |
| EDER-D-0140 | LOW | AFS-W7-18 | no host supplies a retry policy |
| EDER-D-0142 | LOW | AFS-W7-17 | no host uses the governed read port |
| EDER-D-0143 | MEDIUM | AFS-W7-19 | tenant scope in artifact write open |
| EDER-D-0144 | MEDIUM | AFS-W7-19 | tenant scope open |
| EDER-D-0145 | LOW | AFS-W7-04 | closing evidence not independently reviewed |
| EDER-D-0147 | LOW | AFS-W7-04 | closing evidence not independently reviewed |
| EDER-D-0151 | LOW | AFS-W7-04 | closing evidence not independently reviewed |
| EDER-D-0153 | LOW | AFS-W7-17 | CAS holds only over conditional-write stores |
| EDER-D-0162 | INFO | AFS-W7-04 | Wildcard decision row reads as open; INFO. |
| EDER-D-0163 | INFO | AFS-W7-04 | Register line out of date; INFO. |
| EDER-D-0164 | INFO | AFS-W7-04 | Register status out of date; INFO. |
| EDER-D-0165 | INFO | AFS-W7-17 | Sanctioned registry untested on duckdb; INFO. |
| EDER-D-0170 | INFO | AFS-W8-05 | Non-implementer confirmation not yet recorded; INFO. |
| EDER-D-0172 | INFO | AFS-W8-05 | Non-implementer confirmation not yet recorded; INFO. |
| EDER-D-0173 | INFO | AFS-W8-05 | Admission not recorded by design before FREEZE; INFO. |
| EDER-D-0175 | LOW | AFS-W7-22 | Mechanical entry condition (OPEN = 0 / BLOCKED = 0 except PROD-Q live) is checked at entry, not at G2. |
| EDER-D-0176 | LOW | AFS-W7-02 | Freeze-SHA enterprise audit PASS is produced by the FREEZE certifying run. |
| EDER-D-0178 | UNRATED | AFS-W7-15 | Path B live production slice (X-1) is not provable offline; PROD-Q live parts stay open. |
| EDER-D-0179 | UNRATED | AFS-W7-15 | Live Path B isolation/production provider qualification is excluded (X-2, X-1 of the spec); no E2B/Modal/Daytona production claim exists. |
| EDER-D-0182 | HIGH | AFS-W7-19 | Docker-only privileged egress qualification is out of scope (X-6). |
| EDER-D-0185 | HIGH | AFS-W7-17 | HIGH: live Redis idempotency-ledger behavioural matrix has no owner stage; OPD-03 owner and reopen condition still unrecorded by the Operator. |
| EDER-D-0190 | HIGH | AFS-W7-17 | Duplicate of EDER-D-0185 (same live Redis behavioral matrix debt, HIGH); the Operator rule of the P30 B record keeps HIGH rows from being superseded, so the row stays... |
| EDER-D-0191 | HIGH | AFS-W7-17 | Duplicate of EDER-D-0185 (same live Redis behavioral matrix debt, HIGH); the Operator rule of the P30 B record keeps HIGH rows from being superseded, so the row stays... |
| EDER-D-0192 | HIGH | AFS-W7-17 | Duplicate of EDER-D-0185 (same live Redis behavioral matrix debt, HIGH); the Operator rule of the P30 B record keeps HIGH rows from being superseded, so the row stays... |
| EDER-D-0195 | INFO | AFS-W7-05 | FRZ-CFG-08 requalification is the AFS-W7-05 task; no evidence before it. |
| EDER-D-0204 | UNRATED | AFS-W7-04 | Cert-campaign DS-6 content still not stated; ARCH-FREEZE DS-6 is a different decision. |
| EDER-D-0205 | INFO | AFS-W7-21 | No FRZ promotion recorded for the family yet; stays "not global FRZ PASS". |
| EDER-D-0207 | INFO | AFS-W7-21 | No FRZ promotion recorded for the family yet; stays "not global FRZ PASS". |
| EDER-D-0209 | LOW | AFS-W7-15 | R1-SQLITE-ENV-01 GCA SQLite bootstrap failure not reproduced or classified under FRZ-PRD-04. |
| EDER-D-0214 | LOW | AFS-W7-10 (was AFS-W3-15) | Legacy Memory wire readers still exist; they are tracked compatibility debt. |
| EDER-D-0215 | LOW | AFS-W7-04 | Section 3 table rows for EBH-3-R1/R2 not verified here. |
| EDER-D-0219 | MEDIUM | AFS-W7-04 | One skipped test and SQLite RPL-F recovery not claimed. |
| EDER-D-0220 | INFO | AFS-W7-21 | No FRZ promotion recorded for the family yet; stays "not global FRZ PASS". |
| EDER-D-0221 | INFO | AFS-W7-21 | No FRZ promotion recorded for the family yet; stays "not global FRZ PASS". |
| EDER-D-0223 | INFO | AFS-W7-21 | No FRZ promotion recorded for the family yet; stays "not global FRZ PASS". |
| EDER-D-0225 | MEDIUM | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0227 | INFO | AFS-W7-04 | FRZ rows depend on an Operator-signed record that is not yet tracked. |
| EDER-D-0231 | LOW | AFS-W7-04 | FRZ rows depend on an Operator-signed record that is not yet tracked. |
| EDER-D-0239 | INFO | AFS-W7-20 | FRZ-TYP-01/03 OPEN, promotion by Operator after T-B7-PROMOTE-TYP. |
| EDER-D-0241 | INFO | AFS-W7-04 | Qualification label scoping depends on EDER-D-0728 Operator record. |
| EDER-D-0246 | LOW | AFS-W7-04 | SCHED-01 record still READY FOR AUDIT without acceptance. |
| EDER-D-0249 | LOW | AFS-W7-04 | Section 3 rows for HARNESS-W4-R1 chain not verified. |
| EDER-D-0253 | MEDIUM | AFS-W7-04 | Limitations and HIGH finding F-P8-01 need individual Operator disposition. |
| EDER-D-0254 | MEDIUM | AFS-W7-04 | Limitations and HIGH finding F-P8-01 need individual Operator disposition. |
| EDER-D-0268 | MEDIUM | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0269 | MEDIUM | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0270 | MEDIUM | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0271 | INFO | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0273 | LOW | AFS-W7-04 | PROD-Q P0/P2/P3 closure records are Operator-accepted (scoped) without an independent exact-SHA audit. |
| EDER-D-0274 | HIGH | AFS-W7-17 | POSIX PGID ownership test is skipped on Windows; proof only on a POSIX host (CI). |
| EDER-D-0275 | HIGH | AFS-W7-17 | HIGH: Windows descendant termination after parent exit is not proven (no job-object mechanism; test skipped, STOP - ARCHITECTURE DECISION REQUIRED); product code froze... |
| EDER-D-0277 | LOW | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0278 | HIGH | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0279 | LOW | AFS-W7-04 | PROD-Q P0/P2/P3 closure records are Operator-accepted (scoped) without an independent exact-SHA audit. |
| EDER-D-0281 | LOW | AFS-W7-04 | PROD-Q P0/P2/P3 closure records are Operator-accepted (scoped) without an independent exact-SHA audit. |
| EDER-D-0282 | HIGH | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0284 | LOW | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0286 | LOW | AFS-W7-04 | PROD-Q P0/P2/P3 closure records are Operator-accepted (scoped) without an independent exact-SHA audit. |
| EDER-D-0287 | HIGH | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0288 | LOW | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0289 | HIGH | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0290 | MEDIUM | AFS-W7-15 | Path B live production slice (X-1) is not provable offline; PROD-Q live parts stay open. |
| EDER-D-0293 | LOW | AFS-W7-15 | Live or HTTP-level qualification (X-1) outside offline scope. |
| EDER-D-0296 | HIGH | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0297 | MEDIUM | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0298 | INFO | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0309 | MEDIUM | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0310 | LOW | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0311 | INFO | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0318 | LOW | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0319 | LOW | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0322 | LOW | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0325 | HIGH | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0326 | INFO | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0327 | MEDIUM | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0328 | MEDIUM | AFS-W7-15 | Path B live production slice (X-1) is not provable offline; PROD-Q live parts stay open. |
| EDER-D-0334 | INFO | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0342 | MEDIUM | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0346 | MEDIUM | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0349 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0356 | LOW | AFS-W7-02 | No monolithic pytest/CI artifact exists; FULL run is the certifying run. |
| EDER-D-0358 | INFO | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0359 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0361 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0362 | MEDIUM | AFS-W7-15 | Live or HTTP-level qualification (X-1) outside offline scope. |
| EDER-D-0363 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0365 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0366 | HIGH | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0367 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0368 | INFO | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0371 | HIGH | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0372 | LOW | AFS-W7-15 | Live or HTTP-level qualification (X-1) outside offline scope. |
| EDER-D-0378 | INFO | AFS-W7-10 | Closure records stay READY FOR (INDEPENDENT) AUDIT or carry stated debt; no independent audit record exists at G2. |
| EDER-D-0383 | LOW | AFS-W7-15 | Live or HTTP-level qualification (X-1) outside offline scope. |
| EDER-D-0384 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0385 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0387 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0394 | LOW | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0395 | HIGH | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0396 | MEDIUM | AFS-W7-17 | IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority (defined only at applications/_shar... |
| EDER-D-0397 | LOW | AFS-W7-16 | FRZ-REG-01..10 promotion pending Operator (T-B7-PROMOTE-REG). |
| EDER-D-0398 | MEDIUM | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0399 | INFO | AFS-W7-04 | ENT-AUDIT-X is NOT CLOSED per AFS_W6_08 verdict, so Population E coverage is not established. |
| EDER-D-0401 | LOW | AFS-W7-04 | QUAL-X conditional acceptance wording not re-read (RM:581-582 line shift). |
| EDER-D-0410 | LOW | AFS-W7-04 | Replay scoped to a historical head; current-HEAD replay not recorded. |
| EDER-D-0418 | INFO | AFS-W7-15 | Path B live production slice (X-1) is not provable offline; PROD-Q live parts stay open. |
| EDER-D-0419 | INFO | AFS-W7-22 | Scenario-readiness statement not issued (docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:106-108); post-freeze dependency. |
| EDER-D-0427 | INFO | AFS-W7-04 | QUAL-X conditional acceptance wording not re-read (RM:581-582 line shift). |
| EDER-D-0428 | UNRATED | AFS-W7-04 | F-04 host_lifecycle tests need a reviewer run at an exact SHA. |
| EDER-D-0429 | LOW | AFS-W7-04 | Accepted limitations require Operator ruling. |
| EDER-D-0430 | LOW | AFS-W7-04 | Accepted limitations require Operator ruling. |
| EDER-D-0432 | LOW | AFS-W7-15 | R1-SQLITE-ENV-01 GCA SQLite bootstrap failure not reproduced or classified under FRZ-PRD-04. |
| EDER-D-0447 | HIGH | AFS-W7-17 | OD-R4-G-A07-PROD-ACTIVATE still OPEN (production durable recovery). |
| EDER-D-0448 | LOW | AFS-W7-15 | Path B FRZ-PRD rows are OPEN by design (exclusion X-1); OPEN-BP-01 and F-W3-001 not individually evidenced. |
| EDER-D-0452 | LOW | AFS-W7-21 | Closure-bookkeeping rows remain OPEN RESIDUAL READY FOR AUDIT (RM:2144,2147,2151); no signed closure exists and none may be invented. |
| EDER-D-0453 | LOW | AFS-W7-21 | Closure-bookkeeping rows remain OPEN RESIDUAL READY FOR AUDIT (RM:2144,2147,2151); no signed closure exists and none may be invented. |
| EDER-D-0454 | LOW | AFS-W7-21 | Closure-bookkeeping rows remain OPEN RESIDUAL READY FOR AUDIT (RM:2144,2147,2151); no signed closure exists and none may be invented. |
| EDER-D-0463 | LOW | AFS-W7-15 | Path B live production slice (X-1) is not provable offline; PROD-Q live parts stay open. |
| EDER-D-0469 | LOW | AFS-W7-21 | Closure-bookkeeping rows remain OPEN RESIDUAL READY FOR AUDIT (RM:2144,2147,2151); no signed closure exists and none may be invented. |
| EDER-D-0470 | LOW | AFS-W7-11 (was AFS-W5-03) | No QUAL-X-P1 ledger row exists and no note states P1 is subsumed by the QUAL-X closure row; RM:2268 still says "Next mandatory child: QUAL-X-P1" (historical publicatio... |
| EDER-D-0477 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0478 | LOW | AFS-W7-05 | Audited SHA is not named separately from implementation fix commit 6fa75172; RM:2044 names only 6fa75172. |
| EDER-D-0479 | MEDIUM | AFS-W7-09 | LLM adapter surface changed after closure and is not re-accepted at its current surface. |
| EDER-D-0481 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0486 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0488 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0491 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0492 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0494 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0495 | MEDIUM | AFS-W7-05 (was AFS-W6-07) | RAG surface changed after closure of EBH-2G and is not requalified. |
| EDER-D-0496 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0498 | MEDIUM | AFS-W7-05 (was AFS-W6-07) | Memory control plane changed after closure of EBH-2H and is not requalified. |
| EDER-D-0499 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0500 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0501 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0504 | MEDIUM | AFS-W7-11 (was AFS-W5-03) | HARNESS-W4 roadmap row still reads "independent exact-SHA audit accepted" (RM:460) while the parent record is READY FOR AUDIT. |
| EDER-D-0507 | MEDIUM | AFS-W7-17 | Cancellation/permit surface substantially changed after closure; row is INGESTED and untriaged. |
| EDER-D-0508 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0510 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0511 | LOW | AFS-W7-04 | Child records not re-read in the child batches (reading limit). |
| EDER-D-0513 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0520 | LOW | AFS-W6-13 (was AFS-W6-04) | Parent replay not shown current at an exact SHA. |
| EDER-D-0522 | LOW | AFS-W7-11 (was AFS-W5-03) | EBH-4 row RM:483 still reads "independently accepted" without a preserved acceptance artefact (historical wording qualified at RM:396). |
| EDER-D-0525 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0526 | LOW | AFS-W7-05 | Claimed counts or results are session or gitignored evidence only; reproduction at an exact SHA with a committed log is pending. |
| EDER-D-0527 | MEDIUM | AFS-W7-05 | Claimed counts or results are session or gitignored evidence only; reproduction at an exact SHA with a committed log is pending. |
| EDER-D-0529 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0531 | LOW | AFS-W7-05 | Claimed counts or results are session or gitignored evidence only; reproduction at an exact SHA with a committed log is pending. |
| EDER-D-0533 | LOW | AFS-W7-11 (was AFS-W5-03) | SCHED-01 ledger row does not cite the existing ECS-S4-01 independent audit; no-stamp wording stands. |
| EDER-D-0534 | LOW | AFS-W6-13 (was AFS-W6-06) | SCHED-Q1..Q15 replay counts are session evidence only. |
| EDER-D-0536 | LOW | AFS-W7-02 | Pass counts and replay results are E1/E2 (logs in gitignored .tmp); no E3 hashed CI run. |
| EDER-D-0537 | LOW | AFS-W7-05 | Claimed counts or results are session or gitignored evidence only; reproduction at an exact SHA with a committed log is pending. |
| EDER-D-0538 | MEDIUM | AFS-W7-06 | FINAL production-delta gate covers only 940e6219..5ccb72fc, not later production changes. |
| EDER-D-0539 | MEDIUM | AFS-W7-06 | Tenant closed-world test does not cover the TASK memory namespace. |
| EDER-D-0540 | MEDIUM | AFS-W7-05 (was AFS-W5-01) | Carrier inventory re-pinned 800->831 by the implementer; whole delta not re-verified by a non-implementer. |
| EDER-D-0541 | LOW | AFS-W7-11 (was AFS-W5-03) | Who verified TENANT-X and the independence disclaimer are not stated in the ledger row and verdict records. |
| EDER-D-0543 | LOW | AFS-W7-04 | Sampled descendants not individually re-read. |
| EDER-D-0544 | LOW | AFS-W6-13 (was AFS-W6-06) | B6 replay log not present; no test re-executed. |
| EDER-D-0545 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0546 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0548 | MEDIUM | AFS-W6-13 (was AFS-W6-03) | Independent exact-SHA re-audit of TOOL-LIFE-X is not recorded; the CONDITIONAL/STOP audit stands. |
| EDER-D-0549 | MEDIUM | AFS-W6-13 (was AFS-W6-03) | Acceptance rests on external review with no repository artefact (F-03). |
| EDER-D-0550 | LOW | AFS-W6-13 (was AFS-W6-03) | F8 67/67 is historical and not re-run at the freeze pin. |
| EDER-D-0551 | INFO | AFS-W6-13 (was AFS-W6-03) | Label INDEPENDENTLY ACCEPTED for TOOL-LIFE-X may be cited as current-HEAD proof until the re-audit closes. |
| EDER-D-0552 | LOW | AFS-W7-11 (was AFS-W5-03) | Stale READY FOR INDEPENDENT PUBLICATION AUDIT text remains in the TOOL-LIFE-X roadmap rows. |
| EDER-D-0553 | MEDIUM | AFS-W6-13 (was AFS-W6-03) | No independent Protocol 03 audit of DIST-SCALE-X was run (DS-4 audit authorised, not performed). |
| EDER-D-0554 | MEDIUM | AFS-W7-17 | WL-7 14400 s soak NOT PROVEN; the 3600 s substitute is used for exit criterion 11. |
| EDER-D-0555 | LOW | AFS-W6-13 (was AFS-W6-03) | Capacity and failure envelopes are ENVELOPE_ONLY; audit at the scoped ceiling not yet recorded. |
| EDER-D-0556 | LOW | AFS-W6-13 (was AFS-W6-03) | DIST-SCALE-X independence rests on the unsupported TOOL-LIFE-X acceptance. |
| EDER-D-0557 | MEDIUM | AFS-W6-13 (was AFS-W6-06) | 269 intergrax/ files changed since the execution SHA; surface not requalified. |
| EDER-D-0558 | LOW | AFS-W7-05 | No tracked independent audit or run record for the stage; the claim rests on the roadmap ledger, which RM:398 already qualifies as "qualified CLOSED, no independence i... |
| EDER-D-0563 | LOW | AFS-W6-13 (was AFS-W6-04) | Replay is point-in-time (2026-10-30) while closure text says current-HEAD. |
| EDER-D-0564 | LOW | AFS-W6-13 (was AFS-W6-04) | Replay logs and audit zip are absent from the repository (hash only). |
| EDER-D-0565 | LOW | AFS-W7-17 | Global NPSC-4.2 allowlist FAIL retained and excluded from scope (RM:664). |
| EDER-D-0566 | LOW | AFS-W6-13 (was AFS-W6-04) | Evidence reproducibility depends on gitignored artefacts. |
| EDER-D-0572 | MEDIUM | AFS-W6-13 (was AFS-W6-06) | MCP-SERVER-X certified surface (P7 pin) superseded by MCP-RC/T-IGX-038-A and PDC-X changes. |
| EDER-D-0575 | MEDIUM | AFS-W7-04 | Two CRITICAL (F-MCP-P6-GOV-001/003) and one HIGH (F-P8-01) governance findings carried, recorded not waived. |
| EDER-D-0585 | LOW | AFS-W7-15 (was AFS-W5-04) | FRZ-PRD-01 link not examined by the assessor. |
| EDER-D-0593 | LOW | AFS-W7-02 | Audit logs are uncommitted local scratch. |
| EDER-D-0594 | LOW | AFS-W7-02 | Full regression and L1-L3 not run in the audit; only 41 passed. |
| EDER-D-0646 | HIGH | AFS-W7-06 | Five surfaces without end-to-end tenant proof; severity unchanged. |
| EDER-D-0736 | LOW | AFS-W7-17 | Security qualification tests unlisted; LOW. |
| EDER-D-0740 | LOW | AFS-W7-05 | Roadmap row does not cite the independent re-run; LOW. |
| EDER-D-0751 | LOW | AFS-W7-04 | Counters re-pinned without a published value record; LOW. |
| EDER-D-0757 | INFO | AFS-W7-05 | Acceptance not carried to the final tree; INFO. |
| EDER-D-0769 | MEDIUM | AFS-W7-05 | Closure text unreconciled with current gate run; severity unchanged. |
| EDER-F-0007 | HIGH | AFS-W8-01 (was AFS-W4-02) | Claim not verified at G2; claim depends on a W4-02 owned doc/inventory change; not verifiable at G2 |
| EDER-F-0008 | MEDIUM | AFS-W6-11 (was AFS-W5-06) | Claim not verified at G2; F10 matrix re-render is owned by W5-06 |
| EDER-F-0015 | INFO | AFS-W7-04 | 97 ledger-only stage IDs without section 3 rows; INFO. |
| EDER-F-0016 | LOW | AFS-W7-21 (was AFS-W5-04) | Claim not verified at G2; checklist/doc consistency owned by the checklist A/B split; not verifiable at G2 |
| EDER-F-0023 | LOW | AFS-W6-13 (was AFS-W6-08) | Claim not verified at G2; HIST-85 re-judging / ENT-AUDIT run needed; evidence untracked or not committed; not verifiable at G2 |
| EDER-F-0024 | INFO | AFS-W7-15 | FRZ-PRD rows OPEN with PROD-Q as sole closing stage; INFO. |
| EDER-F-0026 | MEDIUM | AFS-W7-04 | Gate wording can be read as demanding evidence DIST-SCALE-X declares absent; documentary. |
| EDER-F-0034 | BLOCKER | AFS-W7-22 | ARCH-FREEZE entry could be argued on CONDITIONAL or narrowed evidence; mitigated because AFS-W7-22 re-verifies and no entry is authorized now. Severity unchanged. |
| EDER-F-0043 | INFO | AFS-W7-05 | Historical; INFO. |
| EDER-F-0045 | MEDIUM | AFS-W7-11 (was AFS-W5-03) | independence claim for wave-1 G6 audit lacks a preserved report |
| EDER-F-0049 | MEDIUM | AFS-W7-05 (was AFS-W6-05) | Claim not verified at G2; STATE-X/TRACE-X requalification needs an M3 replay; no committed evidence at G2 |
| EDER-F-0052 | MEDIUM | AFS-W7-04 | Contradictory PROD-Q status text may remain in secondary documents; no product effect. |
| EDER-F-0054 | MEDIUM | AFS-W6-13 (was AFS-W6-08) | Claim not verified at G2; HIST-85 re-judging / ENT-AUDIT run needed; evidence untracked or not committed; not verifiable at G2 |
| EDER-F-0058 | MEDIUM | AFS-W7-05 | independent auditor identity for EBH-6 acceptance cannot be shown |
| EDER-F-0059 | MEDIUM | AFS-W6-13 (was AFS-W6-08) | Claim not verified at G2; HIST-85 re-judging / ENT-AUDIT run needed; evidence untracked or not committed; not verifiable at G2 |
| EDER-F-0062 | LOW | AFS-W7-04 | open historical decision rows remain without a disposition |
| EDER-F-0065 | MEDIUM | AFS-W7-04 | historical delegation record reads as a pending pause |
| EDER-F-0066 | MEDIUM | AFS-W8-06 | No live required-check enforcement on main until promotion trial; admin merge can bypass. Severity unchanged. |
| EDER-F-0069 | LOW | AFS-W7-04 | unsigned transcription of an Operator decision |
| EDER-F-0071 | MEDIUM | AFS-W7-05 | HARNESS-W4 closure label may imply independence no preserved audit shows; documentary. |
| EDER-F-0072 | MEDIUM | AFS-W7-05 | Claim not verified at G2; historical-PASS requalification / label normalization (EXE/GOV/TRC/STA/REC/CFG/CTL/HRN/CMP/TEN, AUD) not verifiable at G2 |
| EDER-F-0074 | MEDIUM | AFS-W7-05 | status wording differs between records and roadmap |
| EDER-F-0076 | MEDIUM | AFS-W7-05 (was AFS-W6-08) | Claim not verified at G2; HIST-85 re-judging / ENT-AUDIT run needed; evidence untracked or not committed; not verifiable at G2 |
| EDER-F-0078 | MEDIUM | AFS-W6-13 (was AFS-W6-08) | Claim not verified at G2; HIST-85 re-judging / ENT-AUDIT run needed; evidence untracked or not committed; not verifiable at G2 |
| EDER-F-0080 | MEDIUM | AFS-W6-13 (was AFS-W6-08) | Claim not verified at G2; HIST-85 re-judging / ENT-AUDIT run needed; evidence untracked or not committed; not verifiable at G2 |
| EDER-F-0081 | MEDIUM | AFS-W7-05 | non-normalized labels in history |
| EDER-F-0084 | MEDIUM | AFS-W6-13 (was AFS-W6-08) | Claim not verified at G2; HIST-85 re-judging / ENT-AUDIT run needed; evidence untracked or not committed; not verifiable at G2 |
| EDER-F-0086 | LOW | AFS-W7-05 | checklist PASS rows without SHA or evidence pointer |
| EDER-F-0087 | INFO | AFS-W7-04 | Scoped limitations stay visible in freeze claims; INFO. |
| EDER-F-0088 | MEDIUM | AFS-W7-21 (was AFS-W5-04) | Claim not verified at G2; checklist/doc consistency owned by the checklist A/B split; not verifiable at G2 |
| EDER-F-0090 | MEDIUM | AFS-W7-20 | Typing debt remains in Tier-0/1 code; severity unchanged. |
| EDER-F-0092 | HIGH | AFS-W7-06 | Claim not verified at G2; TEN-REVAL not verifiable at G2 |
| EDER-F-0093 | MEDIUM | AFS-W7-06 | Claim not verified at G2; TEN-REVAL not verifiable at G2 |
| EDER-F-0094 | MEDIUM | AFS-W7-05 | Claim not verified at G2; historical-PASS requalification / label normalization (EXE/GOV/TRC/STA/REC/CFG/CTL/HRN/CMP/TEN, AUD) not verifiable at G2 |
| EDER-F-0096 | MEDIUM | AFS-W7-04 | unsigned transcription of an Operator decision |
| EDER-F-0099 | MEDIUM | AFS-W7-05 | Claim not verified at G2; historical-PASS requalification / label normalization (EXE/GOV/TRC/STA/REC/CFG/CTL/HRN/CMP/TEN, AUD) not verifiable at G2 |
| EDER-F-0101 | MEDIUM | AFS-W7-12 | Claim not verified at G2; OBS/REG/REL evidence not committed; not verifiable at G2 |
| EDER-F-0102 | MEDIUM | AFS-W7-19 | SEC architecture rows depend on PROD-Q live evidence only for the live part; severity unchanged. |
| EDER-F-0103 | LOW | AFS-W7-17 | checklist closer incomplete for TOOL-LIFE-X |
| EDER-F-0104 | LOW | AFS-W7-19 | checklist rows without evidence |
| EDER-F-0105 | MEDIUM | AFS-W7-15 | PRD live parts stay OPEN under PROD-Q; severity unchanged. |
| EDER-F-0106 | MEDIUM | AFS-W7-04 | Operator decision still pending |
| EDER-F-0109 | LOW | AFS-W7-05 | EVOL plain-PASS rows lack SHA or audit pointer |
| EDER-F-0110 | MEDIUM | AFS-W7-05 | Claim not verified at G2; historical-PASS requalification / label normalization (EXE/GOV/TRC/STA/REC/CFG/CTL/HRN/CMP/TEN, AUD) not verifiable at G2 |
| EDER-F-0117 | INFO | AFS-W7-04 | Documented domains outside the 24 concerns; no gate depends on the skeleton. |
| EDER-F-0120 | MEDIUM | AFS-W7-08 (was AFS-W5-04) | Claim not verified at G2; checklist/doc consistency owned by the checklist A/B split; not verifiable at G2 |
| EDER-F-0121 | MEDIUM | AFS-W6-11 | EBH-2A..2D independence not shown |
| EDER-F-0122 | MEDIUM | AFS-W7-04 | Decision System claim has no stage owner row until VBN acceptance maps it; severity unchanged. |
| EDER-F-0125 | MEDIUM | AFS-W7-17 | Divergent host LLM routing on the second path until delegation lands; severity unchanged. |
| EDER-F-0128 | MEDIUM | AFS-W7-05 | Claim not verified at G2; historical-PASS requalification / label normalization (EXE/GOV/TRC/STA/REC/CFG/CTL/HRN/CMP/TEN, AUD) not verifiable at G2 |
| EDER-F-0129 | MEDIUM | AFS-W7-17 | Provider selection by switches stays in runtime and applications; severity unchanged. |
| EDER-F-0133 | MEDIUM | AFS-W7-17 | If the claim holds, silent fall-back to ambient SQLite stores in a production run; severity unchanged. |
| EDER-F-0140 | LOW | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0143 | LOW | AFS-W7-17 | retry-budget owner not named |
| EDER-F-0148 | LOW | AFS-W7-04 | low severity open item awaiting owner |
| EDER-F-0149 | MEDIUM | AFS-W7-17 | Direct uvicorn.run entrypoints bypass the hosting lifecycle in demo/lab hosts; severity unchanged. |
| EDER-F-0152 | LOW | AFS-W7-17 | Receipts can be read as provenance proof when they are not; LOW. |
| EDER-F-0155 | LOW | AFS-W7-04 | Operator decision still pending |
| EDER-F-0156 | MEDIUM | AFS-W7-04 | evidence gap waits for a decision |
| EDER-F-0162 | INFO | AFS-W7-04 | Closed stages re-opened silently; INFO. |
| EDER-F-0163 | HIGH | AFS-W7-05 | Roadmap text can disagree with current counter state; severity unchanged. |
| EDER-F-0164 | MEDIUM | AFS-W7-16 | freeze selection catalog placement of the upward-import gate not verified |
| EDER-F-0165 | MEDIUM | AFS-W7-04 | Envelope figures may be quoted as current. |
| EDER-F-0166 | MEDIUM | AFS-W6-13 (was AFS-W6-04) | Claim not verified at G2; replay counters / DUP-X replay needed; not verifiable at G2 |
| EDER-F-0167 | MEDIUM | AFS-W7-06 | Claim not verified at G2; TEN-REVAL not verifiable at G2 |
| EDER-F-0168 | LOW | AFS-W7-05 (was AFS-W6-05) | Claim not verified at G2; STATE-X/TRACE-X requalification needs an M3 replay; no committed evidence at G2 |
| EDER-F-0169 | INFO | AFS-W7-04 | COMPAT-X re-pinned counters not independently re-executed; INFO. |
| EDER-F-0171 | LOW | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0172 | MEDIUM | AFS-W7-05 | Claim not verified at G2; historical-PASS requalification / label normalization (EXE/GOV/TRC/STA/REC/CFG/CTL/HRN/CMP/TEN, AUD) not verifiable at G2 |
| EDER-F-0174 | LOW | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0175 | MEDIUM | AFS-W7-04 | 60 of 225 criteria without an enterprise-audit check; stage gates cover them. |
| EDER-F-0176 | MEDIUM | AFS-W7-05 | Claim not verified at G2; historical-PASS requalification / label normalization (EXE/GOV/TRC/STA/REC/CFG/CTL/HRN/CMP/TEN, AUD) not verifiable at G2 |
| EDER-F-0177 | MEDIUM | AFS-W7-05 | Claim not verified at G2; historical-PASS requalification / label normalization (EXE/GOV/TRC/STA/REC/CFG/CTL/HRN/CMP/TEN, AUD) not verifiable at G2 |
| EDER-F-0178 | MEDIUM | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0182 | MEDIUM | AFS-W7-10 (was AFS-W5-04) | Claim not verified at G2; checklist/doc consistency owned by the checklist A/B split; not verifiable at G2 |
| EDER-F-0186 | MEDIUM | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0187 | MEDIUM | AFS-W7-04 | Gap rows without a criterion can persist silently. |
| EDER-F-0188 | MEDIUM | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0189 | LOW | AFS-W7-04 | Deferred obligations without acknowledged receiver; LOW. |
| EDER-F-0192 | MEDIUM | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0193 | MEDIUM | AFS-W7-17 | Open PDC gap rows without class until re-verdicted; severity unchanged. |
| EDER-F-0194 | MEDIUM | AFS-W7-17 | Deferral chains end without an owner stage; severity unchanged. |
| EDER-F-0195 | LOW | AFS-W7-10 | PDC debt counts not reconciled |
| EDER-F-0197 | MEDIUM | AFS-W7-05 | HIST items without a recorded live owner; severity unchanged. |
| EDER-F-0198 | MEDIUM | AFS-W7-15 | Deferred live parts without a promotion record until the family tasks run. |
| EDER-F-0199 | MEDIUM | AFS-W7-11 (was AFS-W5-03) | TRACE-X closure not signed |
| EDER-F-0206 | MEDIUM | AFS-W7-04 | Class C items stay open inside closed stages; severity unchanged. |
| EDER-F-0207 | MEDIUM | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0208 | INFO | AFS-W8-05 | Admission decisions not yet taken; INFO. |
| EDER-F-0209 | MEDIUM | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0210 | LOW | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0213 | MEDIUM | AFS-W7-10 | unrated rows in debt register |
| EDER-F-0214 | MEDIUM | AFS-W7-10 | snapshot registers not individually closed |
| EDER-F-0215 | MEDIUM | AFS-W7-04 | Obligations ending at closed stages; severity unchanged. |
| EDER-F-0216 | MEDIUM | AFS-W7-17 | skip-register owner not named |
| EDER-F-0219 | MEDIUM | AFS-W7-17 | Mirrored models can drift further; severity unchanged. |
| EDER-F-0220 | MEDIUM | AFS-W7-04 | unsigned transcription of an Operator decision |
| EDER-F-0221 | LOW | AFS-W7-04 | architecture doc misses lifecycle owner row |
| EDER-F-0223 | LOW | AFS-W7-04 | architecture docs miss lifecycle owner |
| EDER-F-0225 | MEDIUM | AFS-W7-04 | AW-7A/7B independence claims not verified at G2 |
| EDER-F-0228 | LOW | AFS-W7-04 | claim not verifiable at G2 |
| EDER-F-0229 | MEDIUM | AFS-W7-04 | unsigned transcription of an Operator decision |
| EDER-F-0233 | MEDIUM | AFS-W7-17 | Artifact lifecycle not enforced in shipped hosts; severity unchanged. |
| EDER-F-0236 | MEDIUM | AFS-W7-17 | Claim not verified at G2; engineering debt default (REL); not verifiable at G2 |
| EDER-F-0237 | MEDIUM | AFS-W7-04 | Feature-local claims can read as platform certification; severity unchanged. |
| EDER-N-0003 | LOW | AFS-W7-17 | A4-007 seams b1 and b2 remain a recorded residual of PT-WB (PR #654); import allowlist not threaded through product callers (T-IGX-051-I RES-1..RES-5). |
| EDER-N-0004 | LOW | AFS-W7-03 | Independent review of the ECAP 2.C executable (AFS-W3G-06) not recorded. |
| EDER-X-0040 | MEDIUM | AFS-W7-17 | no_ci skip markers: counts reproduce from A7/skips.json but per-marker dispositions for the high-surface markers are not recorded. |
| EDER-X-0041 | MEDIUM | AFS-W7-17 | importorskip skip markers: counts reproduce from A7/skips.json but per-marker dispositions for the high-surface markers are not recorded. |
| EDER-X-0042 | MEDIUM | AFS-W7-17 | conditional skip skip markers: counts reproduce from A7/skips.json but per-marker dispositions for the high-surface markers are not recorded. |
| EDER-X-0043 | MEDIUM | AFS-W7-17 | unconditional skip/xfail skip markers: counts reproduce from A7/skips.json but per-marker dispositions for the high-surface markers are not recorded. |
| EDER-X-0044 | MEDIUM | AFS-W7-17 | 558 N/A mentions in 147 files not classified into category rows with evidence; bulk N/A marking forbidden. |
