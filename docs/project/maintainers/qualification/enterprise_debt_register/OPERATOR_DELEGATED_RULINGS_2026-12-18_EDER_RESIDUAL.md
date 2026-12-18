# Operator delegated rulings on the EDER Operator-only residue, 2026-12-18

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-03).

Follows `OPERATOR_DELEGATED_RULINGS_2026-12-15_RESIDUAL.md` as carried by PR #2097 (head `d154bcf7`, not merged at the time of writing). That file lists the 14 PARTIAL rows with the Operator decision each needs (tables "Operator-only residue" and "Re-evaluation under amended AFS-W2-03 (#2094)"). This record answers those 14 rows. It follows the structure and honesty rules of `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/OPERATOR_DELEGATED_RULINGS_2026-12-17_W6.md` (PR #2167, ratified in #2170).

## Delegation

The Operator gave two chat lines, verbatim:

1. 2026-12-17: "wybierz autonomicznie wszystkie rekomendowne opcje" (English gloss: "choose all the recommended options autonomously").
2. 2026-12-18: "Prowadź całą roadmapę w sposób autonomiczny ... bez mojego udziału" (English gloss: "run the whole roadmap autonomously ... without my involvement"; the ellipsis is the Operator's own).

Honest limit: neither line names an EDER row. They delegate the choice of the recommended option; they are not a row-specific acceptance. The rows below were not part of an item-specific question put to the Operator. Each ruling therefore rests on the delegation alone and becomes the Operator's item-specific decision only by the Operator's merge of this PR.

## Ratification

This record is effective on the Operator's merge of this PR (ratification). That merge is the only acceptance claimed. Until then no ruling below is in force.

This record changes no file other than itself. It does not edit `register.jsonl`, `partial_inventory.jsonl` or `severity_rating_log.jsonl`, and it does not touch the branch of PR #2097. The rulings are applied to the register by a follow-up item (named "the follow-up item" below) after this merge and after #2097 is merged or superseded; only that application changes a row.

## Selection rules used

- The option that does not overclaim is chosen. Where in-tree evidence is incomplete the choice is "accept as a scoped, documented limitation" or "plan to a named AFS task", never CLOSED or PASS.
- No Specification acceptance criterion is weakened. AFS-W2-03 allows a PARTIAL row at the final state only when its sole closing evidence is produced by a task that depends on AFS-W6-11 (AFS-W6-11, AFS-W6-13, AFS-W7-04, AFS-W7-17) and the row carries a closure condition bound to that task (Specification, AFS-W2-03 "Acceptance"). Where a row's closure needs evidence (AFS-W6-13 10/10 CLOSED, AFS-W7-04 7/7 verdicts, AFS-W7-17 audit, AFS-W6-11 pin replay), a limitation is not accepted in its place; the row stays bound to that task.
- No `EXCEPTION_ACCEPTED` disposition is issued by this record. AFS-W2-03 admits FIXED, ACCEPTED-RESIDUAL with qualification, and N/A WITH EVIDENCE (Specification line 219), and N7 needs residual qualification accepted. Where the only honest closure is a limitation, the row is bound to one of AFS-W6-11, W6-13, W7-04, W7-17 with a closure condition that demands either the closing evidence or an ACCEPTED-RESIDUAL disposition backed by a residual qualification record produced in that task. This record produces no such qualification record and claims none.
- State of the tree: development at `3197a522fe`. AFS-W4-02, AFS-W5-04 and AFS-W6-03..09 are done; AFS-W6-11 and AFS-W6-13 are not (preconditions only, `arch_freeze_program/w6_audits/AFS_W6_11_PRECONDITIONS.md`). G2 is `bcb445293091656b47c22d6589b23398c0c23666`.

## Summary

| Row | Option chosen | PARTIAL marker |
|---|---|---|
| EDER-D-0023 | Plan to AFS-W7-17; closes by evidence or ACCEPTED-RESIDUAL with qualification (no exception) | stays until AFS-W7-17 |
| EDER-D-0024 | Follows D-0023 | stays until D-0023 closes |
| EDER-D-0177 | Severity HIGH; stays bound to AFS-W7-04 | stays until AFS-W7-04 |
| EDER-D-0393 | Severity LOW; stays bound to AFS-W7-17 | stays until AFS-W7-17 |
| EDER-D-0344 | OD-D03-A-02/06/07 only: record live-only; plan to AFS-W7-17 | stays until AFS-W7-17 |
| EDER-D-0364 | Plan to AFS-W7-17; D03-A ruling not signed (no exception) | stays until AFS-W7-17 |
| EDER-D-0264 | Await exact-SHA evidence, bound to AFS-W6-13 (no limitation accepted) | stays until AFS-W6-13 |
| EDER-D-0460 | Keep X-1 live exclusion; bind to AFS-W7-17 (no exception) | stays until AFS-W7-17 |
| EDER-D-0473 | Evidence chain exists; stale status text accepted as documentation limitation | cleared on an independent reviewer receipt |
| EDER-D-0567 | No ruling needed; clears when AFS-W6-11 passes (not evidenced) | stays until AFS-W6-11 |
| EDER-D-0573 | No ruling needed; NOT evidenced as cleared now; agent task named | stays until the named evidence |
| EDER-D-0576 | Supply the complete run, by a named agent task (no limitation accepted) | stays until the run is committed |
| EDER-D-0578 | No ruling needed; evidenced now | cleared on application |
| EDER-D-0595 | Await exact-SHA evidence, bound to AFS-W6-13 (no limitation accepted) | stays until AFS-W6-13 |

"Cleared on application" means: cleared by the follow-up item that applies this record to the register after the Operator's merge; it is used only for D-0578. Nothing is cleared by this file.

## Rulings

### EDER-D-0023 (DG-001 remaining B0-B5 surface)

- Decision needed (quoted): "Choose accept the remaining B0-B5 surface as a scoped exception, or plan it to an AFS task".
- Option chosen: plan to a named task: AFS-W7-17 (not an exception, not a new task).
- Basis:
  - DG-001 is PARTIALLY ADDRESSED. Sub-slices DG-001A, B (B6/B7 only), C, D are CLOSED / QUALIFIED; B0-B5 is Open (`docs/project/maintainers/qualification/DIAGNOSTIC_GAP_LEDGER.md:59`, `:61`; `docs/project/maintainers/qualification/DG_001_REMAINING_PRE_EXECUTION_SURFACES_PRIORITIZATION.md:31`).
  - The surface is a failure before the diagnostic prerequisites exist; operator visibility today is stderr and process exit only; priority is "4 - prerequisite gaps"; the prioritization names "accept observability-only for pre-B5 (documented)" as an alternative to a fix (same file, `:44`).
  - A fix needs product code (guarded bootstrap segments), and `intergrax/`, `agents/` and `applications/` are frozen at G2. No AFS task in the Specification owns a DG-001 code fix; planning one would invent a task and edit the frozen tree.
- Consequence: no exception disposition and no "cleared on application". The row stays PARTIAL. Bound to AFS-W7-17 (REL family; FRZ-REL rows carry CTRL-X and PROD-Q, Specification Appendix, task table line 1203). Scope fit is a judgement of this record: if the AFS-W7-17 auditor finds the row out of its scope, the row is rebound to another of AFS-W6-11, W6-13, W7-04, W7-17 by a record, never cleared. Authored closure condition (replaces the register's): "Closes when the AFS-W7-17 evidence either shows B0-B5 pre-execution failures as a typed diagnostic (committed test at an exact SHA with log or JUnit), or carries an ACCEPTED-RESIDUAL disposition for B0-B5 backed by a residual qualification record produced in AFS-W7-17 and accepted independently. A scoped exception without that record does not close it." This is the AFS-W2-03 "named task that depends on AFS-W6-11" route (Specification line 223); final PARTIAL = 0 is verified at AFS-W7-10.
- Residual limitation (stated plainly): B0-B5 failures are NOT visible in Central Diagnostics. The operator sees only stderr and the exit code. The ledger status stays "PARTIALLY ADDRESSED". This record does not close DG-001, claims no qualification of B0-B5 and does not change the ledger (`DG_001_REMAINING_PRE_EXECUTION_SURFACES_PRIORITIZATION.md:260` non-claim stands).

### EDER-D-0024 (DG-001 Status row, superseded)

- Decision needed (quoted): "Follows D-0023; decide it there, then the marker is cleared".
- Option chosen: follows D-0023 (bound to AFS-W7-17); no separate ruling.
- Basis: the row is `SUPERSEDED` by EDER-D-0023 and the debt stays on the survivor (register row `closure_evidence`, #2097 head). Its closure condition ("the closure condition of EDER-D-0023 is met") is not met; the debt is carried by the D-0023 exception.
- Consequence: stays PARTIAL, SUPERSEDED by D-0023 and bound to the same task and closure condition (AFS-W7-17). It is not cleared on application; it clears when D-0023 closes.
- Residual limitation: the DG-001 Status row of the ledger is not closed (`DIAGNOSTIC_GAP_LEDGER.md:59`); the row stays bound with D-0023.

### EDER-D-0177 (gap-register blockers; severity)

- Decision needed (quoted): "Rate the severity".
- Option chosen: severity HIGH (the P85 proposal). Not BLOCKER, not LOW.
- Basis (rubric, `SEVERITY_RATING_RUBRIC.md` section 2: HIGH leaves a mandatory control, replay among them, "unenforced or unproven on a supported production path"):
  - Of the three cited findings, FIND-FORMAL-B6 and FIND-ACCEPTED-BASELINE are superseded by later records (`docs/project/maintainers/qualification/ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:5`, `:67`, `:68`); accepted baseline 38db01540 exists per `arch_freeze_program/AFS_W5_11_BASELINE_ARCHIVE_RECORD.md`.
  - FIND-VBN-PARTIAL is rated BLOCKER by the gap register and stays so until VBN 2.1-2.7 are independently accepted at the freeze SHA (`ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:24`, `:66`). The W5-10 dossier states it is "NOT independently accepted" and that AFS-W7-04 is the only step that can give the seven verdicts (`arch_freeze_program/AFS_W5_10_VBN_DOSSIER_FINAL.md:5`).
  - So the replay control FRZ-RPL-01..04 is unproven, not shown broken: HIGH, not BLOCKER (no data loss or bypass is shown). The BLOCKER label in the gap register is a gate label (what blocks freeze), not a consequence rating; it is not changed here.
  - The LOW draft is rejected: an unproven replay control is not "maintainability or evidence completeness" while the gap register keeps freeze blocked on it.
- Consequence: the follow-up item writes severity HIGH, `severity_source: OWNER_RATED`, with a log line in `severity_rating_log.jsonl`. The rubric (section 5) requires Operator confirmation of every HIGH; the Operator's merge is that confirmation. The row stays PARTIAL, bound to AFS-W7-04 (7/7 PASS for VBN 2.1-2.7 plus the SQLite annex at M3), as the existing closure condition says.
- Residual limitation: the replay evidence is not independently accepted; HIGH stands until AFS-W7-04. No limitation is accepted in place of AFS-W7-04.

### EDER-D-0393 (stable CREATE invocation identity; severity)

- Decision needed (quoted): "Rate the severity".
- Option chosen: severity LOW (the P85 proposal).
- Basis:
  - The roadmap decision row still reads "NOT IMPLEMENTED/QUALIFIED" (`docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2243`).
  - A scoped qualification exists: 23 passed, 31 deselected, 0 failed (`docs/project/maintainers/qualification/PROD_Q_R1_R7_Q_STABLE_CREATE_IDENTITY_SCOPED_QUALIFICATION_EVIDENCE.md:42`). The original rater found the claim no longer matches current code (`severity_rating_log.jsonl`, EDER-D-0393 line, #2097 head).
  - What is missing is the independent audit and a roadmap decision row: evidence completeness (rubric LOW). No supported behaviour is shown at risk.
- Consequence: severity LOW with a log line on application. The row stays PARTIAL, bound to AFS-W7-17 (independent audit PASS of the stable CREATE identity at M3).
- Residual limitation: the 23-passed run is the implementer's scoped run, not an independent audit, and it is not a PASS of the decision row. The LOW rating is reconsidered if the audit fails.

### EDER-D-0344 (OD-D03-A-02..10 not fully ratified)

- Decision needed (quoted): "Ratify OD-D03-A-02/06/07 or record them live-only".
- Option chosen: record OD-D03-A-02, 06 and 07 as live-only (not ratified); no ratification is made; plan the closure to AFS-W7-17.
- Basis:
  - These decisions select and size cloud infrastructure: service pair (02), production retention duration (06), prices, capacity and achieved SLO (07). The ratification record states that no service selection or infrastructure authorization exists and 02-10 "remain OPEN" (`docs/project/maintainers/qualification/PROD_Q_R1_R7_Q_D03_A_ELCR_IIRW_MECHANISM_CLASS_OPERATOR_RATIFICATION.md:20`).
  - Cloud execution is unauthorized (`PROD_Q_R1_R7_Q_D03_A_CONDITIONAL_INFRASTRUCTURE_DIRECTION_OPERATOR_DECISION.md:22`); 06 and 07 stay unresolved (roadmap `:2234`; same decision record `:152`). The environment freeze forbids new vendors and production configuration, so ratifying them is not available.
  - The live part is outside the architecture freeze (Specification X-1 family; PROD-Q live slice).
- Correction found while checking: the register's closure condition says 03/04/05 are "accepted policy" and 08 "direction". The direction record says "OD-D03-A-03 through OD-D03-A-08 are not ratified" (`PROD_Q_R1_R7_Q_D03_A_CONDITIONAL_INFRASTRUCTURE_DIRECTION_OPERATOR_DECISION.md:46`), and the roadmap class row says 02..10 are "not fully ratified" (`:2238`). This record therefore does NOT confirm 03/04/05/08 as accepted; it rules on OD-D03-A-02, 06 and 07 only and makes no statement on the other decisions. The follow-up item corrects the closure-condition wording.
- Consequence: no exception disposition and no "cleared on application". The row stays PARTIAL. Bound to AFS-W7-17 (REL family; FRZ-REL rows carry CTRL-X and PROD-Q, Specification Appendix, task table line 1203). Scope fit is a judgement of this record: if the AFS-W7-17 auditor finds the row out of its scope, the row is rebound to another of AFS-W6-11, W6-13, W7-04, W7-17 by a record, never cleared. The ruling is narrowed to OD-D03-A-02, 06 and 07 only: they are recorded live-only (not ratified); OD-D03-A-03/04/05/08/09/10 are NOT ruled here. Authored closure condition (replaces the register's): "Closes when the AFS-W7-17 evidence records OD-D03-A-02, 06 and 07 either ratified by the Operator or as an ACCEPTED-RESIDUAL live-only disposition backed by a residual qualification record produced in AFS-W7-17, and a non-author reviewer confirms that the OD-01 class row and the parent row agree and that the status of 03/04/05/08 in the register matches the direction record." This is the AFS-W2-03 "named task that depends on AFS-W6-11" route (Specification line 223); final PARTIAL = 0 is verified at AFS-W7-10.
- Residual limitation: no cloud backend is qualified or selected for production; D03-B and D03-C stay BLOCKED (roadmap `:2234`).

### EDER-D-0364 (legacy CREATE admission; HIGH)

- Decision needed (quoted): "Sign the D03-A ruling and name an AFS task, or issue an EXCEPTION".
- Option chosen: plan the closure to AFS-W7-17; no exception is issued, the D03-A ruling is NOT signed and no new AFS task is created.
- Basis:
  - The decision is "IMPLEMENTATION BLOCKED ON EXISTING TRUSTED HISTORY-EVIDENCE INVENTORY" with "STOP if sanctioned proof unavailable" (roadmap `:2241`). The inventory script covers PIS only (`scripts/qualification/pis_create_provenance_inventory.py`).
  - Signing the D03-A ruling is a cloud, vendor and production-configuration decision (see D-0344): reserved, and not available under the environment freeze.
  - Extending the inventory and the CREATE gate is product code; the product tree is frozen at G2 and no Specification task owns it (searched: no match for the decision in the Specification task list).
  - The decision itself is fail-closed: "deny unknown legacy history, no heuristic correlation or second gate" (roadmap `:2241`; decision record `PROD_Q_R1_R7_Q_LEGACY_CREATE_ADMISSION_COMPATIBILITY_DECISION_01.md`). Deny-by-default is the compensating control inside the freeze scope; it is a design statement, not qualification evidence.
- Severity: the HIGH stays (rubric HIGH: a mandatory admission control not implemented on a path that would be supported). The Operator's merge confirms the HIGH (rubric section 5).
- Consequence: no exception disposition and no "cleared on application". The row stays PARTIAL. Bound to AFS-W7-17 (REL family; FRZ-REL rows carry CTRL-X and PROD-Q, Specification Appendix, task table line 1203). Scope fit is a judgement of this record: if the AFS-W7-17 auditor finds the row out of its scope, the row is rebound to another of AFS-W6-11, W6-13, W7-04, W7-17 by a record, never cleared. The D03-A ruling is not signed and no new AFS task is named. Authored closure condition (replaces the register's): "Closes when the AFS-W7-17 evidence either shows the trusted history-evidence inventory extended beyond PIS-only with the CREATE gate using it (tracked record audited independently), or carries an ACCEPTED-RESIDUAL disposition for legacy-history CREATE admission backed by a residual qualification record produced in AFS-W7-17 and accepted independently. A scoped exception without that record does not close it." This is the AFS-W2-03 "named task that depends on AFS-W6-11" route (Specification line 223); final PARTIAL = 0 is verified at AFS-W7-10.
- Residual limitation: legacy CREATE history compatibility is NOT implemented and NOT qualified; legacy history is refused, not admitted. No independent audit and no residual qualification record exists yet; this record supplies none. The row stays HIGH and PARTIAL until the AFS-W7-17 closure condition is met.

### EDER-D-0264 (pre-ENT predecessors, exact blockers)

- Decision needed (quoted): "Close with exact-SHA evidence or accept as a limitation".
- Option chosen: close with exact-SHA evidence, bound to AFS-W6-13. No limitation is accepted.
- Basis: AFS-W6-13 acceptance is "10/10 CLOSED" with RM@499 independence (Specification AFS-W6-13, lines 1094-1101), and SKILL-X is one of the ten; a limitation acceptance cannot satisfy it. G-SKILL stays an EXACT_BLOCKER in the pre-ENT matrix (`docs/project/maintainers/qualification/pre_ent_enterprise_certification/PRE_ENT_ENTERPRISE_CERTIFICATION_FINAL_MATRIX.md:47`). The roadmap says "Publication of AUD-SKILLX alone is not independent exact-SHA evidence" (roadmap `:426`). The F10 normative matrix still renders `B6-F10 BLOCKED / EXACT MISSING OBLIGATIONS` (`arch_freeze_program/w6_audits/AFS_W6_11_PRECONDITIONS.md:19`, `:21`); the F10 and HIST04 blockers are therefore not evidenced as closed.
- Consequence: the row stays PARTIAL, bound to AFS-W6-13 (G-SKILL, F10/T-IGX-034-F, OD-HIST04-A/B/C, T-IGX-034-C/D/G CLOSED with independent exact-SHA evidence at M3), as authored. Final PARTIAL = 0 for it is verified at AFS-W7-10.
- Residual limitation: until AFS-W6-13, G-SKILL is an open exact blocker and F10 is BLOCKED; a possible failure of AFS-W6-11 on F10 is outside this record.

### EDER-D-0460 (PROD-Q-P1 open, no own row)

- Decision needed (quoted): "Accept the live scope or await the live record".
- Option chosen: keep the live scope as the Specification's own X-1 exclusion and bind the row to AFS-W7-17; no exception is issued. No live record can be produced inside the environment freeze, so the closure is N/A-with-evidence or ACCEPTED-RESIDUAL with qualification.
- Basis:
  - Specification X-1: the live parts of FRZ-PRD-01, -02, -03, -08 and FRZ-SEC-04 "stay OPEN under PROD-Q" (Specification line 60; DP-34, DP-35, OD-AF-18). PROD-Q-P1 is the live-provider slice and is OPEN/BLOCKED (roadmap `:330`, `:578`).
  - AFS-W5-04 is done (commit `4adf0d39e8`): the checklist is split into architecture and live parts and X-1 and X-2 are recorded (`arch_freeze_program/continuation/W5_04_PT_D10_HUNK_RECORD.md`; reviewed in `arch_freeze_program/AFS_W5_05_DOC_AUDIT_VERDICT.md:39`). The same verdict says W5-04 "only edited text; every A part stays OPEN" (`:51`), so W5-04 is not claimed as closing anything.
  - The architecture-scoped PROD-Q result is the independent W6-06 verdict: PROD-Q architecture scope (P0, Path B excluded) PASS, 133 passed, 2 skipped (`arch_freeze_program/w6_audits/AFS_W6_06_INDEPENDENT_VERDICT.md:11`, `:47`).
- Consequence: no exception disposition and no "cleared on application". The row stays PARTIAL. Bound to AFS-W7-17 (REL family; FRZ-REL rows carry CTRL-X and PROD-Q, Specification Appendix, task table line 1203). Scope fit is a judgement of this record: if the AFS-W7-17 auditor finds the row out of its scope, the row is rebound to another of AFS-W6-11, W6-13, W7-04, W7-17 by a record, never cleared. The live scope stays the Specification's X-1 exclusion. Authored closure condition (replaces the register's): "Closes when the AFS-W7-17 evidence records PROD-Q-P1 (roadmap row 578) as CLOSED or N/A with evidence, or as an ACCEPTED-RESIDUAL live-only disposition under X-1 backed by a residual qualification record produced in AFS-W7-17 and accepted independently." This is the AFS-W2-03 "named task that depends on AFS-W6-11" route (Specification line 223); final PARTIAL = 0 is verified at AFS-W7-10.
- Residual limitation: no live provider or external-sandbox qualification exists. The platform is not qualified for production use of the affected integrations (roadmap `:578`: "mandatory before production use").

### EDER-D-0473 (AW-7C status text)

- Decision needed (quoted): "Assign an AFS task or accept the remainder".
- Option chosen: accept the remainder as a documentation limitation, and name an independent reviewer receipt as the clearing evidence. No new AFS task.
- Basis:
  - The AW-7C chain rows are CLOSED, with final parent certificate `2fab207f3e850f1b339523587a19906ea1e9b292` (roadmap `:2101`-`:2105`), and the ancestor check `git merge-base --is-ancestor 2fab207f HEAD` is true (run at `3197a522fe`).
  - The AW-7C document carries a status-owner note at its line 3 that makes the roadmap the status owner and says its `READY FOR AUDIT` text is superseded (`docs/project/maintainers/qualification/AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md:3`). The remainder is stale historical status text in that document, impact NONE.
  - The P85 note that proposed this closure is not independent (the register editor wrote it), so it is not accepted as closure.
- Consequence: the follow-up item records the remainder as an accepted documentation limitation (the roadmap row is the status owner). The PARTIAL marker clears only on a named independent reviewer receipt (review-run result with SHA, from a session that did not edit the register) confirming roadmap `:2101`-`:2105` and the document line 3. If the receipt disagrees the row stays.
- Residual limitation: no `READY FOR AUDIT` line in the document is rewritten; readers must follow the status-owner note.

### EDER-D-0567 (pin replay)

- Decision needed (quoted): "None until AFS-W6-11 passes; then clear".
- Option chosen: no ruling needed. Not evidenced; does not clear now.
- Basis: AFS-W6-11 is not done (only preconditions: DF-035 and DF-036, `arch_freeze_program/w6_audits/AFS_W6_11_PRECONDITIONS.md`). The manifest is re-pinned to G2 with `last_replay.status` PENDING and no result claimed (`docs/project/maintainers/qualification/ebh_7_p03_independent_replay/MANIFEST.json:23`, `:25`). The preconditions record F10 as BLOCKED (`AFS_W6_11_PRECONDITIONS.md:19`), so the W6-11 outcome is open.
- Consequence: stays PARTIAL, bound to AFS-W6-11 (final pin replay passes and MANIFEST TEST_EXECUTION_SHA equals the replayed pin). No change.
- Residual limitation: no replay result exists at G2.

### EDER-D-0573 (R-P8-01 re-verification)

- Decision needed (quoted): "None until AFS-W6-06 is done; then clear".
- Option chosen: no ruling needed. AFS-W6-06 is done, but the row does NOT clear now; a named agent task supplies the missing piece.
- Basis:
  - C5 and C8 accepted with recorded scope: roadmap `:425` (DP-45). That part is met.
  - R-P8-01 closes only after check X-A8-022 (NOT_REPRODUCED at B) and an independent audit (`arch_freeze_program/rw_plan_binding_record/RW_PLAN_v19.md:1010`).
  - The independent W6-06 verdict re-ran the bound test `test_rw_tenant_mcp_client_asserted_tenant.py` (NT-ROW-074, `RW_PLAN_v19.md:572`) at G2: profile F, 27 passed (`arch_freeze_program/w6_audits/AFS_W6_06_INDEPENDENT_VERDICT.md:48`), and passed the MCP-SERVER-X delta (`:12`). The verdict does not name R-P8-01 or X-A8-022, and a test pass is not the X-A8-022 check.
- Consequence: stays PARTIAL. It clears when the follow-up item (an agent task) records the X-A8-022 result at G2 and an independent reviewer receipt (or an auditor addendum to the W6-06 verdict) names R-P8-01 explicitly. Not accepted as a limitation: the residue is a cheap check, not a scope exclusion.
- Residual limitation: R-P8-01 is not independently closed at the freeze SHA.

### EDER-D-0576 (R-P7-02, three MCP test files)

- Decision needed (quoted): "Supply the complete run or accept the limitation".
- Option chosen: supply the complete run, by a named agent task. No limitation is accepted.
- Basis: the three files are `tests/unit/applications/test_mcp_surface_opt_in.py`, `test_mcp_surface_opt_in_runtime.py` and `test_mcp_catalog_e2e_hung_server_qualification.py`. KR-23 is FIXED with "32 passed, 0 failed, 0 skipped" at `b7b6dce70` with the `mcp` extra; without it, 15 passed, 1 skipped, 1 failed (environment only) (`docs/project/maintainers/qualification/AFS_W3_22_KR07_KR23_FOLLOWUP.md:58`-`:69`; `arch_freeze_program/KNOWN_RED_REGISTER.md:42`, `:95`). That run is at `b7b6dce70`, not at G2, and was not accepted by the reader. The W6-06 verdict ran `tests/qualification/mcp_server_x` and four other files, not these three (`AFS_W6_06_INDEPENDENT_VERDICT.md:46`, `:48`). Product tree equals G2 on development (`arch_freeze_program/AFS_W6_09_TREE_IDENTITY_PROBE.md`), so a run on development is a run at the G2 product tree.
- Consequence: stays PARTIAL. The follow-up item runs the three files once, in one shell, with `uv run --extra mcp`, no xdist, a unique basetemp, and commits the command, exit code, counts and the SHA. The marker clears when that result is committed and the files are included in the selection; a failure is reported as a defect, not repaired.
- Residual limitation: no complete run exists at G2 yet.

### EDER-D-0578 (IIAC activation)

- Decision needed (quoted): "None until G2 verification; then clear".
- Option chosen: no ruling needed. Evidenced now: clears.
- Basis (closure condition: "AFS-W4-02 acceptance records IIAC IN_FORCE bound to G2"):
  - `docs/project/maintainers/qualification/IIAC_POLICY_ACTIVATION_RECORD.json`: `status` IN_FORCE (`:4`), `corrective_implementation_sha` and `product_qualification_sha` both `bcb445293091656b47c22d6589b23398c0c23666` (`:8`, `:27`), Session B verdict PASS.
  - Independent IIAC-GOV-1 Session B audit at G2: PASS, 0 findings, auditor and certifier distinct (`arch_freeze_program/ARCH_FREEZE_AUDIT_REGISTER.md:13`), commit `1a7f39ca96` (#2126).
  - The earlier "IN_FORCE re-pinned and not in force at baseline" state is superseded by this record; the baseline gap was a historical state (EQOA-A0-007), not a current one.
- Consequence: PARTIAL marker cleared on application; the row is closed against this evidence. The follow-up item cites the paths above as the closing evidence.
- Residual limitation: none for this row. W4-02 also needs KR-08 FIXED (`KNOWN_RED_REGISTER.md:80`), which is already recorded there.

### EDER-D-0595 (SKILL-X vs G-SKILL)

- Decision needed (quoted): "Accept the scoped limitation or await exact-SHA evidence".
- Option chosen: await exact-SHA evidence, bound to AFS-W6-13. No limitation is accepted.
- Basis: same as D-0264. SKILL-X is listed CLOSED while G-SKILL stays an EXACT_BLOCKER (`PRE_ENT_ENTERPRISE_CERTIFICATION_FINAL_MATRIX.md:47`; roadmap `:426`); AFS-W6-13 requires 10/10 CLOSED with independent exact-SHA evidence, SKILL-X among them, so a "scoped limitation" cannot stand in for it.
- Consequence: stays PARTIAL, bound to AFS-W6-13 (SKILL-X CLOSED with G-SKILL closed by independent exact-SHA evidence at M3), as authored.
- Residual limitation: SKILL-X "CLOSED" in the roadmap is not independent exact-SHA evidence until AFS-W6-13.

## Counts if applied

Cleared by the follow-up item on application: D-0578 (1). Cleared only after an independent reviewer receipt: D-0473 (1). Stay PARTIAL and bound to AFS-W7-17: D-0023, D-0024, D-0344, D-0364, D-0460, plus D-0393 (6). Bound to AFS-W7-04: D-0177. Bound to AFS-W6-13: D-0264, D-0595. Bound to AFS-W6-11: D-0567. Agent tasks before AFS-W6-11: D-0573, D-0576. Total 14 (1 + 1 + 6 + 1 + 2 + 1 + 2). No exception dispositions are issued and none is counted as closed.

## Status

No register row, severity log, partial inventory or verdict is changed by this file. AFS-W2-03 stays NOT MET: the I rows (D-0573, D-0576, D-0473) and the L rows still need their evidence, and this record claims no readiness. Acceptance reserved to the Operator's own merge.
