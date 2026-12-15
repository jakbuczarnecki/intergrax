# Operator delegated rulings, 2026-12-15, residual pass

Item: AFS-W2-03-P83 (ARCH-FREEZE delivery specification, AFS-W2-03). Follows `OPERATOR_DELEGATED_RULINGS_2026-12-15.md` (P80), whose delegation and accepting authority apply unchanged. This pass accepts no risk, sets no severity and picks no draft. Register: `register.jsonl`.

## Applied (9 rows)

| Row | Change | Basis |
|---|---|---|
| EDER-D-0046 | PLANNED; canonical_refs AFS-W3-07, W3-12, W3-13, W3-18, W7-19; closure condition authored (FRZ-SEC-01) | spec FRZ matrix row FRZ-SEC-01 |
| EDER-D-0047 | PLANNED; refs AFS-W3-05, W3-07, W3-12, W3-13, W3-18, W7-19; closure condition (FRZ-SEC-04, live part stays open, X-1) | spec FRZ matrix, X-1 |
| EDER-D-0048 | PLANNED; refs AFS-W3-07, W3-12, W3-13, W3-18, W7-19; closure condition (FRZ-SEC-05, live part open, X-2) | spec FRZ matrix, X-2 |
| EDER-D-0049 | PLANNED; refs as D-0048; closure condition (FRZ-SEC-06, live part open, X-2) | spec FRZ matrix, X-2 |
| EDER-D-0051 | PLANNED; refs AFS-W3-04, W3-10, W3-11, W7-17; closure condition (FRZ-REL-03) | spec FRZ matrix |
| EDER-D-0057 | PLANNED; refs AFS-W3-03, W3-04, W3-05, W5-04, W7-15; closure condition (FRZ-PRD-03, live part open, X-1) | spec FRZ matrix, X-1 |
| EDER-D-0059 | PLANNED; refs AFS-W3-03, W3-04, W3-05, W3-07, W5-04, W7-15; closure condition (FRZ-PRD-08, live part open, X-1) | spec FRZ matrix, X-1 |
| EDER-D-0041 | impact CONDITIONS; PLANNED to AFS-W5-04 (as EDER-D-0460); audit need yes; closure condition authored | EBH_7_GAP_REGISTER.md:14, X-1 |
| EDER-D-0105 | impact NONE; DOC_PATCH_PENDING, PLANNED to AFS-W6-06 (as EDER-D-0099); closure condition authored | MCP_SERVER_X_GAP_REGISTER.md:38 |

Disposition of the seven HIGH rows moves from DEFERRED_AS_STATED to TRIAGE_PENDING. Severity, owner, impact class of those rows are unchanged. Each live or NOT_CLAIMED part stays open in the closure condition; nothing is accepted. No severity changed, so `severity_rating_log.jsonl` is unchanged.

## Operator-only residue (not applied)

No partial marker was cleared: for every PARTIAL row the basis names remaining open work, so no basis is satisfied. The 14 PARTIAL rows stay; reasons and the decision needed:

| Row | Reason | Operator decision |
|---|---|---|
| EDER-D-0023 | Drafts conflict (EXCEPTION_ACCEPTED vs PLANNED); DG-001 is PARTIALLY ADDRESSED | Choose accept the remaining B0-B5 surface as a scoped exception, or plan it to an AFS task |
| EDER-D-0024 | Superseded row whose partial basis is the DG-001 status that D-0023 carries | Follows D-0023; decide it there, then the marker is cleared |
| EDER-D-0177 | Severity drafts conflict (BLOCKER vs LOW), severity UNRATED; FIND-VBN-PARTIAL open until T-B7-VBN-INDEPENDENT-ACCEPT | Rate the severity |
| EDER-D-0393 | Severity drafts conflict, severity UNRATED | Rate the severity |
| EDER-D-0344 | Survivor of a P30 supersession; must stay open; OD-D03-A-02, 06, 07 unratified | Ratify OD-D03-A-02/06/07 or record them live-only |
| EDER-D-0364 | HIGH, Operator-only: D03-A Decision-03 ruling unsigned, no AFS task | Sign the D03-A ruling and name an AFS task, or issue an EXCEPTION |
| EDER-D-0264 | PLANNED (AFS-W6-13); F10, HIST04-B/C, T-IGX-034-D/G blockers remain open | Close with exact-SHA evidence or accept as a limitation |
| EDER-D-0460 | PLANNED (AFS-W5-04); live PROD-Q-P1 qualification still open (X-1) | Accept the live scope or await the live record |
| EDER-D-0473 | AW-7C document still says READY FOR AUDIT; the remainder has no AFS owner | Assign an AFS task or accept the remainder |
| EDER-D-0567 | Pin replay still failing (2 failed, 720 passed at the current pin); AFS-W6-11 | None until AFS-W6-11 passes; then clear |
| EDER-D-0573 | R-P8-01 re-verification at the freeze SHA remains (AFS-W6-06) | None until AFS-W6-06 is done; then clear |
| EDER-D-0576 | Reader found the cited evidence incomplete (32 passed at b7b6dce70 not accepted) | Supply the complete run or accept the limitation |
| EDER-D-0578 | IIAC record is IN_FORCE but closure is bound to G2 verification, not yet done | None until G2 verification; then clear |
| EDER-D-0595 | SKILL-X CLOSED while G-SKILL stays an exact blocker (AFS-W6-13) | Accept the scoped limitation or await exact-SHA evidence |

## Counts after this pass

PARTIAL rows: 14 (unchanged). DEFERRED_AS_STATED rows: 0.
