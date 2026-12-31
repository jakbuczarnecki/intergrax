# DECISION - OD-AF-113 (AFS-W7-22) four entry-condition points at the M3 candidate af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-113-ENTRY-CONDITIONS-FOUR-POINTS-AF686CD4-2026-12-31 |
| **Stage** | ARCH-FREEZE AFS-W7-22 (entry condition map at the M3 candidate) |
| **Basis** | A package of four points put to the Operator in chat, and the Operator's reply. |
| **Date** | 2026-12-31 |
| **Transcribed by** | goal item AFS-W7-22-P453, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The orchestrator showed the Operator, in chat, one package of four points bound to M3 af686cd4 and asked: "Do you confirm all four points of the package?" The points are listed under Decided as put to the Operator; this is the orchestrator's account of them, not a quotation.

## Answer

The Operator replied with one word. Its substance:

> Yes.

This is read as "yes" to points 1-4. Limit of that reading: the reply named neither the SHA nor the points individually; the question did.

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` only:

1. **I-2 allowlist.** The seven documentation paths that `executable_identity_violations(M3, HEAD)` returns stay at ENTRY as a declared, explained difference. No new G2. The EBH-7 allowlist is corrected after CLOSED. PR 2424 is closed unmerged. This supersedes the route of OD-AF-112 point 4, which the held-path freeze guard refused in FREEZE_HOLD. The paths:
   - `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md`
   - `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md`
   - `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md`
   - `docs/project/technical/guides/AGENT_CREATION_GUIDE.md`
   - `docs/project/technical/guides/HARNESS_ENVIRONMENT.md`
   - `docs/project/capabilities/plan/SCENARIO_FACTORY.md`
   - `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`
2. **Architecture (A) sub-rows of the 15 X-1 rows (map rows M02, M27).** The 11 with unqualified independent M3 verdicts (SEC-01, REL-08, REL-10, PRD-11, REG-08, SEC-04, SEC-09, REL-09, PRD-03, PRD-08, PRD-12) become PASS. The 4 closed with declared residual (REL-03, REL-05, REL-11, PRD-04) become PASS with the residual and the decision id OD-AF-107 written in the cell. Weakness told to the Operator: the rulings on these four say "not a PASS".
3. **Roadmap rows TRACE-X-P5-R2-P3-R1 and TRACE-X-P5-R2-P4-R1** (the rows whose ids carry further `-R1` suffixes, roadmap lines 496 and 505; "OPEN RESIDUAL, READY FOR AUDIT"; ECS-S4-02 acceptance at `a3ca48420`, not at M3). The Operator accepts them as closed with declared residual for the M01/PB1 counter. This is recorded in the decision register; the roadmap file is corrected after CLOSED. Weakness told to the Operator: no new audit at M3.
4. **Reading of the M01 counter.** Rows after ARCH-FREEZE (SCENARIO-FACTORY-X, SEF-X, SCENARIO-READINESS-X, SCENARIO-GATE, INTELLIGENCE-X) are outside the counter. The three BLOCKED PROD-Q rows (PROD-Q-P1, PROD-Q-R1, PROD-Q) fall under the roadmap's own PROD-Q exception. Row HARNESS-RESIDUAL / SCHED-01 (line 486, "SCOPED EVIDENCE, READY FOR AUDIT") is not literally OPEN or BLOCKED and does not block. Weakness told to the Operator: SCHED-01 has no independent acceptance stamp.

## Limits

- Covers exactly these four points at M3.
- Not ENTRY, not admission, not CLOSED.
- No PASS of parent rows, and no PASS beyond what is listed.
- No other red is tolerated.
- No CI.

## Recorder's notes (not part of the decision)

- Roadmap section EQOA-A1-010 (line 335 at M3) says mechanical counters treat the two rows of point 3 as open until signed closure publication or supersession with SHA. The roadmap text is not edited here.
- Row QUAL-X-P0 (line 582, "INDEPENDENTLY VERIFIED - SCOPED") is not named by any of the four points.

## Application

Point 2 is applied by the same change in the acceptance checklist. Points 3 and 4, and the note for point 1, are applied in the [entry condition map](../w7_records/AFS_W7_22_RM499_ENTRY_MAP_M3.md). The post-CLOSED corrections are listed as DF-301 in [`ARCH_FREEZE_DEFERRED_FINDINGS.md`](../ARCH_FREEZE_DEFERRED_FINDINGS.md). The matrix holds no A sub-row statuses and is unchanged.
