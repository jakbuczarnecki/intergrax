# AFS-W7-22: third L499 check verdict on the entry condition map at M3 (AFS-W7-22-P461)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-22, :1327-1335).

## Nature

- Recorder's transcription of the result of a third independent L499 check of [`AFS_W7_22_RM499_ENTRY_MAP_M3.md`](AFS_W7_22_RM499_ENTRY_MAP_M3.md), after the [first](AFS_W7_22_L499_CHECK_FIRST_VERDICT_M3.md) and [second](AFS_W7_22_L499_CHECK_SECOND_VERDICT_M3.md) verdicts. The recorder rules on nothing.
- Form: documented manual check from records (OD-AF-82 point 12, confirmed for M3 by OD-AF-114 point 3).
- The auditor's role is advisory. This is not a G6 pass.
- It records no ENTRY, promotes no row and closes no stage. ENTRY is the Operator's act and has not been given.
- Date of the check: 2026-12-31. The auditor read at `daad0178b3`. M3 = `af686cd497310f2133eae49caac86428a2a77546`.
- The auditor had no shell. Statements on tree equality and on the counters are "as recorded".

## Verdict

**VERDICT: L499 CHECK PASS**

| Result | Count | Rows |
|---|---|---|
| CONFIRMED | 1 | P2 |
| CONFIRMED-WITH-RESIDUAL | 42 | the other ids outside the W8 set |
| W8-SCOPE | 3 | M26, M30, M31 |
| REFUSED | 0 | - |
| Total | 46 | - |

## Standard applied

A condition is met when M3-bound evidence shows it, or every limit is covered by an M3-bound Operator decision whose recorded point covers it. A limit no decision covers is judged against the condition's own words. General autonomy statements are not counted.

## Rulings on the OD-AF-116 open points and related questions

| Subject | Ruling |
|---|---|
| R3 scope (M10.2, M10.7, M11) | The R3 acceptance covers the `LLMProfile.lab()` fallback only. The wider limit at [AFS-W7-04 record](AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md):54 has no decision; M10.2, M10.7 and M11 hold as register-based conditions. |
| R21h | Adds nothing for the invariants; M04 does not depend on it. |
| P5-J node NOT RUN (M15) | Covered by OD-AF-116 point 4. The DF-286 cite is wrong (docs correction). |
| OD-PDC-X-CLOSE (M24) | Its M3 binding comes from OD-AF-116 point 4 itself. |
| SCOPED labels | Do not break the entry quantifier. The conflict with the "SCOPED is never final" rule stays open before CLOSED. |
| AI-auditor independence, AFS-W7-03 and AFS-W7-04 | Covered by the explicit M3-bound words of OD-AF-116 point 6, but it is a **new** acceptance, not a carry. The ENTRY record should say so. |

## Labels

The auditor found four rows mislabelled `EVIDENCED AT M3`. Not blocking.

| Row | Limit |
|---|---|
| M10.1 | [W7-04 record](AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md):40, by equivalence; limits :10, :57, :58. |
| M16 | [AFS-W6-13](../w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md):81, the shard JUnit was not opened; OD-AF-109 point 2 names rows 1-3 and 6-10, not row 4. |
| M25e | [W7-03 record](AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md):80, the gate does not read the debt register. |
| M25f | W7-03 record :81, and auditor independence. |

The same change relabels the four rows in the map.

## M04

| Point | Auditor's finding |
|---|---|
| Tree equality | `c9eeb21e3a` equal to M3 outside `docs/`: confirmed as recorded only ([harness final records](AFS_W7_D1_HARNESS_FINAL_RECORDS.md):600, OD-AF-115 record). |
| Probes | 13 + 17 + 5 at harness final records :613-615. |
| "Awaiting independent confirmation" (:597) | Does not leave M04 unmet, because OD-AF-115 does not rest on section 8.6. The 8.6 result may be cited only as unconfirmed local support. |
| Row G sandbox limit, row W classification (:448) | No decision. Neither is an invariant. |

## State at ENTRY (from all 225 checklist status cells)

| Status | Count | Rows |
|---|---|---|
| BLOCKED | 0 | - |
| OPEN, X-1 | 17 | `FRZ-SEC-01`, `-04`, `-09`; `FRZ-REL-03`, `-05`, `-08`, `-09`, `-10`, `-11`; `FRZ-PRD-01`, `-02`, `-03`, `-04`, `-08`, `-11`, `-12`; `FRZ-REG-08` |
| OPEN, W8 | 5 | `FRZ-FRZ-01`, `-02`, `-09`, `-10`, `-13` |
| OPEN, excluded by OD-AF-109 point 8.1 | 2 | `FRZ-DOC-06`, `FRZ-DEBT-02` |
| N/A | 1 | - |
| PASS-class | the rest | - |

OPEN is 24 in total. The counters script still exits 1; the result rests on decisions, not on a script PASS.

## What remains for ENTRY

Nothing in roadmap line 596 is unmapped or unmet for ENTRY, other than the Operator's ENTRY act. Travelling with that act:

- the I-2 seven-path list must be re-read at the ENTRY head;
- the clause "enterprise / data-intensive production readiness must not be claimed" binds the ENTRY text (M15 is closed only within the no-database envelope);
- the ENTRY record should state the corrected label counts and the new acceptance of OD-AF-116 point 6.

## Before CLOSED (not ENTRY blockers)

- The W8 rows.
- The SCOPED labels.
- DF-302, DF-301.
- DF-294 and the stale `FRZ-FRZ-13` annotation statement in the map.
- The counters exclusion list / specification Appendix A.
- DF-235, DF-239, DF-285, DF-280, DF-286, DF-275, DF-055.
- Independent confirmation of harness final records section 8.
- The SEC-05 / SEC-06 wording.
- The cite corrections in OD-AF-116 (DF-286, R3 scope).
- The undecided record limits of M10.5, M10.6, M13, M14, M19, M23 and M25a-d.

## Not opened by the auditor

- OD-AF-08 (no record of that name found in `operator_decisions/`).
- OD-AF-44, -47, -60, -63, -64, -41, -82, -85 and OD-PDC-X-CLOSE: read only as quoted elsewhere.
- The DF texts.
- Several checklist and harness final records ranges.
- JUnit, evidence folders, code and tests.

One id of the second verdict remains unaccounted for.

## Recorder's checks (not part of the verdict)

The recorder had a shell and read at `daad0178b3`.

- `git diff --name-only af686cd4 <rev> -- . ':(exclude)docs'` is empty for `c9eeb21e3a` and for `daad0178b3`.
- `uv run python -m scripts.governance.arch_freeze_counters --expect entry`: exit 1; 225 rows; PASS 200, N/A — WITH EVIDENCE 1, OPEN 24, BLOCKED 0; violations exactly `FRZ-DEBT-02` and `FRZ-DOC-06`.
- OD-AF-08 is cited in [`continuation/W5_STATEMENT_HUNK_MAP.md`](../continuation/W5_STATEMENT_HUNK_MAP.md):91 as a decision recorded in a matrix; the recorder did not open that matrix.
