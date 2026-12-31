# DECISION - OD-AF-116 (AFS-W7-22) seven-point carry package at the M3 candidate af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-116-CARRY-PACKAGE-SEVEN-POINTS-AF686CD4-2026-12-31 |
| **Stage** | ARCH-FREEZE AFS-W7-22 (entry condition map at the M3 candidate) |
| **Basis** | A seven-point package shown to the Operator in chat, one question, and the Operator's reply. |
| **Date** | 2026-12-31 |
| **Transcribed by** | goal item AFS-W7-22-P459, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The Operator was shown a seven-point package "for M3 af686cd4" (the points are under "Decided") and was told that:

- points 1-6 carry decisions already made;
- point 7 is a **new** acceptance: consent to absence of verification, not a confirmation that it works;
- the items come from a read-only sweep, not from an auditor's verdict.

The question: "Do you confirm all seven points for M3 af686cd4?"

## Answer

The Operator replied "akceptuje" (Polish for "I accept"):

> I accept.

Limit of the reading: the reply named neither the SHA nor the points; the question did.

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` only, as the package was shown:

1. OD-AF-26 R3 (the silent `LLMProfile.lab()` fallback stays outside the claim, DF-055) applies at M3, and R5 applies by name to M10.3 and M12. Conditions named: M10.2, M10.3, M10.7, M11, M12.
2. Harness limits apply at M3: OD-AF-42 rulings 3-9, OD-AF-44 point 1, OD-AF-29 R21g and R21h (M04, `FRZ-HRN-02`).
3. OD-AF-60, OD-AF-63 and OD-AF-35 O4, O7, O8 apply at M3 (durable seam surfaces, `FRZ-RPL-04`, `FRZ-EVOL-07`; M09, M12).
4. The DF-285 limit applies also for M20; the fourth PDC-X red node (DF-280) and the original PDC-X exceptions (OD-PDC-X-CLOSE) apply for M24; the P5-J node `test_p5_j_current_entries_resolve_in_this_clone_or_are_not_run` is NOT RUN for M15 (DF-286). These are declared residuals.
5. Seven rows reading "PASS — SCOPED" (`FRZ-EVOL-01`, `06`, `07`, `08`, `09`, `10` and `FRZ-FRZ-11`): OD-AF-08 is applied at M3, that is PASS with a linked limitation (LIM-01..07, OPEN-BP-01).
6. Precautionary carries: OD-AF-64 points 4 and 9, OD-AF-41 ruling 6, OD-AF-85 points 4, 5, 7, 8; AI-auditor independence is accepted for the AFS-W7-03 and AFS-W7-04 audits at M3.
7. **New acceptance, no earlier decision:** INV-15 (no proof for every `register_*`), the reach of the INV-23 check, the limits on harness rows B, J, Q, R and the unread vector-store adapters ([harness final records](../w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md) :431-432, :550, :557, :582, :629-630). Declared residual.

## Limits

- Covers these seven points at M3 only.
- Not ENTRY, not admission, not CLOSED.
- No PASS is claimed for anything unrun.
- No other red is accepted.
- No CI.

## Recorder's notes (not part of the decision)

The recorder opened the cited records. Where a record does not say what the package says, it is noted here; the recorder rules on nothing and stretches no ruling.

| Point | Open point |
| --- | --- |
| 1 | OD-AF-26 R3 covers the `LLMProfile.lab()` fallback only. The wider limit at [AFS-W7-04 record](../w7_records/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md):54 ("absence of unregistered silent fallbacks") cites R3, and R3 does not state it. |
| 2 | OD-AF-29 R21h rules on NOT RUN nodes of STATE-X (the REC and STA rows; five Redis nodes), not on a harness row. Its only link to the harness records found is the five Redis nodes of row P (:556). |
| 4 | [DF-286](../ARCH_FREEZE_DEFERRED_FINDINGS.md) records a batch node that passes when workload targets are skipped; it does not record the P5-J node. [AFS-W6-13](../w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md) row 3 says the node is NOT RUN for another reason (cited commits) and states separately "DF-286 stands". |
| 4 | [OD-PDC-X-CLOSE](../../platform_domain_completeness/operator_decisions/OD-PDC-X-CLOSE.md) is dated 2026-11-16, is not bound to any M3 SHA and does not mention the DF-280 node. |
| 5 | `FRZ-EVOL-07` reads "PASS (EVOL-X SCOPED)", not "PASS — SCOPED". OD-AF-08 allows the normalization only after the independent W7 row verdict. The checklist labels are not changed by this change; see the dated note in the checklist. |
| 6 | No earlier decision accepting AI-auditor independence for the AFS-W7-03 or AFS-W7-04 audit was found (OD-AF-106 covers the B6 audit only). Inside point 6 this element is a new acceptance, not a carry. |
| 6 | OD-AF-85 carries its points to a new pin only where the ruled evidence is unchanged; this record makes no finding on that condition. |

Dated note (2026-12-31, AFS-W7-22-P461, not part of the decision): the [third L499 check](../w7_records/AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md) ruled on open points of this table. The decision text and the table are unchanged.

## Application

Applied by the same change in the [entry condition map](../w7_records/AFS_W7_22_RM499_ENTRY_MAP_M3.md), in a dated note of the [acceptance checklist](../../PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md) (no row cell or status changed) and in the references of DF-280, DF-285 and DF-286 of the [deferred findings](../ARCH_FREEZE_DEFERRED_FINDINGS.md).
