# W8-05 formal admission decisions

**DRAFT — no outcome claimed.** Refreshed and prepared before the final pin; claims no outcome. SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-05 and section 1.8a rule 3. Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

The deciding authority decides; no agent drafts an answer or signs. Every entry below is open.

| Decision | Subject | Register state | Needs first | Decision |
| --- | --- | --- | --- | --- |
| OD-ARCH-FREEZE-01 | ARCH-FREEZE admission (ECAP section 15 dossier, after section 2.C) | OPEN | ENTRY; W8-04 dossier | open |
| OD-AF-15 | closure text and acceptance of the FRZ promotions | OPEN | row verdicts; closure text draft | open |
| OD-AF-16b | post-freeze baseline promotion and section 16 handoff (if not recorded in W8-02) | OPEN | W8-02 bundle | open |
| EDER-D-0170 | G01-ROW item; residual packet recommendation: record FIXED | open (no decision read) | evidence of the fix at M3 | open |
| EDER-D-0172 | G01-ROW item; residual packet recommendation: record FIXED | open (no decision read) | evidence of the fix at M3 | open |
| EDER-D-0173 | freeze-process decision for the admission row, decided at AFS-W8; not a risk acceptance | open | W8-04 dossier | open |

The six decisions above stay open; they are Operator acts at admission.

## Recorded inputs

Source: [`OD-AF-82-CONSOLIDATED-PACKAGE-T4-277D417A-2026-12-26.md`](../../operator_decisions/OD-AF-82-CONSOLIDATED-PACKAGE-T4-277D417A-2026-12-26.md), bound to G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` and M3 candidate `277d417a70050850833c078bab1818be92d36145`. Whether it holds for `<G2>`, `<M3>`: not determined.

| Point | Decided (option A) | Application state |
| --- | --- | --- |
| 8 | `EDER-D-0170` and `EDER-D-0172`: recorded FIXED (recommendation independently confirmed) | not applied; a non-implementer confirmation record (`independent_audit_ref`) is missing (DF-251) |
| 9 | `EDER-D-0173`: excluded from the EDER freeze condition; closes with the admission | needs no field change (DF-251) |
| 13 | FRZ-FRZ rows: the independent auditor rules in W8-03; the Operator ratifies at admission | pending W8-03 |

Open findings ([`ARCH_FREEZE_DEFERRED_FINDINGS.md`](../../ARCH_FREEZE_DEFERRED_FINDINGS.md)):

- DF-251: OD-AF-82 point 8 is not applied to `EDER-D-0170` and `EDER-D-0172`.
- DF-244: OD-AF-82 point 3 says "10" entries; the final composition manifest has 8 NOT_COMPOSED (the draft manifest has 11).

The recommendations quoted are from `eder_triage/EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md`; their current state in the EDER register is not determined.

Not determined: how the delegation record OD-AF-61 applies to these decisions, which section 1.8a rule 3 lists as reserved.

Acceptance (spec): N12 rows present.
