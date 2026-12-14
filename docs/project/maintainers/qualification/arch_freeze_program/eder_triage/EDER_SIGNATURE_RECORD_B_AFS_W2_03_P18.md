# EDER signature record B: Open decisions and gaps stay recorded as pending (group B)

Status: ACCEPTED by the recorded chat decision of the Operator, 2026-12-14. Exact words: "Akceptuję rekomendowane karty EDER, kontynuuj autonomicznie scaliłem 1985" (English: "I accept the recommended EDER cards, continue autonomously, I merged 1985"). Card: B. This decision is recorded by the orchestrating session; it is a chat decision, not a handwritten signature. The terms below (rows, limits, owners, compensating controls, review triggers) are exactly those prepared before the decision; none was changed.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Five rows are accepted as stated: open or recommended decisions (OD-DUPX-03..07, OD-EBH5-05, OD-EBH5-06) and owned gaps (GAP-FRZ-IMPACT, F-H4-03). The acceptance records them as pending, not as decided.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: the decision or gap stays open in its owner stage). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: Each row stays in its own decision register or gap list; the W8 impact work and the process-enforced authorship rule remain the owners.
- Review trigger: The W8 impact work lands, mechanical authorship enforcement ships, an EBH-5 or DUP-X stage is requalified, or the open decision is taken.
- If the Operator refuses: The five rows stay DECISION_PENDING (undisposed).

## Rows (5)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0039"></a>`EDER-D-0039` | GAP-FRZ-IMPACT: FRZ impact records only, OWNED (W8) | TRIAGED (DECISION_PENDING) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_7_GAP_REGISTER.md:12 unchanged ("OWNED, impact records only, W8") | CONDITIONS / MEDIUM | ARCH-FREEZE (CONFIRMED) |
| <a id="eder-d-0075"></a>`EDER-D-0075` | F-H4-03: Operator-written authorship is only process_enforced; mechanical enforcement (T-IGX-021-B) was specified but never implemented. | TRIAGED (DECISION_PENDING) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/HIST04_DELTA_ADDENDUM_64ce093.md:59: narrowed for ENT OD-ENT-01 only; still open for the EVOL-X preflight and the general case | CONDITIONS / MEDIUM | HIST-CAMPAIGN (CONFIRMED) |
| <a id="eder-d-0158"></a>`EDER-D-0158` | OD-DUPX-03..07: Class C architecture reopen (per finding) | TRIAGED (DECISION_PENDING) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_OPERATOR_DECISION_REGISTER.md:11@db1b95e58 OD-DUPX-03..07 still "TRACKED"; the closure condition (APPROVED or NOT_NEEDED per ID) is not met | CONDITIONS / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0160"></a>`EDER-D-0160` | OD-EBH5-05: accept DIST-SCALE historical vendor proofs @ scoped SHA (RECOMMENDED only) | TRIAGED (DECISION_PENDING) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:16@db1b95e58 OD-EBH5-05 still "RECOMMENDED", not approved | CONDITIONS / INFO | EBH-5 (CONFIRMED) |
| <a id="eder-d-0161"></a>`EDER-D-0161` | OD-EBH5-06: PROD-Q F02-14 helper isinstance debt disposition (tracked debt) | TRIAGED (DECISION_PENDING) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:17 "TRACKED DEBT" and PROD_Q_R1_R7_Q_B6_INDEPENDENT_AUDIT_HANDOFF.md:251 UF-05 "TRACKED FREEZE DEBT"@db1b95e58; the helper fix with a committed test was not looked for | CONDITIONS / INFO | EBH-5 (CONFIRMED) |

## Operator decision

The Operator's chat decision accepts this card as stated. The register edit is applied only from this line (`apply_eder_signed_records_p18.py`).

OPERATOR DECISION: card B accepted as stated | Date: 2026-12-14 | Operator: the Operator's chat decision of 2026-12-14, recorded by the orchestrating session (not a handwritten signature)
