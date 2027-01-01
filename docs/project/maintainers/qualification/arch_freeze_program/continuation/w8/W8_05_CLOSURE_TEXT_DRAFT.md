# AFS-W8-05 closure text draft and prepared change list

**DRAFT - NOT EVIDENCE - NOTHING HERE IS APPLIED**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-05 (do not edit it). Dossier: [`ARCH_FREEZE_W8_ADMISSION_DOSSIER.md`](../../ARCH_FREEZE_W8_ADMISSION_DOSSIER.md). Acceptance of AFS-W8-05 ("N12 rows present") is **not** met: the three Operator records do not exist.

## Closure text (for OD-AF-15)

```text
[DRAFT, not published] Platform architecture freeze: state <state>.
M3 = FCS = af686cd497310f2133eae49caac86428a2a77546. G2 = 4d605cc0ce7ed1a469ee4b9a42441a91e411d999.
R = 24831cb8d05be44ae176e6b7445c55ebad2aa9da. FORMAL_CLOSURE_PUBLICATION_SHA = <S>.
Frozen scope: the 225 FRZ rows in 26 families, with the exclusions of section 1.5 of the delivery specification.
Rows that stay OPEN after closure:
  X-1 live-scoped: FRZ-PRD-01, 02, 03, 04, 08, 11, 12; FRZ-REG-08; FRZ-REL-03, 05, 08, 09, 10, 11; FRZ-SEC-01, 04, 09.
  X-1 exclusions by decision: FRZ-DEBT-02, FRZ-DOC-06.
N/A with evidence: FRZ-PLG-02.
Declared residuals and limitations: the table in the W8-04 dossier; they are not PASS.
Decisions: OD-ARCH-FREEZE-01 <id>, OD-AF-15 <id>, OD-AF-16b <id>.
Not claimed: production readiness (enterprise or data-intensive), live qualification, scenario readiness
(post-freeze gate SCENARIO-READINESS-X).
```

The row list is the `--expect closed` output at `3def0886f3`, assuming the five `FRZ-FRZ` rows get verdicts; re-run it at `<S>`.

## Change list, ready to apply (apply only after the condition in the last column)

### Seven SCOPED rows (`Q/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`)

[OD-AF-116](../../operator_decisions/OD-AF-116-CARRY-PACKAGE-SEVEN-POINTS-AF686CD4-2026-12-31.md) point 5 applies OD-AF-08 at M3: PASS with a linked limitation. Neither gives cell text; the text below is a proposal for OD-AF-15.

| Row | Status today | Proposed status | Linked limitation | Apply after |
| --- | --- | --- | --- | --- |
| `FRZ-EVOL-01` | `PASS — SCOPED` | `PASS` | LIM-03 | AFS-W8-03 and OD-AF-15 |
| `FRZ-EVOL-06` | `PASS — SCOPED` | `PASS` | LIM-01, LIM-03, LIM-04 | same |
| `FRZ-EVOL-07` | `PASS (EVOL-X SCOPED)` | `PASS` | LIM-05 | same |
| `FRZ-EVOL-08` | `PASS — SCOPED` | `PASS` | LIM-02 | same |
| `FRZ-EVOL-09` | `PASS — SCOPED` | `PASS` | LIM-06 | same |
| `FRZ-EVOL-10` | `PASS — SCOPED` | `PASS` | LIM-07 | same |
| `FRZ-FRZ-11` | `PASS — SCOPED` | `PASS` | OPEN-BP-01 | same |

Run `arch_freeze_counters --expect closed` after applying.

### Debt register (`Q/enterprise_debt_register/register.jsonl`, elevated path)

`eder_freeze_counters` derives FIXED from `lifecycle_state` = `CLOSED`; the `disposition` for a verified closure is `CLOSED_VERIFIED`.

| Entry | Change | Basis | Apply after |
| --- | --- | --- | --- |
| `EDER-D-0170` | FIXED: `lifecycle_state` `CLOSED`, `disposition` `CLOSED_VERIFIED`; closure evidence = the promotion at `af686cd497` | OD-AF-82 point 8; OD-AF-112 point 5; `independent_audit_ref` already recorded (DF-251) | OD-AF-15 package (separate elevated PR with independent review) |
| `EDER-D-0172` | FIXED, same fields; closure evidence = ENT stage closure records | same | same |
| `EDER-D-0173` | closes with the admission: same fields, closure evidence = OD-ARCH-FREEZE-01 | OD-AF-82 point 9 | OD-ARCH-FREEZE-01 recorded |
