# W8-02 / W8-05 / W8-06 Operator-act sheet

**DRAFT - PREPARED BEFORE ENTRY - NOT EVIDENCE**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-02, W8-05, W8-06, section 1.7 and section 1.8a rule 3.

Nothing here is an Operator decision or signature. No answer is assumed.

M3 = `af686cd497310f2133eae49caac86428a2a77546`. `<S>` = closure publication SHA.

**Wording note:** the specification names the decisions and their scope but prescribes **no verbatim sentence** for any of them. The sentences below are proposals. A decision row (C-DEC) records options, chosen option, consequence and binding SHA.

## Order the specification forces

| Step | When | Operator reply |
| --- | --- | --- |
| A | before any W8 publication | ENTRY (W7-22; outside W8, listed because everything follows it) |
| - | runs | W8-01, then W8-02. The Operator is told before each run |
| B (optional, with the W8-03 dispatch) | before W8-03 | independence of the AI auditor for W8-03 |
| C | after W8-03 and the W8-04 dossier | one combined reply: C1 to C4 |
| - | publication | W8-06 (needs W8-05 and W7-22), W8-07, W8-08 |
| D | after N13 | CLOSED declaration |

C and D cannot be one reply: CLOSED rests on N13 at a SHA that does not exist when C is given. OD-AF-16b may instead be recorded at W8-02 once the bundle exists (AFS-W8-05 scope); holding it for C saves a reply.

## Proposed wordings

| # | Act | Proposed sentence | Covers | Does not cover | Records produced |
| --- | --- | --- | --- | --- | --- |
| A | ENTRY | `I record ENTRY for M3 af686cd497310f2133eae49caac86428a2a77546.` | entry into W8 on the entry map and counters | admission, any PASS of a W8 row, CLOSED | ENTRY record; register row |
| B | W8-03 auditor independence | `I recognise AI auditor session <id> as independent for AFS-W8-03 at M3 af686cd4.` | independence only | the verdict; any other task or SHA | register row and operator-decision record |
| C1 | OD-ARCH-FREEZE-01 | `I admit ARCH-FREEZE at M3 af686cd497310f2133eae49caac86428a2a77546 on the dossier <path>@<sha40>, and ratify the W8-03 verdicts for FRZ-FRZ-01, 02, 09, 10, 13 (OD-ARCH-FREEZE-01).` | admission on the ECAP section 15 dossier; FRZ-FRZ ratification (OD-AF-82 point 13) | closure text; baseline promotion; CLOSED; scenario readiness | register row OD-ARCH-FREEZE-01; EDER-D-0173 closes with it |
| C2 | OD-AF-15 | `I accept the closure text <path>@<sha40> and the FRZ promotions it lists (OD-AF-15).` | closure text and promotions | admission; CLOSED; requirement changes | register row OD-AF-15 |
| C3 | OD-AF-16b | `I approve the post-freeze baseline promotion at <accepted sha40> and the section 16 handoff (OD-AF-16b).` | baseline promotion; handoff | any product change; the handoff content before it exists | register row OD-AF-16b; see the OD-ENT-01 note below |
| C4 | EDER-D-0170, -0172, -0173 | see next section | | | register field changes |
| D | CLOSED | `I declare ARCH-FREEZE CLOSED at <S> (M3 af686cd497310f2133eae49caac86428a2a77546).` | the terminal state after N1-N13 | live Path B rows (X-1), `PROD-Q`, scenario readiness, repair of the post-CLOSED list | ladder rung CLOSED; roadmap state |

Single reply form for C: `OD-ARCH-FREEZE-01: <yes/no>. OD-AF-15: <yes/no>. OD-AF-16b: <yes/no>.` sent in answer to a message that quotes C1-C3 in full.

The specification defines no decision id for the CLOSED declaration; I-9 lists CLOSED among reserved decisions.

## EDER-D-0170, -0172, -0173

| Entry | Subject (register title) | What the records say | Act still needed |
| --- | --- | --- | --- |
| EDER-D-0170 | promote accepted baseline | OD-AF-82 point 8 (record FIXED), applied at M3 by OD-AF-112 point 5 | no new decision per section 1.8a rule 3; the register change is owed |
| EDER-D-0172 | ENT stage closure | same | same |
| EDER-D-0173 | ARCH-FREEZE admission | OD-AF-82 point 9 (excluded from the EDER freeze condition; closes with the admission), applied at M3 by OD-AF-112 point 5 | none beyond C1 |

Register state read at `cbd34f703b`: all three show `register_class` `DECISION_PENDING` and `disposition` `EXCEPTION_ACCEPTED`. DF-251: point 8 is not applied to 0170 and 0172 (the `independent_audit_ref` was recorded later; dispositions unchanged). AFS-W8-05 names these three in its scope, so the rows must be read back before N12 and the dossier are stated.

## Baseline promotion record

The promotion code also needs a signed record in the OD-ENT-01 form (see `W8_POST_BASELINE_PREP.md`). Whether C3 serves as that record, or a separate signature is needed, is not determined.

## Acts that arise only if the evidence requires them

A new RESIDUAL; tolerance of a red result; a held-path or publication exception (for example for DF-296 or DF-297); merge of an Operator-tier PR; consent to any CI run.
