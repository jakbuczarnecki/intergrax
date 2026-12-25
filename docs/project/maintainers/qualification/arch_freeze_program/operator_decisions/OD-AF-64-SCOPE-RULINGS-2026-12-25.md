# DECISION - OD-AF-64 (AFS-W7-05) scope rulings

**Decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67).** The delegate took this decision first, under OD-AF-61.

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-64-SCOPE-RULINGS-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (points 2 and 4-10 of the consolidated list) |
| **Basis** | OD-AF-61 (delegation of decisions). |
| **Date** | 2026-12-25 |
| **Transcribed by** | AFS-W7-05-P205 recorder, on the instruction of the delegate. |

## Status

RATIFIED: decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67) ([record](./OD-AF-67-OPERATOR-RATIFICATION-2026-12-25.md)). The delegate took this decision first, under OD-AF-61, on 2026-12-25. Publication of this record is not evidence.

## Option taken

Points 2 and 4-10 of the consolidated list, each by the recommended reading stated there:

| Point | Ruling (wording of the consolidated list) |
| --- | --- |
| 2 | OD-AF-56: the acceptance of the seven EDER rows and DF-040 is in effect although PR 2311 was merged by the guard, not by the Operator (open point DF-176 (b), needed before the M3 pin). |
| 4 | HRN-08: partial coverage of AFTER_LLM_INFERENCE is outside the frozen row scope. |
| 5 | CTR-04: row scope as in the matrix (lines 738-747). |
| 6 | REG-04: scope is the five allowlists of the REG-04 inventory. |
| 7 | REG-09: OD-AF-41 ruling 1 applies to REG-09 as well. |
| 8 | DEBT-02 and DOC-06: the X-1 exclusion of OD-AF-35 O9 holds at the final candidate. |
| 9 | PLG-08: the Q-RW-19 exception for the UPGRADE part stays. |
| 10 | COMPAT-X: acceptance by name of `intergrax/integrations/contracts/document_parser.py` as a heuristic hit (method name `translate_audio`; precedent OD-AF-49 point 4). |

## Reason

Each is the recommended reading stated in the consolidated list, which OD-AF-61 tells the delegate to take. Point 2 closes DF-176 (b).

## Limits

- No technical criterion, required check, prepush, review, publication, guard or branch protection is bypassed or weakened.
- A security defect or a required test is never downgraded for speed.
- No PASS is stated before its positive run.
- The auditor's verdicts are not overridden.
- A merge that the merge guard reserves to the Operator's own action stays with the guard.
- Each ruling fixes scope only: no verdict, no PASS, no RESIDUAL beyond what the point says.
- Points 1 and 11 are not decided here (they bind to the new G2 and M3 SHAs).

## Delegate's note (not part of the decision)

This record does not change the delivery specification. Its section 1.8a rule 3 still reads "Silence, or a general order to work autonomously, is not a ratification" and still lists the reserved decisions as not delegated.
