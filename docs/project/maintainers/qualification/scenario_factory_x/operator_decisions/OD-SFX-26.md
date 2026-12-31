# OD-SFX-26 - Independent sessions play the roles of external people

| Field | Value |
|---|---|
| Decision ID | OD-SFX-26 |
| Stage | Stage 2, implementation (delivery specification section 3.4) |
| Status | `RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)` |
| Provenance | Chat message of the Operator of 2026-12-29 in the session that runs the campaign, recorded here as an English rendering. No agent wrote an `Approved:` line. |
| Tasks | SFS-W0-01, SFS-W0-04, SFS-W5-05 and every other task that would use an external person as participant, observer or evaluator |

## Facts

- The order of 2026-12-26 that started the campaign forbade simulating real usability studies. The delivery specification 1.1 therefore made usability round 0 (SFS-W0-01) and the PF-3 walkthrough (SFS-W0-04) wait for real people.
- Usability round 0 holds back the Studio web client (SFS-W4-02) and the cockpit of SFS-W4-03.

## Decision (English rendering of the operator's instruction)

Running the roadmap autonomously does not include engaging external people and participants. Separate sub-sessions take their roles: such tests, checks and analyses are simulated by starting independent sub-sessions, which return a result that the campaign then takes into account.

## How it is applied

1. The decision replaces the earlier instruction only for the roles of external people: usability participants, moderators and observers, the walkthrough of PF-3, and tests, checks and analyses by outsiders.
2. A session in such a role has not worked on the object it judges. It receives what the role would receive and never the expected answer, a planted error or GEN content. A different session scores the result.
3. Every result carries the label `SIMULATED` and names the roles, the version of the object and the limits. It is never presented as a study with people. Times and questionnaire scores of sessions are reported but not compared with human targets. Which usability targets bind simulated rounds is decided in OD-SFX-07; the acceptance of SFS-W5-05 stays open until then. Proposal for that decision: task success, critical defects and exposed secrets bind; times and SUS are reported only.
4. Findings are handled like all others: severity, screen, fix, re-test (usability protocol, sections 7 and 10).
5. The words "with real participants" in [OD-SFX-22](OD-SFX-22.md) and its statement that PF-3 and round 0 are never simulated are superseded for the roles of point 1. The rest of OD-SFX-22 stays. In F-04 of [OD-SFX-ROADMAP-ACCEPTANCE](OD-SFX-ROADMAP-ACCEPTANCE.md) only the performer of PF-3 changes: an independent session instead of the Operator. Its object, the published IDE Toolkit v0, and the recorded result stay required.
6. The delivery specification (revision 1.2), the roadmap (amendment A3), the usability protocol and the registers follow this decision.

## What this does not do

- It signs nothing and approves nothing. Reserved decisions, signatures, approvals by a named human inside the product (OD-SFX-17, OD-SFX-18) and the HO-2 submit stay with people.
- It opens no gate, sets no OD-SFX-07 target and changes no custody rule of the GEN set.
- It does not lower the number of rounds, participants, tasks or severity rules.
