# OD-SFX-30 - Scope rules for Release 2

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-30 |
| **Stage** | Scenario Factory Release 2 (prepared, not started) |
| **Status** | **RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)** |
| **Provenance** | Chat message of the Operator of 2027-01-01, recorded by an agent session as an English rendering: "I approve the whole list". The list named the four points below by their numbers in the Release 2 draft. No agent wrote an `Approved:` line. |
| **Settles** | OD-P-06, OD-P-10, OD-P-11, OD-P-12 of the Release 2 draft |

## Decision (English rendering of the operator's instruction)

1. **OD-P-06.** Release 2 has a delivery specification of its own.
2. **OD-P-10.** The factory regenerates the eight existing scenarios, payment recovery first. The 13 scenario descriptions are taken over and led one by one. The regeneration starts at the beginning of Release 2; the scope of Release 1 does not change.
3. **OD-P-11.** A finding that cannot occur in the delivered configuration is recorded as a known limitation with the condition that reopens it. This never applies to security, tenant isolation or customer data.
4. **OD-P-12.** `TECHNICALLY COMPLETE, CUSTOMER VALUE NOT CONFIRMED` is a reported state only. It is not closure.

## What this does not do

- Leaves the other decisions of the draft open: OD-P-01 to OD-P-05, OD-P-07, OD-P-08 and OD-P-09.
- Starts no Release 2 work and publishes no specification. The specification enters `development` only through its own pull request, merged by the Operator.
- Changes no requirement, task or criterion of Release 1.
