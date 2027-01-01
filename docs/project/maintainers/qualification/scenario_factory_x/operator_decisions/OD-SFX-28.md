# OD-SFX-28 - The door a record was made through

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-28 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)**; applies to the isolated SFX integration branch and reaches `development` only with the publication of the SFX product |
| **Provenance** | Chat message of the Operator of 2027-01-01, recorded by an agent session as an English rendering: "I approve the whole list". The first item of that list was option A below. No agent wrote an `Approved:` line. |
| **Tasks** | SFS-W4-01, SFS-W4-02 |
| **Basis** | [PARITY_DOOR_FIELD.md](../decision_drafts/PARITY_DOOR_FIELD.md), option A |

## Decision (English rendering of the operator's instruction)

Records keep the door they were made through. For PC-4 of [ADR-SFX-004](../../../../technical/adr/entries/2026-11-12/ADR-SFX-004.md) the door is an input of the operation:

1. With the same door value the results, the stored records and the lifecycle transitions are byte-equal, digests included, whichever door carried the call.
2. Between two doors only the door members (`door`, `source_door`) and the digests that follow from them differ. An identifier computed from such a digest (a job, a safety report, a decision) differs with it.

## How it is applied

- ADR-SFX-004 and rule CF-2 of the [canonicalization design](../design/SFX_CANONICALIZATION.md) state it.
- `tests/parity/test_pc4_semantics.py` and `tests/parity/test_pc4_web.py` check both points for every operation. Tests prove that a difference with another cause still fails.

## What this does not do

- Accepts no other difference between the doors. The two platform answers of [OD-SFX-27](OD-SFX-27.md) stay the only other deviation.
- Changes no contract, records no gate as met and accepts no task.
