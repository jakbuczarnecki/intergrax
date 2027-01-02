# OD-SFX-27 - Two answers of the platform MCP boundary

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-27 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)**; applies to the isolated SFX integration branch and reaches `development` only with the publication of the SFX product |
| **Provenance** | Chat message of the Operator of 2026-12-31, recorded by an agent session as an English rendering: "I accept the MCP deviation as recommended". No agent wrote an `Approved:` line. |
| **Tasks** | SFS-W4-01 |
| **Basis** | [MCP_PLATFORM_BOUNDARY.md](../decision_drafts/MCP_PLATFORM_BOUNDARY.md), option A |

## Decision (English rendering of the operator's instruction)

On the composed MCP door the platform answer is accepted in two cases, as a deviation from PC-2 and PC-4 of [ADR-SFX-004](../../../../technical/adr/entries/2026-11-12/ADR-SFX-004.md):

1. A call without a valid caller is answered with `MCP_PRINCIPAL_REQUIRED` instead of `sfx.policy.principal_required`.
2. A result above the platform limit of 1 MiB is answered with `MCP_RESULT_BOUND_EXCEEDED` instead of the result. The API still gives it; the CLI gives it for a local file only.

## How it is applied

- ADR-SFX-004 names both cases in an amendment, and the session guide of the IDE extension tells the user what they mean.
- `tests/parity/test_pc2_composed_mcp.py` requires exactly these two platform answers and compares every other refusal of an invalid input with the API.
- The basis lists what was measured after the decision: the size check runs after the tool, and two failure answers of the platform exist beside these two cases. This decision does not cover those two.

## What this does not do

- Accepts no other difference between the doors. The door name in the record digest ([PARITY_DOOR_FIELD.md](../decision_drafts/PARITY_DOOR_FIELD.md)) stays undecided. (Decided later, on 2027-01-01, in [OD-SFX-28](OD-SFX-28.md).)
- Changes nothing in `intergrax/`, records no gate as met and accepts no task.
