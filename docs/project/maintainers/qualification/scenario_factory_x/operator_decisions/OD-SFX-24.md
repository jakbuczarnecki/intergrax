# OD-SFX-24 - Atomic create in the platform file storage and the approval grant of a LAB Studio host

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-24 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)**; applies to the isolated SFX integration branch and reaches `development` only with the publication of the SFX product |
| **Provenance** | Chat message of the Operator of 2026-12-27, recorded by an agent session as an English rendering: "Consent to both points", in reply to a proposal that named both points as below. No agent wrote an `Approved:` line. |
| **Tasks** | SFS-W4-03, SFS-W2-09 |

## Facts

- Collaborative work content needs `ConditionalObjectStorage.put_if_absent`. The platform publishes the contract, but no provider implements it, so a started Studio host stores no scenario.
- The enforcement gate denies every approval in a started host. `provision_operation_governance` writes a profile that requires a runtime side-effect request, which the decision-binding operation never sends.

## Decision (English rendering of the operator's instruction)

1. SFX adds `put_if_absent` to the platform's filesystem object storage, with tests, on the SFX branch. This is the agreement with the owner that section 1.8b of the delivery specification asks for, limited to this one operation.
2. The Studio host gets an explicit local administrator command that grants a named person the right to approve. The operation profile it writes, for the decision-binding operation only, does not require the runtime policy layer.

## What stays in force

- An approval needs a human-attributable principal ([OD-SFX-17](OD-SFX-17.md)); self-approval stays forbidden on gated transitions ([OD-SFX-18](OD-SFX-18.md)).
- Active membership, the authority grant and the workspace policy are still checked. The grant is never made at start-up or for a caller.

## What this does not do

- Covers no other change in `intergrax/` and no other operation without the runtime policy layer.
- Does not decide how a generated package runs outside the host process; that contract stays with the platform owner.
- Records no gate as met, publishes nothing before ARCH-FREEZE is recorded as CLOSED and grants no production use.
