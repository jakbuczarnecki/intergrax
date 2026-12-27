# OD-SFX-23 - Replacement of the lost GEN set and simplified custody (PF-4)

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-23 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)**; takes effect when the Operator merges the change that adds this record |
| **Provenance** | Two chat messages of the Operator of 2026-12-27, recorded by an agent session as an English rendering: "Do not complicate this kind of matter so much. Simply copy it to the parent directory of the Intergrax application project", and "Commission the new set", in reply to a proposal that named the location, the read prohibition without a technical barrier and the weaker evidence. No agent wrote an `Approved:` line. |
| **Settles** | PF-4 (F-04; [OD-SFX-ROADMAP-ACCEPTANCE](OD-SFX-ROADMAP-ACCEPTANCE.md)) and the custody condition of SFS-W0-03 |

## Facts

- On 2026-12-27 the set sealed as `SFX-GEN-SEAL-01` was not at its recorded location; the whole folder was absent. A search by file name on drives `D:` and `E:`, in the user profile and in the recycle bin did not find it. Some cache, build and worktree folders were not searched completely. Who or what removed it, and when, is unknown.
- Whether anybody read the lost set before it disappeared is unknown. It was readable by every session on the machine.

## Decision (English rendering of the operator's instruction)

1. The lost set is retired. A new set, written by a new independent author, replaces it ([seal record](../SFX_GEN_SET_SEAL.md), `SFX-GEN-SEAL-02`).
2. The set is kept in the parent directory of the project, `D:\Projekty\sfx-gen-set\`, outside the repository and outside every agent worktree. The Operator is its custodian.
3. Restricted access means a rule, not a technical barrier: no agent in an SFX implementer, architect or orchestrator role opens, lists, copies, summarises or derives the content before the reveal in SFS-W5-04. For PF-4 and SFS-W0-03 this rule is the stated access restriction.

## Accepted consequence

Agent sessions run under the Operator's Windows account and are technically able to read the file. The digest proves integrity, not that nobody read it. The generalization result is therefore somewhat weaker evidence than one obtained with technically separated custody, and the report of SFS-W5-04 states this. The transcript of the author agent, and possibly the edit history kept by its tool, also contain the content on the same machine and fall under the same prohibition.

## What this does not do

- Changes no other GEN rule: the reveal only in SFS-W5-04 with the digest recomputed first, no tuning on GEN, the full re-run after a factory change and the recording of any exposure stay in force.
- Records no gate as met and settles neither PF-3 nor usability round 0.
- Publishes no SFX product change.
