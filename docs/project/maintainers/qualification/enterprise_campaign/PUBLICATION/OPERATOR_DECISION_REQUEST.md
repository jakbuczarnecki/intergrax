# Operator decision request - EC publication

Draft. Nothing is activated. `G2`, `FCS` and `M3` stay where the ladder records them; no decision below moves them.

At `d008cb682d` the held-path guard refused the EC head (phase `FREEZE_HOLD`, exit 1). Since 2027-01-01 the phase is `POST_FREEZE` (OD-AHE-01) and held paths without an approved exception stay refused. The exception drafts are numbered HPX-0002 to HPX-0014 (HPX-0001 is taken by Adaptive Harness). 181 held paths differ: A 33, B 5, C 143. The frozen tree `intergrax/runtime/execution` does not differ. These figures and all hashes belong to `d008cb682d`; the inventory and the exception drafts must be regenerated at the final candidate.

## Facts since the first draft

- Three audits of the publication groups are done (`INDEPENDENT_AUDIT_A.md`, `_B.md`, `_C.md`). They are AI sessions, not external audits. None reports a HIGH finding. They read code and ran no gate. No review record, approval or recertification follows from them.
- Identity rule: the policy demands that `executable_identity_violations(M3, HEAD)` is empty from `M3` on (`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md` lines 541, 565 and 574). Measured on 2027-01-01 by the campaign orchestrator: 9 paths on `development`, 342 on the candidate. An Operator decision is therefore needed (decision 4). This package does not weaken or reinterpret the rule.
- Installer texts: `MIGRATION_AND_ROLLBACK.md`. Sentences marked ECS-S5-42-FIXW or ECS-S5-42-FIXX must be checked after those packages merge.

## Decisions

| No. | Decision | Permits | Without it |
| --- | --- | --- | --- |
| 1 | Change `phase` from `FREEZE_HOLD` to `POST_FREEZE`: withdrawn, not a publication step. `development` made the switch under OD-AHE-01 on 2027-01-01. | Nothing to decide. | Nothing. |
| 2 | Approve or reject each of the ten `ARCHITECTURE_REOPEN_DRAFT_*.md` records (the tenth, PERSISTENCE_PROVIDERS, is new: the group moved to Class C). | The named Class C group may go to recertification and audit. | That group is not published. |
| 3 | After recertification and independent review, accept each exception record (HPX-0002 to HPX-0014) with its approval file. | The guard admits exactly the listed blobs. | The listed paths stay refused. |
| 4 | Decide how the EBH-7 identity rule from `M3` applies: the policy says `executable_identity_violations(M3, HEAD)` must be empty, and it is not (9 paths on `development`, 342 on the candidate). Options: a new execution pin after requalification, or an explicit post-freeze reading that covers excepted paths. | A consistent publication gate. | Publication has two rules that cannot both be met as written. |
| 5 | Confirm that publication needs no re-freeze. The policy updates the freeze record after an explicit re-freeze; the EC Specification says EC moves no rung. | A single end state for the reopened surfaces. | The Class C records have no closing step. |

**What the policy does not admit.** No change was found that the policy forbids outright: each can be filed as A, B or C. Not admissible **today**: all 181 paths. Points a review must settle: three `getattr` reads added in `intergrax/` (forbidden only as architecture dispatch); version markers for evolved public contracts, which the policy requires (partly delivered by ECS-S5-42-FIXX; some contracts have no version field); the deprecation entries for breaking changes (transport builders, worker constructor, record partition, topic names), whose migration texts now exist; the REL-5 question of the in-memory audit sink on production hosts.

**Recommendation.** Answer decisions 4 and 5 before the publication branch is merged. Approve reopens group by group, IDENTITY first because others depend on it. Approve GOVERNANCE_BOUNDARY, MESSAGING, LONG_RUNNING and PERSISTENCE_PROVIDERS only after the fix packages are merged and checked. Keep the group order of `MIGRATION_AND_ROLLBACK.md` section 1. Publish with a merge commit, so the qualified candidate stays an ancestor of `development`.

## Answers of the Operator, 2027-01-01

Recorded in `../OPERATOR_DECISIONS_2026-12-26.md` section 10. Decision 1: yes, in the publication pull request after qualification (OPD-143). Decision 2: all ten reopens approved (OPD-145). Decision 4: approved exceptions are not violations, `M3` unchanged (OPD-144). Decision 5: no re-freeze of the whole (OPD-145). Decision 3, the exception records, is still open and goes to the Operator with the evidence. Added 2027-01-02: the part of OPD-143 that changes the phase is moot, because `development` switched to `POST_FREEZE` under OD-AHE-01.
