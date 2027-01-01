# Operator decision request - EC publication

Draft. Nothing is activated. `G2`, `FCS` and `M3` stay where the ladder records them; no decision below moves them.

Today the held-path guard refuses the EC head (phase `FREEZE_HOLD`, exit 1). 181 held paths differ: A 33, B 17, C 131. The frozen tree `intergrax/runtime/execution` does not differ.

| No. | Decision | Permits | Without it |
| --- | --- | --- | --- |
| 1 | Change `phase` from `FREEZE_HOLD` to `POST_FREEZE` in `held_path_freeze.v1.json` (protected file). | The guard reads exception records. Alone it allows no path. | No EC product change reaches `development`. |
| 2 | Approve or reject each of the nine `ARCHITECTURE_REOPEN_DRAFT_*.md` records. | The named Class C group may go to recertification and audit. | That group is not published. |
| 3 | After recertification and independent review, accept each exception record (HPX-0001 to HPX-0013) with its approval file. | The guard admits exactly the listed blobs. | The listed paths stay refused. |
| 4 | Decide how the EBH-7 identity rule from `M3` applies: the policy says `executable_identity_violations(M3, HEAD)` must be empty, which published product changes are not expected to satisfy (not run). Options: a new execution pin after requalification, or an explicit post-freeze reading that covers excepted paths. | A consistent publication gate. | Publication has two rules that cannot both be met as written. |
| 5 | Confirm that publication needs no re-freeze. The policy updates the freeze record after an explicit re-freeze; the EC Specification says EC moves no rung. | A single end state for the reopened surfaces. | The Class C records have no closing step. |

**What the policy does not admit.** No change was found that the policy forbids outright: each can be filed as A, B or C. Not admissible **today**: all 181 paths. Points the audit must settle: three `getattr` reads added in `intergrax/` (forbidden only as architecture dispatch); evolved public contracts carry no new version marker, which the policy requires; breaking changes (record tools, transport builders, topic names) need the deprecation and migration text the policy asks for.

**Recommendation.** Take decision 1 only after a publication branch exists and decisions 4 and 5 are answered. Approve reopens group by group, IDENTITY first because others depend on it. Before approving GOVERNANCE_BOUNDARY and MESSAGING, require the missing independent checks. Publish with a merge commit, so the qualified candidate stays an ancestor of `development`.
