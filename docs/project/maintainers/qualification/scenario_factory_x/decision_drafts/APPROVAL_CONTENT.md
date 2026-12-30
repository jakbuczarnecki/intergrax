<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# What an approval contains and how it ends

**DRAFT - NOT SIGNED.** Prepared for the Operator. It decides nothing and is not a signature or evidence.

**Question:** which of the five additions below become requirements of SCENARIO-FACTORY-X? They came out of usability round 0 and its re-tests (`SIMULATED`, [report](../SFX_USABILITY_ROUND_0_REPORT.md), among others UXF-R0-10 and UXF-RT-03) and out of the check of the Studio screens. No accepted contract has them, so an implementer may not add them alone.

**Today:** an approval is tied to one exact version and its digest. The Studio says openly that expiry, risk owner and total cost limit are not recorded and that an approval cannot be withdrawn. Autonomy grants are a separate record and already have expiry and withdrawal.

**Sign when:** before usability round 1 of SFS-W5-05, so that the round tests the final approval screen. An open answer blocks no other task.

| No. | Addition | Options | Recommendation (proposal) |
| --- | --- | --- | --- |
| 1 | Risk owner in the approval package | A. Optional name given by the requester, "not recorded" when empty. B. Required. C. Not recorded, as today | A. Older records stay valid, and the approver sees when nobody is named |
| 2 | Total cost limit of the scenario | A. Optional amount and currency, shown as "stated, not enforced". B. An enforced limit. C. Not recorded, as today | A. B needs metering of runs, which nothing composes today; a limit that only looks enforced would mislead |
| 3 | Withdrawal and expiry of an approval | A. An entitled person can withdraw with a reason; the approval stays in the history, and no new build, run or export starts on it. No automatic expiry. B. A with an expiry date. C. Neither, as today | A. A new version already needs a new approval, so an expiry date adds little for a sandbox product. A needs the agreement of the owner of the platform decision records |
| 4 | Names of the people entitled to approve | A. Shown to members of the same workspace. B. Only the number of entitled people. C. Not shown, as today | A. The requester otherwise does not know whom to ask. It needs a member read from the owner of Collaborative Work |
| 5 | Consequence of leaving a check out | A. The author states it for every check left out; it is shown at the question, on Test and to the approver. B. Studio derives it. C. Only the uncovered rule is listed, as today | A. A derived consequence would be a guess of Studio |

**Effect of a yes:** optional members in the accepted contracts, the same in Studio, IDE, CLI, MCP and API; older records keep their digests. Points 3 and 4 also wait for the named platform owners. **Effect of a no:** the screens keep saying "not recorded", and the related usability findings are recorded as deferred by the Operator with the reason.

## Signature

| Field | Value |
| --- | --- |
| Option chosen, points 1 to 5 | NOT SIGNED |
| Operator, date | NOT SIGNED |
