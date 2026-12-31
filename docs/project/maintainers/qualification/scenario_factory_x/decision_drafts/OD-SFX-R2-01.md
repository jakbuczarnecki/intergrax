<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# OD-SFX-R2-01 - Bounded autonomy envelope

**DRAFT - NOT SIGNED.** Prepared for the Operator. It decides nothing and is not a signature or evidence.

**Question:** is the autonomy envelope as implemented the model under which SFX may run bounded-autonomous missions at L2?

**Sign when:** together with the SEF owner's OD-SEF-R2; both are needed before SFS-W3-05. `OD-SFX-R2-01` is a proposed ID. Design: [mission spec](../r2/SFX_R2_AUTONOMOUS_MISSION_SPEC.md).

The envelope bounds (`agents/scenario_factory/autonomy/contracts.py`): tenant, mission, goal digest, blueprint digest, approval reference, delegation grant reference, maximum iterations, maximum parallel candidates, cost budget, deadline, allowed assets, allowed effect classes, egress denied by default, stop on stagnation. A recorded grant is not widened or renewed; only a human records it; no L3.

| Option | Consequence |
| --- | --- |
| A. Adopt, with the SEF package | Enables SFS-W3-05 once SEF-X accepts the grant validation |
| B. Amend (name the bounds to add or tighten) | Code and tests change before W3-05 |
| C. Reject | No bounded-autonomous mode; M3 and criterion N3 cannot be met without a requirement change |

Known limit: no record says who wrote the envelope. `proposed_by` is what the caller declares. SFX refuses the approver who authored the blueprint or opened the mission (both read from stored records), but it cannot detect that the approver also wrote the envelope. Closing it needs a stored, authenticated envelope proposal; decide in option A or B whether it is required before activation.

Signing does not switch the mode on: the policy still refuses `BOUNDED_AUTONOMOUS` (`agents/scenario_factory/services/policy.py:32-33`) until it is activated by the task.

**Recommendation (proposal):** A, signed together with OD-SEF-R2, so both sides accept one grant contract. See also the [token risk](IDE_AGENT_WITH_HUMAN_TOKEN.md): a grant recorded with a human token is only as good as who holds the token.

## Signature

| Field | Value |
| --- | --- |
| Option chosen | NOT SIGNED |
| Operator, date | NOT SIGNED |
