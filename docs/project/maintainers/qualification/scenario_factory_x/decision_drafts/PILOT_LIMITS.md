<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Commercial pilot limits (no decision ID assigned yet)

**DRAFT - NOT SIGNED.** Prepared for the Operator. It decides nothing and is not a signature or evidence.

**Question:** what volume, duration and price limits apply to a commercial pilot?

**Sign when:** before any pilot is offered. Already fixed by design and code (`agents/scenario_factory/value/limits.py`, [pilot limits](../r2/SFX_R2_COMMERCIAL_PILOT_LIMITS.md)): LAB and not production, highest level L2, reference or synthetic data only, no writes to client systems, no production credentials, human submit, no self-service, no price stated. The design leaves volume, duration and price to the Operator.

The numbers in option A are **proposals from judgement**, with no measured basis.

| Option | Consequence |
| --- | --- |
| A. Small fixed pilot: one scenario, one client workspace, at most 4 weeks, a stated run or document cap, no price stated | Small exposure; cost and latency data appear before any offer |
| B. Operator sets other volume, duration and price | Needs cost data for an honest price; none exists yet |
| C. No commercial pilot yet | No external exposure; no commercial conversion observation (AUTO-12) |

Client data is outside every option; allowing it is a separate security decision.

**Recommendation (proposal):** C until SFS-W5-06 has measured cost per run, then A. Set the run cap from that measurement.

## Signature

| Field | Value |
| --- | --- |
| Option chosen | NOT SIGNED |
| Operator, date | NOT SIGNED |
