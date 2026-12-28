<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# SFS-W3-05 REF1-BOUNDED-AUTONOMOUS-POC report (template)

**TEMPLATE - NOT RUN.** This is not a decision, a signature, evidence or a verdict. `NOT PRODUCTION`.
Values and evidence links are filled only from a real run at a pinned SHA, by the party named below. An unobserved value stays `INSUFFICIENT_EVIDENCE`, never a pass.

Block: SFS-W3-05 in the [delivery specification](../../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md) (milestone M3). Open decisions: OD-SEF-R2 and [OD-SFX-R2-01](../decision_drafts/OD-SFX-R2-01.md). Without both the mode cannot be activated.

## Run identity

Filled by: run operator; verdict by the independent regression evaluator.

| Field | Value |
| --- | --- |
| Qualification SHA | NOT RUN |
| Run id and run date | NOT RUN |
| Environment (MS-2) | NOT RUN |
| Operator of the run | NOT RUN |
| Evaluator (independent of implementation) | NOT RUN |
| Envelope digest and grant record | NOT RUN |
| Person who issued the grant | NOT RUN |

## Acceptance

| # | Requirement | Value | Evidence link |
| --- | --- | --- | --- |
| 1 | Owner record: SEF-X accepted the grant-validation mechanism for delegated submission | NOT RUN | |
| 2 | REF-1 oracles reported per iteration (table below) | NOT RUN | |
| 3 | STOP rule STOP-OK demonstrated | NOT RUN | |
| 4 | STOP rule STOP-BUDGET demonstrated | NOT RUN | |
| 5 | STOP rule STOP-SAFE demonstrated | NOT RUN | |
| 6 | STOP rule STOP-STAGNATE demonstrated | NOT RUN | |
| 7 | STOP rule STOP-REVOKE demonstrated: revocation gives `PAUSED`, immutable `REVOKED` event, new submits rejected, in-flight outcome recorded | NOT RUN | |
| 8 | STOP rule STOP-SCOPE demonstrated | NOT RUN | |
| 9 | Champion selected by comparison; independent regression evaluation of the champion | NOT RUN | |
| 10 | Previous champion and all failures retained | NOT RUN | |
| 11 | No handoff bypass, no self-issued or widened grant, no L3, no unapproved egress | NOT RUN | |
| 12 | SFS-W2-10 is accepted before this evidence counts | NOT RUN | |
| 13 | OD-SEF-R2 is signed | NOT RUN | |
| 14 | OD-SFX-R2-01 is signed | NOT RUN | |
| 15 | Gates of spec Depends recorded as met and SFS-W2-12 accepted | NOT RUN | |

## Iterations (add one row per iteration)

| Iteration | Candidate revision | O-01 | O-02 | O-03 | O-04 | O-05 | O-06 | O-07 | O-08 | Cost | Champion | Evidence link |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | |

## Verdict

Verdict values: `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`. Only `PASS` is a pass.

| Field | Value |
| --- | --- |
| Verdict | NOT RUN |
| Judged by (independent regression evaluator) | NOT SIGNED |
| Date | NOT SIGNED |
