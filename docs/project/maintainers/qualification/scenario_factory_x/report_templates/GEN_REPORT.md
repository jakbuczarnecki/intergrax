<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# SFS-W5-04 sealed generalization evaluation report (template)

**TEMPLATE - NOT RUN.** This is not a decision, a signature, evidence or a verdict. `NOT PRODUCTION`.
Values and evidence links are filled only from a real run at a pinned SHA, by the party named below. An unobserved value stays `INSUFFICIENT_EVIDENCE`, never a pass.

Block: SFS-W5-04 and rules 1.8.7 in the [delivery specification](../../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md). Filled only by the independent evaluator, after the reveal. Nothing about the set content is written here before that.

## Run identity

Filled by: the independent evaluator (did not implement the factory).

| Field | Value |
| --- | --- |
| Qualification SHA | NOT RUN |
| Run id and run date | NOT RUN |
| Environment (MS-2) | NOT RUN |
| Operator of the run | NOT RUN |
| Evaluator (independent of implementation) | NOT RUN |
| Seal digest | NOT RUN |
| Recomputed digest | NOT RUN |
| Reveal SHA | NOT RUN |

## Acceptance

| # | Requirement | Value | Evidence link |
| --- | --- | --- | --- |
| 1 | Restricted custody held until the reveal; any exposure recorded | NOT RUN | |
| 2 | Recomputed digest equals the seal (a mismatch invalidates the evaluation) | NOT RUN | |
| 3 | The evaluator did not implement the factory | NOT RUN | |
| 4 | No tuning before the reveal; no GEN-specific template, prompt, fixture, keyword list or special case | NOT RUN | |
| 5 | SFS-W5-05..07 and their repairs finished before the reveal | NOT RUN | |
| 6 | SFS-W5-02 and SFS-W5-03 accepted before this evidence counts | NOT RUN | |
| 7 | OD-SFX-07 signed for G-1..G-5 before the reveal | NOT RUN | |
| 8 | Every GEN problem reported, including failures | NOT RUN | |
| 9 | GEN and REF results, and the two engineering modes, reported separately | NOT RUN | |
| 10 | Any factory change after the reveal: full GEN set and REF-1..3 run again, superseded results kept | NOT RUN | |
| 11 | AUTO-10 comparison handed to SFS-W5-06 record without a factory change | NOT RUN | |

## Per problem (at least five rows, one per problem and mode)

| Problem | Mode | Verdict | G-1 | G-2 | G-3 | G-4 | G-5 | Evidence link |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | |

## Aggregate against targets

| Metric | OD-SFX-07 target | Value | Met | Evidence link |
| --- | --- | --- | --- | --- |
| G-1 reuse ratio | NOT SIGNED | NOT RUN | NOT RUN | |
| G-2 manual interventions | NOT SIGNED | NOT RUN | NOT RUN | |
| G-3 first-pass generation success | NOT SIGNED | NOT RUN | NOT RUN | |
| G-4 rework | NOT SIGNED | NOT RUN | NOT RUN | |
| G-5 time and cost per stage | NOT SIGNED | NOT RUN | NOT RUN | |

## Verdict

Verdict values: `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`. Only `PASS` is a pass.

| Field | Value |
| --- | --- |
| Verdict | NOT RUN |
| Judged by (independent evaluator) | NOT SIGNED |
| Date | NOT SIGNED |
