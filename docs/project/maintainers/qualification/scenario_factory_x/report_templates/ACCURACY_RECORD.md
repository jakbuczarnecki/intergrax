<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Extraction accuracy measurement record (template)

**TEMPLATE - NOT RUN.** This is not a decision, a signature, evidence or a verdict. `NOT PRODUCTION`.
Values and evidence links are filled only from a real run at a pinned SHA, by the party named below. An unobserved value stays `INSUFFICIENT_EVIDENCE`, never a pass.

Used by SFS-W2-12 (F-01, measured, no target) and SFS-W5-01 (target of OD-SFX-07, see [draft](../decision_drafts/OD-SFX-07.md)). Block text: [delivery specification](../../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md). One record per engineering mode.

## Run identity

Filled by: run operator; checked by the independent evaluator.

| Field | Value |
| --- | --- |
| Qualification SHA | NOT RUN |
| Run id and run date | NOT RUN |
| Environment (MS-2) | NOT RUN |
| Operator of the run | NOT RUN |
| Evaluator (independent of implementation) | NOT RUN |
| Engineering mode | NOT RUN |
| Task (W2-12 or W5-01) | NOT RUN |

## Record

| # | Requirement | Value | Evidence link |
| --- | --- | --- | --- |
| 1 | Measured value (numerator, denominator, ratio) | NOT RUN | |
| 2 | Unit of measurement (field, document or decision) and matching rule | NOT RUN | |
| 3 | Data source (dataset id, version, digest) | NOT RUN | |
| 4 | Truth set (digest, author) | NOT RUN | |
| 5 | Measurement method (command, code SHA) | NOT RUN | |
| 6 | Traceability: per-case results linked to source digests | NOT RUN | |
| 7 | Failed and unread cases listed, none removed | NOT RUN | |
| 8 | OD-SFX-07 accuracy target (W5-01 only; unsigned target = `INSUFFICIENT_EVIDENCE`) | NOT RUN | |

## Verdict

Verdict values: `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`. Only `PASS` is a pass.

| Field | Value |
| --- | --- |
| Verdict | NOT RUN |
| Judged by (independent evaluator) | NOT SIGNED |
| Date | NOT SIGNED |
