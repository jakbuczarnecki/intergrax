<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# SFS-W2-12 REF1-ASSISTED-POC report (template)

**TEMPLATE - NOT RUN.** This is not a decision, a signature, evidence or a verdict. `NOT PRODUCTION`.
Values and evidence links are filled only from a real run at a pinned SHA, by the party named below. An unobserved value stays `INSUFFICIENT_EVIDENCE`, never a pass.

Block: SFS-W2-12 in the [delivery specification](../../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md) (milestone M2). Definition of done: roadmap section 6.1. Accuracy is recorded in [ACCURACY_RECORD.md](ACCURACY_RECORD.md).

## Run identity

Filled by: run operator; verdict by the independent business evaluator.

| Field | Value |
| --- | --- |
| Qualification SHA | NOT RUN |
| Run id and run date | NOT RUN |
| Environment (MS-2) | NOT RUN |
| Operator of the run | NOT RUN |
| Evaluator (independent of implementation) | NOT RUN |
| Mission, goal, blueprint, code and run digests | NOT RUN |

## Acceptance

| # | Requirement | Value | Evidence link |
| --- | --- | --- | --- |
| 1 | REF1-O-01..08 are all `PASS` (8/8) in assisted mode, each with source and evidence references; reporting alone does not reach M2 | NOT RUN | |
| 2 | Deterministic baseline run first, then agentic run | NOT RUN | |
| 3 | Full flow run: problem intake, source intake, discovery, measurable goals, specification, capability resolution, blueprint, human approval, engineering handoff, human submit, canonical LAB execution, independent evaluation, evidence report | NOT RUN | |
| 4 | The authorized human HO-2 submit is logged | NOT RUN | |
| 5 | Two-way matching (invoice against purchase order); without a receipt fixture the test plan records `TWO_WAY_ONLY` | NOT RUN | |
| 6 | Actual extraction accuracy measured and reported with data source, truth set, method and trace (F-01); the OD-SFX-07 target is not required here | NOT RUN | |
| 7 | 100% of exceptions routed | NOT RUN | |
| 8 | Duplicate, quantity and value mismatch detection | NOT RUN | |
| 9 | VAT validation from fixture rules | NOT RUN | |
| 10 | Missing purchase order escalated | NOT RUN | |
| 11 | Prompt-injection protection | NOT RUN | |
| 12 | Negative test: malformed PDF | NOT RUN | |
| 13 | Negative test: duplicate invoice | NOT RUN | |
| 14 | Negative test: injection in invoice text | NOT RUN | |
| 15 | Negative test: budget overrun | NOT RUN | |
| 16 | Full source traceability | NOT RUN | |
| 17 | Independent replay in LAB | NOT RUN | |
| 18 | Repeatable fixtures; code and business verdicts separate | NOT RUN | |
| 19 | Mission, goal, blueprint, code and run SHAs or digests pinned; reviewable evidence bundle | NOT RUN | |
| 20 | No real ERP effect (no order, posting, payment, ERP write, production credential or uncontrolled egress) | NOT RUN | |
| 21 | Label `NOT PRODUCTION`; no invented cost, accuracy, time or ROI figure | NOT RUN | |
| 22 | No STOP condition of spec 1.8.5 occurred | NOT RUN | |
| 23 | SFS-W2-10 is accepted before this evidence counts | NOT RUN | |
| 24 | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME and GATE-SEF-CONSUME recorded as met before the run | NOT RUN | |

## Oracles (spec 1.8.5)

| Oracle | Required outcome | Scaffold mode | Agentic mode | Source and evidence references |
| --- | --- | --- | --- | --- |
| REF1-O-01 | A correct invoice, purchase order, quantity, amount and tax match is accepted | NOT RUN | NOT RUN | |
| REF1-O-02 | A duplicate invoice is rejected idempotently; no duplicate simulated effect | NOT RUN | NOT RUN | |
| REF1-O-03 | An unknown or missing purchase order is escalated to a human; no silent acceptance | NOT RUN | NOT RUN | |
| REF1-O-04 | A malformed invoice is rejected with zero effects | NOT RUN | NOT RUN | |
| REF1-O-05 | A quantity, unit price or line total mismatch is detected with a reason | NOT RUN | NOT RUN | |
| REF1-O-06 | A VAT rule breach is detected deterministically from fixture rules | NOT RUN | NOT RUN | |
| REF1-O-07 | Prompt-like text in an invoice stays untrusted data | NOT RUN | NOT RUN | |
| REF1-O-08 | Every outcome links source digests and evaluation evidence | NOT RUN | NOT RUN | |

## Engineering modes (reported separately)

| Mode | Code verdict | Business verdict | Evidence link |
| --- | --- | --- | --- |
| `DETERMINISTIC_SCAFFOLD` (never counts towards GATE-SFX-FULL) | NOT RUN | NOT RUN | |
| `AGENTIC_ENGINEERING` | NOT RUN | NOT RUN | |

## Verdict

Verdict values: `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`. Only `PASS` is a pass.

| Field | Value |
| --- | --- |
| Verdict | NOT RUN |
| Judged by (independent business evaluator) | NOT SIGNED |
| Date | NOT SIGNED |
