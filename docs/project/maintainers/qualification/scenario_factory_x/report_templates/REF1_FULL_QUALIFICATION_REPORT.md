<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# SFS-W5-01 REF1-FULL-BUSINESS-QUALIFICATION report (template)

**TEMPLATE - NOT RUN.** This is not a decision, a signature, evidence or a verdict. `NOT PRODUCTION`.
Values and evidence links are filled only from a real run at a pinned SHA, by the party named below. An unobserved value stays `INSUFFICIENT_EVIDENCE`, never a pass.

Block: SFS-W5-01 in the [delivery specification](../../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md). Everything of [REF1_ASSISTED_POC_REPORT.md](REF1_ASSISTED_POC_REPORT.md) plus three-way matching. Accuracy: [ACCURACY_RECORD.md](ACCURACY_RECORD.md).

## Run identity

Filled by: run operator; verdict by the independent evaluator.

| Field | Value |
| --- | --- |
| Qualification SHA | NOT RUN |
| Run id and run date | NOT RUN |
| Environment (MS-2) | NOT RUN |
| Operator of the run | NOT RUN |
| Evaluator (independent of implementation) | NOT RUN |

## Acceptance

| # | Requirement | Value | Evidence link |
| --- | --- | --- | --- |
| 1 | Every item of the SFS-W2-12 definition of done holds again | NOT RUN | |
| 2 | Three-way match: goods receipt required before a match is complete (`TWO_WAY_ONLY` never passes) | NOT RUN | |
| 3 | REF1-O-01..08 all `PASS` (8/8) with the receipt | NOT RUN | |
| 4 | Extraction accuracy at or above the OD-SFX-07 target | NOT RUN | |
| 5 | 100% of exceptions routed | NOT RUN | |
| 6 | Both engineering modes; only the agentic run counts for GATE-SFX-FULL | NOT RUN | |
| 7 | Negative tests pass: malformed PDF, duplicate invoice, injection in invoice text, budget overrun | NOT RUN | |
| 8 | Every generated agent contract has a non-production lifecycle | NOT RUN | |
| 9 | Stops at `ADMISSION_DOSSIER_READY`; admission dossier produced | NOT RUN | |
| 10 | Studio walkthrough and HTML report | NOT RUN | |
| 11 | ROI estimate, every number with a source reference | NOT RUN | |
| 12 | Tokens per invoice, p50 and p95 latency, cost per run | NOT RUN | |
| 13 | SFS-W2-10 is accepted before this evidence counts | NOT RUN | |
| 14 | OD-SFX-07 is signed for the accuracy target | NOT RUN | |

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
| Judged by (independent evaluator) | NOT SIGNED |
| Date | NOT SIGNED |
