<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# SFS-W5-02 REF-2 API-to-API workflow report (template)

**TEMPLATE - NOT RUN.** This is not a decision, a signature, evidence or a verdict. `NOT PRODUCTION`.
Values and evidence links are filled only from a real run at a pinned SHA, by the party named below. An unobserved value stays `INSUFFICIENT_EVIDENCE`, never a pass.

Block: SFS-W5-02 in the [delivery specification](../../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md). Stub HTTP adapters only. Inclusion: [OD-SFX-08 draft](../decision_drafts/OD-SFX-08.md).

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
| 1 | 0 duplicates under retry | NOT RUN | |
| 2 | Schema drift detected | NOT RUN | |
| 3 | 100% reconciliation | NOT RUN | |
| 4 | Negative test: timeout | NOT RUN | |
| 5 | Negative test: 5xx storm | NOT RUN | |
| 6 | Negative test: unknown outcome | NOT RUN | |
| 7 | Negative test: tenant crossover | NOT RUN | |
| 8 | Idempotent delivery, retry and DLQ shown on stub adapters | NOT RUN | |
| 9 | No duplication of the SCENARIO-READINESS-X settlement reference (C-RDY-01) | NOT RUN | |
| 10 | The REF-2 suite passes | NOT RUN | |
| 11 | Both engineering modes run; only the agentic run counts for GATE-SFX-FULL | NOT RUN | |
| 12 | The scenario stops at `ADMISSION_DOSSIER_READY` | NOT RUN | |
| 13 | Every generated agent contract has a non-production lifecycle | NOT RUN | |
| 14 | SFS-W2-10 is accepted before this evidence counts | NOT RUN | |
| 15 | OD-SFX-08 and OD-SFX-07 are signed (an exclusion needs a roadmap amendment first) | NOT RUN | |
| 16 | Events per second and p95 latency | NOT RUN | |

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
