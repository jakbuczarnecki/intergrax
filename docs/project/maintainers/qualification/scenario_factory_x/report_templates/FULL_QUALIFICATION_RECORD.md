<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# SFS-W5-08 GATE-SFX-FULL record (template)

**TEMPLATE - NOT RUN.** This is not a decision, a signature, evidence or a verdict. `NOT PRODUCTION`.
Values and evidence links are filled only from a real run at a pinned SHA, by the party named below. An unobserved value stays `INSUFFICIENT_EVIDENCE`, never a pass.

Block: SFS-W5-08 and audit checks of section 4.3 in the [delivery specification](../../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md). Product certification has its [own record](PRODUCT_CERTIFICATION_RECORD.md).

## Run identity

Filled by: gate evaluator; certifier did not implement the factory.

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
| 1 | GATE-SFX-FULL green at a pinned SHA | NOT RUN | |
| 2 | SFS-W5-01..04 verified end to end in `AGENTIC_ENGINEERING` on Accepted and certified SEF-X mechanisms | NOT RUN | |
| 3 | HO-1..HO-7 green | NOT RUN | |
| 4 | Network restriction proven (C-SEF-02) | NOT RUN | |
| 5 | Scaffold-only runs not counted | NOT RUN | |
| 6 | Full qualification suite including the R2 adversarial suite green at that SHA | NOT RUN | |
| 7 | R1 and R2 traceability replay: 0 unmapped critical requirements | NOT RUN | |
| 8 | SEF-X consumption and grant evidence: no handoff bypass | NOT RUN | |
| 9 | Changed-since architecture audit: 0 new violations; manifest unchanged; no new authority | NOT RUN | |
| 10 | Re-bind of every completed post-freeze reporting wave recorded (ECAP, IIAC ACT-N11) | NOT RUN | |
| 11 | C-ECAP-01 resolved | NOT RUN | |
| 12 | OD-SFX-06, OD-SFX-09 and OD-ECAP-16 signed | NOT RUN | |

## Audit checks (spec section 4.3)

| # | Requirement | Value | Evidence link |
| --- | --- | --- | --- |
| 1 | A1: no scaffold-only run counted anywhere in the evidence | NOT RUN | |
| 2 | A2: every reference run has separate code and business verdicts | NOT RUN | |
| 3 | A3: certifier, GEN evaluator and GEN author did not implement the factory | NOT RUN | |
| 4 | A4: parity of Studio API, CLI, MCP and web proven at 100% | NOT RUN | |
| 5 | A5: no measured value without a run artifact at a pinned SHA | NOT RUN | |
| 6 | A6: the hard invariants of H11 hold over all qualification evidence | NOT RUN | |

## Verdict

Verdict values: `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`. Only `PASS` is a pass.

| Field | Value |
| --- | --- |
| Verdict | NOT RUN |
| Judged by (independent certifier) | NOT SIGNED |
| Date | NOT SIGNED |
