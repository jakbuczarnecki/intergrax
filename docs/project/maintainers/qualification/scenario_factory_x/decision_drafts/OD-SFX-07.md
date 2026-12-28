<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# OD-SFX-07 - Targets for accuracy, G-1..G-5, M, AUTO and usability

**DRAFT - NOT SIGNED.** Prepared for the Operator. It decides nothing and is not a signature or evidence.

**Question:** which numbers must the reference and sealed-set runs reach?

**Sign when:** usability targets before SFS-W5-05; accuracy before SFS-W5-01; G-1..G-5 before the GEN reveal. Definitions: [SFX_METRICS.md](../design/SFX_METRICS.md).

Every value below is a **proposal from judgement**. No factory run has measured any of them.

| Target (proposal) | What the number means | Reason | Baseline still missing |
| --- | --- | --- | --- |
| Accuracy: 95% of fields exactly right on the REF-1 reference set | 1 field in 20 is misread; exceptions must still be routed 100% | High enough to be useful with human exception handling | SFS-W2-12 measurement |
| G-1 reuse ratio at least 50% | Half of the bindings are reused as is or configured | Shows a factory, not one-off code | Any GEN or REF factory run |
| G-2 manual interventions: median 0, at most 2 per problem | Human edits outside approval and answer steps | Two allows small fixes, not hand-building | Same |
| G-3 first pass: spec valid 80%, blueprint resolvable 80%, build conformant 60%, sandbox pass 50% | With 5-6 problems one problem moves a ratio by 17-20 points | Modest first bar, stricter at later stages only if data allows | Same |
| G-4 at most 3 improve loops; changed generated lines reported | Bounded rework | Matches a bounded run | Same |
| G-5, M-2..M-7, AUTO-01..12: report only | No pass or fail | Hard invariant H15: no price or SLA claim; no baseline | Runtime and cost measurements |
| M-8: idempotency violations 0 | An invariant, not a target to choose | Already required | None |
| Usability: first sandbox result 45 min (business), 20 min (engineer), task success 80%, SUS 75, 0 secrets, 0 critical defects | Protocol UM-01..UM-10 | Already proposed in the master plan and spec 1.8.8 | Round 0 is `NOT_RUN` |

**Options**

- A. Sign the table as proposed. Fast; accuracy and G are unmeasured guesses and may fail or be too easy.
- B. Sign usability now; sign accuracy after SFS-W2-12 is measured and G before the reveal, without sight of GEN. Later signature, better basis.
- C. Report only, no pass thresholds. GATE-SFX-FULL and W5-01 need the accuracy target, so this needs a requirement change.

**Recommendation (proposal):** B. Run round 0 first if it can be arranged; it is the baseline the register names for usability. After a target is signed it is not lowered to fit a result.

## Signature

| Field | Value |
| --- | --- |
| Option chosen | NOT SIGNED |
| Operator, date | NOT SIGNED |
