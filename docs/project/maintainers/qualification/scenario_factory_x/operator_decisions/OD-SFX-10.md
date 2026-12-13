# OD-SFX-10 - One-way edge SFX to SEF-X

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-10 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **DECIDED - OPERATOR CHAT ANSWER, 2026-12-13** |
| **Provenance** | The Operator's chat answer of 2026-12-13 to the [entry decision package](../SFX_ENTRY_DECISION_PACKAGE.md) (section 4, group B): "accept as recommended". Recorded by an agent session as an English rendering. The package (section 1) sets this answer as the form of the decision. No agent wrote an `Approved:` line and no delegation record applies. |
| **Text answered** | Package at merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6` (pull request #1898), blob `de69d96e846c4fc5c9215d5d156aa22a4136aebc` |

## Question

Does SFX consume SEF-X through a one-way edge, as a named intake consumer?

## Decision

Yes. The edge is one-way: SFX consumes SEF-X, and SEF-X does not depend on SFX. SFX is a named intake consumer. Human submission stays.

## What this does not do

- Does not register SFX on the SEF side (C-SEF-01, OD-SEF-07); that stays with the SEF owner.
- Does not meet GATE-SEF-CONSUME, whose other conditions stay open.
- Opens no gate, changes no architecture and authorizes no SFX implementation.
