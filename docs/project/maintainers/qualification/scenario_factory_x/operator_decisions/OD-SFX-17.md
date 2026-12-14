# OD-SFX-17 - Doors that may record approvals

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-17 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **DECIDED - OPERATOR CHAT ANSWER, 2026-12-13** |
| **Provenance** | The Operator's chat answer of 2026-12-13 to the [entry decision package](../SFX_ENTRY_DECISION_PACKAGE.md) (section 4, group B): "accept as recommended". Recorded by an agent session as an English rendering. The package (section 1) sets this answer as the form of the decision. No agent wrote an `Approved:` line and no delegation record applies. |
| **Text answered** | Package at merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6` (pull request #1898), blob `de69d96e846c4fc5c9215d5d156aa22a4136aebc` |

## Question

Which doors may record approvals, and what may an API-key caller do?

## Decision

Any door may record an approval, but only with a human-attributable principal. API-key callers stay at L0 and L1.

## What this does not do

- Implements nothing. It binds the contracts of SFX-U01 and the units SFX-U06, SFX-U13 and SFX-U14.
- Opens no gate, changes no architecture and authorizes no SFX implementation.
