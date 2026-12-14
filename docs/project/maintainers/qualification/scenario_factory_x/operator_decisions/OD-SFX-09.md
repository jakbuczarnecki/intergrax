# OD-SFX-09 - Scope and rhythm of the post-freeze re-bind

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-09 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **DECIDED - OPERATOR CHAT ANSWER, 2026-12-13** |
| **Provenance** | The Operator's chat answer of 2026-12-13 to the [entry decision package](../SFX_ENTRY_DECISION_PACKAGE.md) (section 2, group A): "accept as recommended". Recorded by an agent session as an English rendering. The package (section 1) sets this answer as the form of the decision. No agent wrote an `Approved:` line and no delegation record applies. |
| **Text answered** | Package at merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6` (pull request #1898), blob `de69d96e846c4fc5c9215d5d156aa22a4136aebc` |

## Question

How often, and over what, is the ECAP/IIAC re-bind done after the freeze?

## Decision

Re-bind after every reporting wave: ECAP A1-A8 and D1-D6, with the product-path step ACT-N11.

## What this does not do

- Performs no re-bind and activates no IIAC stage.
- Opens no gate, changes no architecture and authorizes no SFX implementation.
