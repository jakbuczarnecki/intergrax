# OD-SFX-18 - Self-approval and dossier export

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-18 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **DECIDED - OPERATOR CHAT ANSWER, 2026-12-13** |
| **Provenance** | The Operator's chat answer of 2026-12-13 to the [entry decision package](../SFX_ENTRY_DECISION_PACKAGE.md) (section 4, group B): "accept as recommended". Recorded by an agent session as an English rendering. The package (section 1) sets this answer as the form of the decision. No agent wrote an `Approved:` line and no delegation record applies. |
| **Text answered** | Package at merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6` (pull request #1898), blob `de69d96e846c4fc5c9215d5d156aa22a4136aebc` |

## Question

Is self-approval allowed, and is dossier export a human decision?

## Decision

1. Self-approval is forbidden on gated transitions.
2. Dossier export needs a separate human decision.

## What this does not do

- The [gap analysis](../SFX_GAP_ANALYSIS.md) (OD-SFX-18 row) also recommends who that approver may be. The package text does not repeat it, so it is not part of this answer; it stays the source recommendation for the SFX-U01 contracts and SFX-U27.
- Opens no gate, changes no architecture and authorizes no SFX implementation.
