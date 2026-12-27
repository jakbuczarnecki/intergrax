# OD-SFX-14 - SAST and dependency scanning

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-14 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **DECIDED - OPERATOR CHAT ANSWER, 2026-12-13** |
| **Provenance** | The Operator's chat answer of 2026-12-13 to the [entry decision package](../SFX_ENTRY_DECISION_PACKAGE.md) (section 2, group A): "accept as recommended". Recorded by an agent session as an English rendering. The package (section 1) sets this answer as the form of the decision. No agent wrote an `Approved:` line and no delegation record applies. |
| **Text answered** | Package at merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6` (pull request #1898), blob `de69d96e846c4fc5c9215d5d156aa22a4136aebc` |

## Question

Where are `semgrep`, `ruff S`, `pip-audit` and `npm audit` adopted?

## Decision

SFX-scoped jobs first, on generated packages and on the Studio web client. The global pull-request gates stay unchanged.

## Options and consequence (supplement of 2026-12-26)

| Chosen | Rejected | Consequence of the choice |
| --- | --- | --- |
| scans for SFX only, first | the global pull-request gates at once | the rest of the repository gets no new scans |

**Provenance:** the entry decision package listed no alternatives. An agent session put this row to the Operator in chat on 2026-12-26 and asked for confirmation; the Operator answered "I confirm the table" (English rendering). The supplement states options and consequence only; the decision of 2026-12-13 is unchanged.

## What this does not do

- Adds no job or dependency now. They belong to SFX-U10 and SFX-U17, after the entry gates.
- Opens no gate, changes no architecture and authorizes no SFX implementation.
