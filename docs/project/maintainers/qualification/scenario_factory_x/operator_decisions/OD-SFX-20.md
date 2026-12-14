# OD-SFX-20 - Handover of platform-owned findings

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-20 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **DECIDED - OPERATOR CHAT ANSWER, 2026-12-13** |
| **Provenance** | The Operator's chat answer of 2026-12-13 to the [entry decision package](../SFX_ENTRY_DECISION_PACKAGE.md) (section 4, group B): "accept as recommended". Recorded by an agent session as an English rendering. The package (section 1) sets this answer as the form of the decision. No agent wrote an `Approved:` line and no delegation record applies. |
| **Text answered** | Package at merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6` (pull request #1898), blob `de69d96e846c4fc5c9215d5d156aa22a4136aebc` |

## Question

How are findings handed over that SFX found but the platform owns?

## Decision

The handover is recorded now, in documentation. This record is the handover.

Source of every row: [gap analysis](../SFX_GAP_ANALYSIS.md), where the evidence and its date are. The findings were not checked again for this record.

| Finding | Subject | Owner |
|---|---|---|
| SFX-GAP-15 | Platform self-promotion seams S1-S6 | Agent Runtime Governance, PDC-X D1 and D6 |
| SFX-GAP-18 | The default JWT verifier accepts any token | `fastapi_core` |
| SFX-GAP-19 | Credentialed wildcard CORS in the `new-application` scaffold template | Scaffold |
| SFX-GAP-26 (F-01) | Cursor may apply `loading: explicit` rules by itself | agent-env tooling |
| SFX-GAP-27 (F-02) | Cursor finds each generated skill twice | agent-env tooling |

## What this does not do

- Fixes none of these findings, assigns no deadline and changes no document of the owners. SFX does not wait for them.
- Opens no gate, changes no architecture and authorizes no SFX implementation.
