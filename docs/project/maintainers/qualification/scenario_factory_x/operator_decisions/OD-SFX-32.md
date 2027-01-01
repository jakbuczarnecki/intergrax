# OD-SFX-32 - Platform sandbox without outgoing traffic, and the start of Release 2

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-32 |
| **Stage** | Scenario Factory Release 1 (SFS-W2-06, SFS-W2-12) and Release 2 (start) |
| **Status** | **RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)** |
| **Provenance** | Chat message of the Operator of 2027-01-01, recorded by an agent session as an English rendering. No agent wrote an `Approved:` line. |
| **Basis** | [PLATFORM_SANDBOX_EGRESS](../decision_drafts/PLATFORM_SANDBOX_EGRESS.md), option A |

## What was asked and answered

The session asked for consent to a small change of the platform (`intergrax/`, its own pull request with an independent review) and to the use of e2b in Release 1 with synthetic data only, with the Operator's account and a cost limit. The Operator agreed, and told the session to lead the roadmap autonomously, to take the decisions itself and to move on to Release 2 without a break.

## Decision

1. The e2b adapter of the platform enforces a denial of outgoing traffic, reads it back from the provider and attests it. The file upload is repaired and a session can be destroyed.
2. The change is a pull request of its own against `development`, with an independent review before the merge.
3. e2b is used in Release 1 with reference and synthetic data only. Customer data does not go there.
4. Release 2 starts now, next to the remaining work of Release 1, with the tasks whose technical dependencies are met. They use synthetic data.

## What the Operator still provides

Before the first real run: the e2b account, the key as `INTERGRAX_E2B_API_KEY` in the environment (never in a file, an argument or a log), a template with Python 3.12 and the platform named by `INTERGRAX_E2B_TEMPLATE_ID`, and the amount of the cost limit. Until then no run is made at the provider.

## What this does not do

- Permits no other change under `intergrax/`; OD-SFX-24 keeps its own narrow scope.
- Settles none of OD-P-01 to OD-P-05, OD-P-07 and OD-P-09, and signs no decision reserved for the Operator.
- Accepts no task, and does not count a run at a test double as a run in the attested sandbox.
- Weakens no criterion and no gate.
