# DECISION - OD-AF-86 the Operator delegated the tenant-isolation design choice; the orchestrator applied option A

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-86-ONE-TENANT-PER-HOST-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (tenant-isolation fix package, PR 2361) |
| **Basis** | The Operator's answer in chat to the choice between option A and option B. |
| **Date** | 2026-12-27T08:35:57Z |
| **Transcribed by** | goal item AFS-W7-05-P354, on the orchestrator's instruction. |

## Status

RELAYED BY THE ORCHESTRATOR from the Operator's chat (session c1bf33ea); not verified by the record writer. Publication of this record is not evidence.

## Question

(A) one host serves one tenant, or (B) multi-tenant hosts. The orchestrator recommended A.

## Answer (translated)

"Choose the recommended option, do not ask me questions, run the roadmap autonomously to the end."

## Applied by the orchestrator

The Operator delegated the choice and did not name option A. Option A (one host serves one tenant) was the orchestrator's recommendation and was applied by the orchestrator.

- A host bound to a tenant refuses runs and API keys of another tenant (M1 host execution gate, M2 tenant authority refusal).
- Existing tests that asserted that a tenant-a host accepts tenant-b were changed; the list is in the description of PR 2361.

## Scope and limits

- Not a PASS for any TEN row and no change of any row verdict.
- Not decided: any SHA, pin, ENTRY, admission, CLOSED, RESIDUAL, qualification statuses, specification text.

**Added 2026-12-27:** the Operator later confirmed option A (one host serves one tenant) in his own answer to a question naming it, at 2026-12-27T18:12:53Z: see [OD-AF-94](./OD-AF-94-ONE-TENANT-ONE-CI-SAME-PR-2026-12-27.md) point 1. The text above is unchanged.
