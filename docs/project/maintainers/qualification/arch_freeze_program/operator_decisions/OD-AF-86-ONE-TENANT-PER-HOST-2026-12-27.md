# DECISION - OD-AF-86 Operator's choice for the tenant-isolation fix package: one host serves one tenant

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-86-ONE-TENANT-PER-HOST-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (tenant-isolation fix package, PR 2361) |
| **Basis** | The Operator's answer in chat to the choice between option A and option B. |
| **Date** | 2026-12-27, Operator chat |
| **Transcribed by** | goal item AFS-W7-05-P354, on the orchestrator's instruction. The transcriber did not read the orchestrator session log; neither the question nor the answer is quoted verbatim. |

## Status

DECIDED BY THE OPERATOR (chat). Publication of this record is not evidence.

## Question

(A) one host serves one tenant, or (B) multi-tenant hosts.

## Answer

In substance: choose the recommended option, ask no questions, run the roadmap autonomously to the end.

## Applied

The recommended option was A.

- A host bound to a tenant refuses runs and API keys of another tenant (M1 host execution gate, M2 tenant authority refusal).
- Existing tests that asserted that a tenant-a host accepts tenant-b were changed; the list is in the description of PR 2361.

## Scope and limits

- The Operator did not name option A in words; A is what "the recommended option" resolved to.
- Not a PASS for any TEN row and no change of any row verdict.
- Not decided: any SHA, pin, ENTRY, admission, CLOSED, RESIDUAL, qualification statuses, specification text.
