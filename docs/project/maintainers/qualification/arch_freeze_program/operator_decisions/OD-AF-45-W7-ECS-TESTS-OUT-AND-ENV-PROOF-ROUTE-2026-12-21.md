# DECISION - OD-AF-45 (AFS-W7-05) W7 ECS tests out of ARCH-FREEZE scope and proof route for service-dependent known reds (option A on both points)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-45-W7-ECS-TESTS-OUT-AND-ENV-PROOF-ROUTE-2026-12-21 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (known-red classification before M3, invariant I-8) |
| **Basis** | Decision source: Operator chat 2026-12-21. The Operator was offered two points and asked for option A on both. Answer (verbatim, Polish): "Zatwierdzam wariant A". Precedent: [`OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md`](./OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md). |
| **Date** | 2026-12-21, Operator chat |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (option A on both points): Operator chat decision 2026-12-21, answer verbatim: "Zatwierdzam wariant A". Publication of this record is not evidence.

## Rulings

1. **ECS enterprise campaign tests (option A)**: the 11 failing tests under `tests/qualification/enterprise_campaign/` (s5_30: 3, s5_31: 1, s5_32 dossier: 1, s5_32 ECS-S5-42 register: 5, s6_01: 1) are excluded from the ARCH-FREEZE scope (known-red class OUT). No ARCH-FREEZE row relies on them. They stay red and are registered openly as ECS debt. The Enterprise Campaign stays on HOLD.
2. **Service-dependent reds (option A)**: the tests that need Redis, Qdrant, Kafka, RabbitMQ, PostgreSQL or an Ollama embedding model (23 tests as counted when the ruling was given) are proven environmental by one GitHub workflow run after M3, with those services in containers on the GitHub runner and without secrets; the Operator merges the workflow file. This is an exception to the "no Docker" rule for that workflow only. Until that run the rows stay marked as not proven (`env_proof` PENDING). If a test fails although its service is up, it goes back to repair and M3 is repeated.

## Conditions

- Acceptance criteria are unchanged. Publication of this record is not evidence and no row is marked PASS or PROVEN-ENV by it.
- Ruling 2 proves nothing by itself: a row becomes PROVEN-ENV only after the workflow run has passed its nodes.

## Not decided here

FCS, M3, ENTRY, CLOSED, EDER statuses, any PASS claim and any qualification status. This decision does not ratify FCS, M3, ENTRY or CLOSED and does not accept unproven rows as proven.

## Answer time note (2026-12-21)

The Operator's answer was given in chat at 2026-12-21T15:48:13Z (as stated by the orchestrator).
