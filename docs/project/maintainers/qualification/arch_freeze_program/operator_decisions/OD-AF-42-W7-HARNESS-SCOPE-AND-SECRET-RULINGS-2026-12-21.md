# DECISION - OD-AF-42 (AFS-W7-05) W7 harness scope and secret rulings 1-9 (2D and option A)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (platform secret tool fix, declarative invoker governance and harness scope rulings before the M3^5 pin) |
| **Basis** | Decision source: Operator chat 2026-12-21. Question (Polish, verbatim): "Czy zatwierdzasz 2D oraz wariant A w punktach 1 i 3–9?" Answer (verbatim, Polish): "tak". Precedent: [`OD-AF-41-W7-PRE-PIN-SCOPE-RULINGS-2026-12-21.md`](./OD-AF-41-W7-PRE-PIN-SCOPE-RULINGS-2026-12-21.md). |
| **Date** | 2026-12-21, Operator chat |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (ruling 2 in variant D, all other rulings in option A): Operator chat decision 2026-12-21, answer verbatim: "tak". Publication of this record is not evidence.

## Rulings

1. **FRZ-SEC-03 (option A)**: the platform secret tools are fixed before the freeze. The raw secret value is not returned to the model or written to traces; the tools are bound to the runtime tenant; a configured secrets store does not enable them automatically. Accepted consequence: secrets stored earlier without a tenant prefix must be moved. Known limits: the model's own `put_secret` call message still contains the value it wrote; approvals bound to a digest lapse on process restart.
2. **Declarative invoker governance (variant D)**: PRODUCT without STRICT stays a supported configuration. Per-agent capability-grant governance of the declarative invoker is built for either fail-closed posture (PRODUCT or STRICT). `production_mode` and its other STRICT-only requirements (run budget, dependency admission, meaningful side-effect authorization) are unchanged.
3. **INV-17 (option A)**: the requirement covers the agent-turn surfaces of CE-01 section 5; every other model call is listed in the inventory.
4. **INV-4 (option A)**: the claim is limited to hash verification of the model input. A declared reconstruction level per request, which the roadmap asks for, is an explicit gap outside the freeze. This was presented to the Operator as the furthest-reaching narrowing.
5. **INV-23 (option A)**: vendor names are allowed in contracts; vendor SDK types are prohibited.
6. **Rows N (topology governance) and Y (unified circuit breakers) (option A)**: outside freeze scope, with a description of what does work.
7. **Rows T (inspection) and X (capability catalog) (option A)**: described as library capabilities; no host wires them.
8. **HARNESS evolution roadmap section 4 matrix (option A)**: the 32 non-closed rows are marked historical, not freeze scope.
9. **INV-30 (option A)**: explicit limits: no sandboxed parse or content scanner for RAG (file size limit only) and no visibility check in shared context (a reader sees all keys). The Operator accepts this residual risk for the freeze.

## Conditions

- Acceptance criteria are unchanged. Publication of this record is not evidence and no row is marked PASS by it.
- Rulings 3-9 are recorded here. The AFS-W7-05 branch already contains these document changes: the production gates threat table (section 40.7) states the INV-30 limits of ruling 9 and has a gate test, and the harness certification and roadmap notes listed in the PR. Rulings 3-9 are applied to the documents by the AFS-W7-05 change `afs-w7-05-od42-docs` (harness certification, CE-01 recertification, roadmap section 4, HARNESS-FINAL records, production gates threat table), not by a separate change.

## Not decided here

RB-2 activation, the G2, FCS and M3 pins, ENTRY, CLOSED, EDER statuses, any PASS claim and any qualification status.

## Record note (2026-12-21)

Ruling 8 names 32 non-closed rows in the section 4 matrix of the HARNESS evolution roadmap. That was the count before row N (runtime invariant service) was marked CLOSED (RI-01); the matrix now has 37 rows, of which 6 count as closed (A, I, N, Y, DS, DIAG) and 31 do not; criterion: a row counts as closed only if its status names CLOSED, FROZEN, QUALIFIED or ENTERPRISE and names none of PARTIAL, GAP, TARGET or OPTIONAL. Row AF ("FROZEN / PARTIAL") counts as not closed and is one of the 31. The ruling text above stays as given. This note changes no ruling and no status.

## Answer time note (2026-12-21)

The Operator's answer "tak" was given in chat at 2026-12-21T10:18:42Z (read from the session transcript, 2026-12-21); the basis gives no time. This note adds the time only and changes no ruling.
