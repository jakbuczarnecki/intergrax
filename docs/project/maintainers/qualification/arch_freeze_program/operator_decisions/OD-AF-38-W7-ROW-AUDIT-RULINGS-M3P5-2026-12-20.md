# DECISION - OD-AF-38 (AFS-W7-16) W7 row-audit rulings and the code/test package before the M3^5 re-pin

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-16 (last code/test change before the M3^5 re-pin; also serves AFS-W7-05 CFG rows and AFS-W7-06) |
| **Basis** | Decision source: Operator chat 2026-12-20T20:47Z. Question (Polish, verbatim): "Czy zatwierdzasz „1–8 A”, z punktem 8 rozszerzonym o poprawki CONFIG-X i nowy pin M3⁵?" Answer (verbatim): "tak". Precedent: [`OD-AF-37-W7-FINAL-PACKAGE-G2-FCS-M3-REPIN-2026-12-20.md`](./OD-AF-37-W7-FINAL-PACKAGE-G2-FCS-M3-REPIN-2026-12-20.md). |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-16 implementer, on the orchestrator's instruction |

## Status

RATIFIED (all eight rulings, option A): Operator chat decision 2026-12-20T20:47Z, answer verbatim: "tak". Publication of this record is not evidence.

## Rulings (all option A)

1. **ProofReceipt** (FRZ-TRC-06, FRZ-OWN-01; EDER-F-0152, DP-05, A4-039): the two ProofReceipt models stay as distinct documented names (`intergrax/contracts/execution_evidence/receipt.py`, `intergrax/proofs/receipts/contracts.py`). The provenance fields (source revision, dirty state, environment fingerprint) are an X-1 limitation of FRZ-TRC-06. Docs only.
2. **Q-WA-10** (FRZ-BND-04): the five `_DEMO_PROOF_EXCEPTIONS` modules in `test_wa_integrations_shared_leakage.py` stay a named exception. Docs only.
3. **A8-022 MCP-SERVER-X** (FRZ-BND-06): outside FRZ-BND-06, recorded as a limitation. Docs only.
4. **OWN-02**: the 111 contract-census groups are classified as distinct responsibilities by a classification record (no `_RATIFIED` change). Docs only. Corrected by OD-AF-41 ruling 8 for the 11 S1 same-name class pairs (accepted duplicates, not distinct responsibilities); this ruling stands for the other groups.
5. **R10 StepRetryBudget** (FRZ-REL-02, FRZ-REL-07): an independent mechanism, owner record. Docs only.
6. **R14, per entry**: PDC-D7-R006, D7-R007, D7-R008 and D8-R010 are each outside the frozen scope (DEBT-04, DEBT-05). Docs only.
7. **PRD-12 owner**: part A belongs to ARCH-FREEZE, part B to PROD-Q (checklist l.95). Docs only.
8. **One code/test package (AFS-W7-16)**, then the G2/R/FCS/M3^5 re-pin and a new section 1.8 checkpoint. Acceptance criteria are unchanged. Extended by the Operator with the CONFIG-X corrections and the new M3^5 pin.

## Code and test package (ruling 8)

- **REG-01/02/03 (Population E rollup)**: `tests/qualification/qual_x/_qual_x_population_e_rollup.py` and `test_qual_x_population_e_rollup.py` map every closed-world frozen invariant, every corrected blocker (P2 ingress entries, P3 Q06 recovery rows) and every gate family's negative test to an existing, collectable pytest node; an unmapped row, a missing negative test, a stale mapping or a node that is not collected fails closed, with negative controls. `CW-PLATFORM-FRZ-ROLLUP` leaves `REG_01_PLATFORM_BLOCKED` and becomes `EVIDENCE_REQUIRED`: the gate exists, and no execution evidence SHA is claimed here.
- **TEN-12**: `TENANT_X_DELTA_PIN_SHA` moves from `4ca3faaa` (M3') to `62568be1ca2cd33e0d5365ce842372a41a72ce04` (M3''''); the delta between the two is classified by the module's existing mechanism.
- **CONFIG-X (8 reds at M3'''', not known-red)**: the corrective-catalog fixture (CAT-01..07) registers its custom slug under the test-only registration policy scope that #2244 introduced, so the provider-layout guard stays intact; the two composition-root environment readers (`build_report_store_from_environment`, `build_owner_accounting_from_environment`, both taking an injectable `environ`) are classified INJECTABLE in the ambient-environment gate table, with no wildcard.

## Conditions

- The G2 candidate is the last non-docs commit of this branch; this record and the register row are the last (docs) commit. The re-pin of G2, R, FCS and M3^5 and the new section 1.8 checkpoint follow separately.
- Acceptance criteria are unchanged.

## Not decided here

ENTRY, CLOSED, any PASS claim and any qualification status.
