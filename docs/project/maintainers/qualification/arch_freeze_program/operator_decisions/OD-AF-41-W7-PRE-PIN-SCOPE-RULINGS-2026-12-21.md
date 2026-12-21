# DECISION - OD-AF-41 (AFS-W7-05) W7 pre-pin scope rulings 1-9 (option A)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-41-W7-PRE-PIN-SCOPE-RULINGS-2026-12-21 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (scope rulings before the M3^5 pin; record only, no code or test change) |
| **Basis** | Decision source: Operator chat 2026-12-21 (between 05:40Z and 06:24Z). The Operator was given nine questions, each with a recommended variant (option A). Answer (verbatim, Polish): "Zatwierdzam wszystkie decyzje w wariancie rekomendowanym". Precedent: [`OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md`](./OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md). |
| **Date** | 2026-12-21, Operator chat |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (all nine rulings, option A): Operator chat decision 2026-12-21, answer verbatim: "Zatwierdzam wszystkie decyzje w wariancie rekomendowanym". Publication of this record is not evidence.

## Rulings (all option A)

1. **FRZ-REG-01, FRZ-REG-02, FRZ-REG-03 scope**: the scope of these three rows is the QUAL-X closed-world catalog, the P2 ingress entries and the P3 Q06 recovery rows (the Population E rollup of OD-AF-38 ruling 8). Every other invariant is protected by its own FRZ row.
2. **FRZ-CMP-03, FRZ-REG-06**: the PDC-D5-R002 dataset-version debt (`GoldenDatasetAsset` carries a free-string version; `intergrax/runtime/architecture/evaluation_assets.py`) is out of scope of these rows.
3. **FRZ-PRD-07 / EDER-D-0070 (OD-HIST03-B)**: the item closes when the P2-C HTTP admission test (`tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`) passes at M3 with a committed log or JUnit, plus an independent audit. This ruling does not close the row and does not edit the EDER register.
4. **FRZ-CFG-01, FRZ-CFG-07**: the R21b `backend` selectors (rows 3, 7, 8 and 15-18 of `AFS_W7_D1_R21_RULING_RECORDS.md`) and the `UNTAGGED` reads (rows 3, 4, 6, 9, 11 and 19-21) are infrastructure endpoint or posture reads, not provider, vendor or model selection. This names row 3 explicitly: `INTERGRAX_KUBERNETES_URL` in `intergrax/runtime/capacity/production_adapters.py:109` (`resolve_kubernetes_backend`).
5. **FRZ-CTL-02**: `RetryBudget` in `intergrax/fastapi_core/execution/governance/contracts.py` is an independent mechanism and is not consolidated with the other budget or retry mechanisms.
6. **FRZ-HRN-07**: the DeepSeek audit text is withdrawn as a source. The disposition list in section 3 of `w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md` is accepted as the list for this row.
7. **FRZ-SEC-05**: one AW-7C PHYSQ replay is authorised on a GitHub Actions Ubuntu runner (a runner type the repository already uses; no new vendor). The workflow is added after M3 under the `.github/` allowlist. This supersedes OD-AF-28 R11 only as to authorisation. That the runner grants the network privileges the replay needs is not verified. The row stays OPEN until the replay passes.
8. **FRZ-OWN-02, the 11 S1 same-name class pairs**: the 11 groups of the contract census whose members share a class name in two modules (pattern S1 of `AFS_W7_D2_03A_OWN02_CENSUS_CLASSIFICATION.md`) are accepted duplicates, a named bounded exception. No increase: the frozen baseline of `tests/unit/architecture/test_rw_gates_contract_census.py` may only shrink. **Correction of OD-AF-38 ruling 4** for these 11 groups: they were classified there as distinct responsibilities; that is wrong, because ten have identical field sets and bodies and `ExecutionBoundaryExportProfile` differs only in its docstring and field descriptions. OD-AF-38 ruling 4 stands for the other groups. The 11 pairs (paths under `intergrax/`; census group number in brackets):
   1. [6] `OrchestrationRuntimeSettings`: `applications/_shared/orchestration_wiring.py` and `runtime/execution/host_orchestration_planner_classifier_wiring.py`.
   2. [7] `OrchestrationWiringContext`: `applications/_shared/orchestration_wiring.py` and `runtime/execution/host_orchestration_planner_classifier_wiring.py`.
   3. [11] `ApplicationSecurityProfile`: `applications/contracts/environment_profile/sub_profiles.py` and `contracts/host_profile_slices.py`.
   4. [13] `ContextProfile`: `applications/contracts/environment_profile/sub_profiles.py` and `contracts/host_profile_slices.py`.
   5. [14] `EvaluationProfile`: `applications/contracts/environment_profile/sub_profiles.py` and `contracts/host_profile_slices.py`.
   6. [15] `ExecutionBoundaryExportProfile`: `applications/contracts/environment_profile/sub_profiles.py` and `contracts/host_profile_slices.py` (docstring and field descriptions differ; fields, types and defaults are the same).
   7. [16] `GuardrailProfile`: `applications/contracts/environment_profile/sub_profiles.py` and `contracts/host_profile_slices.py`.
   8. [17] `OrchestrationProfile`: `applications/contracts/environment_profile/sub_profiles.py` and `contracts/host_profile_slices.py`.
   9. [18] `SandboxIsolationRef`: `applications/contracts/environment_state.py` and `contracts/task_environment_state.py`.
   10. [19] `WorkspaceIsolationRef`: `applications/contracts/environment_state.py` and `contracts/task_environment_state.py`.
   11. [35] `ExecutionBudgetReservationGrant`: `contracts/execution_budget_ledger_port.py` and `runtime/execution/budget/models.py`.
9. **FRZ-TYP-02**: the 92 `Any` occurrences in `intergrax/contracts` (measured by `scripts/maintenance/measure_frozen_contract_typ.py`; per-site inventory in `AFS_W7_D2_04_TYP_RECORD.md` section 2) are the accepted ratcheted ceiling: the count may not rise.

## Conditions

- Acceptance criteria are unchanged. Publication of this record is not evidence and no row is marked PASS by it.
- Ruling 3 does not close FRZ-PRD-07 or EDER-D-0070; ruling 7 does not run the replay; ruling 8 does not change the census baseline file or `_RATIFIED`.
- The `.github/` workflow of ruling 7 is a separate change after M3, not part of this record.

## Not decided here

RB-2 activation, the G2, FCS and M3 pins, ENTRY, CLOSED, EDER statuses, any PASS claim and any qualification status.

## Answer time note (2026-12-21)

The Operator's answer "Zatwierdzam wszystkie decyzje w wariancie rekomendowanym" was given in chat at 2026-12-21T06:24:01Z (read from the session transcript, 2026-12-21); this replaces the window "between 05:40Z and 06:24Z" in the basis. This note adds the time only and changes no ruling.
