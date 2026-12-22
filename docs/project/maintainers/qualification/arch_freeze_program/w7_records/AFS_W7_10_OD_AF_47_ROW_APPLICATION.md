# AFS-W7-10: application of OD-AF-47 to rows FRZ-DEBT-04, FRZ-SEC-09, FRZ-HRN-01, FRZ-HRN-02 and B6

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10). Date: 2026-12-22.

Ruling record: `docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md` (written in a separate change). M3 = `026479a835588a281517cf302e390e6770b725bc`.

This record applies rulings. It gives no PASS verdict, moves no row status, changes no requirement, acceptance criterion or exception status, and does not touch the EDER register. Every row below needs a fresh independent audit.

Update 2026-12-22 (OD-AF-48): M3 `026479a8` is not final. Every piece of evidence taken there and named below (probe results, replay, audit verdict, statements about the code) is observed at 026479a8, to be repeated at the new M3.

## FRZ-DEBT-04

- **Ruling 1:** the 15 partially met PDC items are out of the ARCH-FREEZE scope; their return conditions stay (they include PDC-D2-R005 and PDC-D1-R018).
- **Changed:** checklist row FRZ-DEBT-04 (evidence cell); [`AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md`](AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md) section "OD-AF-47 ruling 1" (the 15 ids with source and return condition); note under `PDC_DEBT_REGISTER.md` section 13; re-audit record section 8; row-closing record header.
- **Evidence:** `platform_domain_completeness/PDC_DEBT_REGISTER.md` section 13; `PDC_EXCEPTION_REGISTER.md` EX-D2-03 and EX-D1-06.
- **Limits:** scope only. The items stay `PARTIAL` and are not completed.
- **Auditor still confirms:** (1) the ruling record quotes ruling 1 and its enumeration equals the 15 ids of the dispositions list (the list was assembled from the two registers above); (2) no other partially met item inside the frozen scope is left, in particular PDC-D6-R024 (debt register section 6, F-D6-10, kept `PARTIAL`; `EX-D6-05` open without rating), which is not among the 15; (3) the EDER freeze counters at the audited tip show PARTIAL 0 (the class-P reason of the re-audit, outside this change).

## FRZ-SEC-09 (part A)

- **Ruling 2:** automatic retention works only in the Legal and Local Workspace hosts and memory cleanup is wired nowhere; accepted as an explicit limitation, guarded by the test that a STRICT production host has no artifact store without retention.
- **Changed:** checklist row FRZ-SEC-09; re-audit record section 8; row-closing record header.
- **Evidence:** `tests/unit/architecture/test_afs_w3_23_serving_classification.py::test_no_strict_production_host_composes_an_artifact_store_without_retention`; `docs/project/capabilities/architecture/ARTIFACT_LIFECYCLE.md` (library behaviour and declared exceptions); `AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md`; `register_memory_retention_sweep_task` (`intergrax/memory/retention_sweep.py`) declared NOT_COMPOSED.
- **Limits:** the guard is a static check over hosts whose `host/main.py` uses `StrictProductionAsgiPlaceholder`; it does not wire retention or memory cleanup elsewhere. The retention period decision (D-04) stays open.
- **Return conditions:** the ruling adds none; the PDC-D8 reopen conditions (DP-57) and the EX-D2-03 condition for the memory sweep composition stay.
- **Auditor still confirms:** the guard test passes at the audited tip; the two-host and nowhere-wired statements hold on the M3 code; the row's "responsibility stated per platform-owned data class" is met for every class with this limitation applied; part B stays under X-1.

## FRZ-HRN-01

- **Ruling 7:** the three INV-27 no-answer paths without a test in `tests/` (request without a time limit; abandoned or cancelled request; paths outside the UAEP tool path and the scheduler) are accepted as residual risk on the M3 probes (35 passed, no defect shown), as OD-AF-42 ruling 9 did for INV-30.
- **Changed:** checklist row FRZ-HRN-01; certification INV-27 rows; `AFS_W7_D1_HARNESS_FINAL_RECORDS.md`; re-audit record section 8; new evidence folder [`AFS_W7_10_INV27_PROBES_M3_evidence/`](AFS_W7_10_INV27_PROBES_M3_evidence/README.md).
- **Limits:** probes, not tests; no gate protects the three paths against regression. The third path is wider than what was probed (see "Not probed" in the evidence README). The probes also record an observation on a caller-supplied APPROVE verdict without a canonical resolution; ruling 7 is about no answer and does not decide it.
- **Re-probe at the new M3** (compared with the code of the W7 package on 2026-12-22; no probe was run for this comparison):
  - Nexus probe (13): every case goes through changed code and its result does not carry over. A restored task's answer is now claimed or refused before the resume is announced (`NexusIntakeRunner.admit_human_answer`, `long_running_bridge.maybe_restore_long_running`); `HumanPauseCoordinator.validate_human_answer` refuses a missing or consumed continuation; an answer after the deadline is refused (`refuse_answer_after_expiry`, which the scheduler's timeout answer also passes); a paused task's answer without a usable verdict is refused; an answer is routed only to orchestration (`host_task._answers_a_human_pause`); `human_approved` is now set only from runtime-owned state (`Task.to_runtime_request`). The caller-supplied APPROVE observation must be observed again.
  - External operation gate (17) and recovery decision (5): no change was found in the external operation modules or the recovery orchestration service they call; they are repeated at the new M3 all the same.
  - Not covered by any of the 35: the answer refusals on the task HTTP routes (409 and 422), the debug resume route, and the refusal of a concurrent second answer (DF-109). The tests of the repairs (for example `tests/unit/runtime/human/test_afs_w7_05_late_approval.py`) are not INV-27 probes and do not replace the re-run.
- **Return conditions:** none stated by the ruling.
- **Auditor still confirms:** the digests and the 13 + 17 + 5 = 35 count; the probe bodies assert what the README says; the accepted residual covers the whole of the row's INV-27 gap, including the unprobed surfaces; the status of the observation; the class-P register corrections of the re-audit for EX-D1-05, EX-D1-06 and INV-15.

## FRZ-HRN-02

- **Ruling 7:** as above; row O of the A-Z scorecard is the same INV-27 residual.
- **Changed:** checklist row FRZ-HRN-02; `AFS_W7_D1_HARNESS_FINAL_RECORDS.md`; re-audit record section 8.
- **Evidence:** as for FRZ-HRN-01.
- **Auditor still confirms:** scorecard row O with the residual does not claim more than the certification row; the other A-Z rows stand as the re-audit left them.

## B6 (EBH-7 rerun at this M3)

- **Ruling 5:** an AI auditor may be the independent auditor of the B6 audit of the EBH-7 rerun at this M3.
- **Changed:** the items listed in [`AFS_W7_02_B6_M3_VERDICT_RECORD.md`](AFS_W7_02_B6_M3_VERDICT_RECORD.md) (that record; the L3, GitHub Actions replay, consistency matrix, SHA ladder and `MANIFEST.json` texts; the W6-11 and W6-13 notes; `ARTIFACT_DIGESTS.json` regenerated); the EX-G-06 text in `PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md`; `AFS_W7_10_EDER_CLOSURE_AT_M3.md` note.
- **Evidence:** the published verdict and `SHA256SUMS.txt` in `AFS_W7_02_B6_M3_evidence/`; L3 replay run 50872814980.
- **Limits:** this M3 only. The auditor did not dispatch the GitHub replay. No record here declares B6 acceptance and no machine-read acceptance field was changed.
- **Not changed:** EDER-D-0569. The EX-G-06 text in `PDC_EXCEPTION_REGISTER.md` was left unchanged while the independent confirmation of that register ran ([`AFS_W7_10_EXCEPTION_CONFIRMATION_M3.md`](AFS_W7_10_EXCEPTION_CONFIRMATION_M3.md)); it was corrected after it.
- **Auditor still confirms:** that the auditor of the published verdict was an AI session that wrote none of the EBH-7 evidence; whether ruling 5 together with the PASS verdict closes B6 acceptance or acceptance needs its own recorded step.
