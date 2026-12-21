# AFS-W7-17 D2-02 - R14 per-entry scope records: PDC-D7-R006, D7-R007, D7-R008, D8-R010 (ruling 6)

Item: AFS-W7-17 (package D2). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Rulings cited: `OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md` R14 (entries needing product code are decided per entry); `OD-AF-35-W7-REAUDIT-GAP-RULINGS-2026-12-20.md` O5 (batch exclusion of eight entries); `OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md` ruling 6 (published in a separate PR).
Context: `AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md` (lines 40-47) listed these four entries as "possibly inside the frozen scope (not decided here)". The independent audit of FRZ-DEBT-05 (`a4dfb841`) found that the O5 batch cannot cover them because R14 requires a per-entry decision. This record is that per-entry decision, as ruled.
Status: record of ruling and facts. No row is marked PASS; no matrix status is changed; no acceptance criterion changes.

## 1. Ruling (OD-AF-38 ruling 6, option A)

"R14 per entry: PDC-D7-R006, D7-R007, D7-R008, D8-R010 each outside the frozen scope (DEBT-04/05). Docs only."

Each entry is decided separately below. The `= 0` wording of FRZ-DEBT-04 and FRZ-DEBT-05 is not edited (R14: "the = 0 rule stays literal; only dispositions move").

## 2. Per-entry records

Common sources: `platform_domain_completeness/PDC_DOMAIN_REQUIREMENTS_MATRIX.md` (`MATRIX`), `PDC_EXCEPTION_REGISTER.md` (`EXC`), `PDC_P7_D8_AUDIT_REPORT.md`. Frozen-scope table: spec section 1.3 (S-A to S-I, spec l.26-40; exclusions spec l.54-65). The spec scope table does not enumerate PDC ids; none of S-A to S-I contains a product feature build for recurrence or governed download; the exclusion list X-1..X-6 does not name these four entries.

### 2.1 PDC-D7-R006 - recurrence (interval/cron) as occurrences on SchedulerLedger

| Field | Value |
| --- | --- |
| Matrix | `MATRIX:155`: status ABSENT, class IMPLEMENTATION_COMPLETION, "OD-PDC-SCOPE-05 A: implement", FRZ-EXE-07 and FRZ-DEBT-05, blocker YES |
| Reachability fact | `EXC:170` (EX-D7-02, PASS_SCOPED): recurrence is not reachable from any production composition; `wiring.py` has no recurrence parameter |
| Disposition (ruling 6) | outside the frozen scope; not implemented by ARCH-FREEZE |
| Exposure after the ruling | recurrence stays ABSENT as a product capability; no frozen claim relies on it. EX-D7-02 stays the open exception and its reopen trigger (a host composition enabling recurrence) is unchanged |
| Row state | `MATRIX:155` is not edited here; its `ARCH_FREEZE_BLOCKER = YES` column and the "implement" decision text are not changed by this record. The relation between the ruling and that column is for the independent DEBT-04/05 re-audit to read |

### 2.2 PDC-D7-R007 - time-zone and DST semantics for recurrence

| Field | Value |
| --- | --- |
| Matrix | `MATRIX:156`: ABSENT, IMPLEMENTATION_COMPLETION, "OD-PDC-SCOPE-05 A: implement", FRZ-DEBT-05, blocker YES |
| Reachability fact | depends on recurrence (R006); `EXC:170` applies |
| Disposition (ruling 6) | outside the frozen scope |
| Exposure after the ruling | no time-zone or DST semantics for recurrence are claimed |

### 2.3 PDC-D7-R008 - recurrence misfire / catch-up policy

| Field | Value |
| --- | --- |
| Matrix | `MATRIX:157`: PARTIAL, IMPLEMENTATION_COMPLETION, "OD-PDC-SCOPE-05 A: implement", FRZ-DEBT-05, blocker YES |
| Reachability fact | `EXC:170` names R008 together with R006 (PASS_SCOPED, not reachable from a production composition) |
| Disposition (ruling 6) | outside the frozen scope |
| Exposure after the ruling | the PARTIAL status is a recorded debt of a dormant capability; no misfire or catch-up behaviour is claimed |

### 2.4 PDC-D8-R010 - governed secure download (only provider presigned_url)

| Field | Value |
| --- | --- |
| Matrix | `MATRIX:182`: PARTIAL, IMPLEMENTATION_COMPLETION, "OD-PDC-SCOPE-04 A: implement", FRZ-SEC-08 and FRZ-DEBT-05, blocker YES |
| Reachability fact | `EXC:182` (EX-D8-02, PASS_SCOPED): the D8 runtime is dormant in shipped hosts; nothing assigns `RuntimeContext.artifact_store`; rows R010, R012, R013 are untouched by the repair. `EXC:186`: PDC-D8-R010 stays PARTIAL, "so a working download path is not claimed" |
| Disposition (ruling 6) | outside the frozen scope |
| Exposure after the ruling | no governed secure download is claimed; the matrix lists FRZ-SEC-08 on this entry; audit a44362b8 graded FRZ-SEC-08 PASS on `test_xd06_provider_boundary`, `test_d6_tool_input_defense_path` and the pdc_x d2/d8 nodes, none of which is a download path |

## 3. What this record does not do

- It does not change `PDC_DOMAIN_REQUIREMENTS_MATRIX.md`, `PDC_DEBT_REGISTER.md` or `PDC_EXCEPTION_REGISTER.md`: they are read by `scripts/gates/check_pdc_partial_inventory.py` and `scripts/qualification/pdc_x_requirements.py`, and the ruling is docs-only. The decision lives in this record and in the OD-AF-38 record; the gate-visible register fields are left to the independent re-audit to reconcile.
- It does not amend `OD-PDC-SCOPE-04` or `OD-PDC-SCOPE-05`. The audit (`a4dfb841`, closing action 2) named an amendment of those decisions as part of the exclusion route. `OPEN - O`: whether the exclusion needs those two scope decisions amended is not stated in the rulings and is not decided here.
- It does not run the counters. Last recorded state, from `.tmp/proof/w7-05/m3pppp-evidence/P20_eder.log`: `eder_freeze_counters.py --check` at the M3'''' tree reports `freeze_ready=false`, PARTIAL 33, UNDISPOSED 32 (CURRENCY_UNVERIFIED 2, DECISION_PENDING 1, DOC_PATCH_PENDING 2, REQUALIFY_PENDING 7, TRIAGE_PENDING 20). `OPEN - E`: a counter run after the remaining dispositions, showing PARTIAL 0 and N/A fully evidenced (audit closing action 1).

## 4. Rows affected

| Row | Effect of this record | Remaining |
| --- | --- | --- |
| FRZ-DEBT-05 | the four entries named by the row's delta now have a per-entry decision | `OPEN - E` counter run; the eight O5 entries keep their own records (`AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md`) |
| FRZ-DEBT-04 | PDC-D7-R008 and PDC-D8-R010 now have a per-entry decision | `OPEN - E`: PARTIAL = 0 zero-proof (A7-003) |
| FRZ-DEBT-01, FRZ-DEBT-06 | none | close after the counter run (audit closing actions 1 and 3) |

## Correction of fact (AFS-W7-10, 2026-12-21, facts at M3 `026479a835588a281517cf302e390e6770b725bc`)

This correction changes no decision, status or rating of this record; the text above is left as written. Status moves await the Operator. Details: "Facts at M3 (2026-12-21)" in `platform_domain_completeness/PDC_EXCEPTION_REGISTER.md`.

- Lines 23 and 25 (recurrence, EX-D7-02): "recurrence is not reachable from any production composition; `wiring.py` has no recurrence parameter" is no longer true. `wire_long_running_scheduler_with_host_execution` takes `recurrence_rules` (`intergrax/runtime/long_running/wiring.py:84`). Recurrence is reachable from every host that enables the long-running scheduler, by explicit configuration only (`recurrence_rules`, or the file named by `INTERGRAX_SCHEDULER_RECURRENCE_RULES_FILE`, T-IGX-180-A, `intergrax/applications/_shared/harness_host_auxiliary_wiring.py:58-83`). No shipped host sets it. The reopen trigger "a host composition enabling recurrence is commissioned" has occurred in code; the ruling that recurrence stays outside the frozen scope is unchanged (it is the Operator's).
- Line 42 (R008 with R006): the same correction applies to R006 and R008. The retry budget and dead-letter (R009, R013) are still not reachable: the three production `DocumentStoreTaskWorker` sites (`intergrax/runtime/vendor_knowledge/sync_runtime.py:373`, `applications/local_workspace_application/workspaces/sync_runtime.py:205` and `:240`) pass no `retry_policy`.
- Line 51 (EX-D8-02): "nothing assigns `RuntimeContext.artifact_store`" and "dormant in shipped hosts" hold for the context-side runtime. The reference resolver (`ArtifactReferenceResolver`) has no non-test caller. Spill has one caller (`intergrax/runtime/nexus/tools/plan_context_invocation.py:69`), inert while `artifact_store` is `None`. The worker retention sweep is composed in the legal and local_workspace hosts (`applications/legal_application/host/factory.py:250`, `applications/local_workspace_application/host/background_worker_factory.py:155-159`).
- Line 59 (counter run): the recorded state (PARTIAL 33, UNDISPOSED 32) is superseded. Command: `uv run python scripts/qualification/eder_freeze_counters.py --check` (exit 1 while `freeze_ready` is false, as in both runs). Run 1, 2026-12-21, at `dc4d4faeca772520fb09c9c4550aa36491a34499` (M3 plus documentation commits only; this run was not saved, reproduce it by checking out that commit): reports `freeze_ready=false`, 1073 rows, PARTIAL 7 (assessed 1073, unassessed 0), UNDISPOSED 6 (CURRENCY_UNVERIFIED 1, DOC_PATCH_PENDING 1, TRIAGE_PENDING 4). `OPEN - E` therefore remains open; this run is an observation, not the closing run. Run 2, at `e03e1eec568392c5b893d7d4a82d3cd4bf3f583b` (this branch after merging development `9cde277e72`, which closed EDER-D-0567, D-0568 and D-0571 under AFS-W7-10; saved as `AFS_W7_10_evidence/eder_freeze_counters_check_e03e1eec56.json`): `freeze_ready=false`, 1073 rows, PARTIAL 3, UNDISPOSED 3 (CURRENCY_UNVERIFIED 1, DOC_PATCH_PENDING 1, TRIAGE_PENDING 1). Run 2 matches the counters stated in `AFS_W7_10_EDER_CLOSURE_AT_M3.md`.
