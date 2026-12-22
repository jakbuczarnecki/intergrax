# AFS-W7-10 debt dispositions list (FRZ-DEBT-04/05/06; OD-AF-28 R14, OD-AF-35 O5)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Purpose: the evidence list that `OD-AF-35` O5 and `OD-AF-28` R14 name as the condition for moving DEBT-04, DEBT-05, DEBT-06 off GAP. Facts only; this record gives no row verdict and decides nothing.

Paths below are relative to `docs/project/maintainers/qualification/` unless stated. `MATRIX` = `platform_domain_completeness/PDC_DOMAIN_REQUIREMENTS_MATRIX.md`; `GAP` = `platform_domain_completeness/PDC_GAP_REGISTER.md`; `EXC` = `platform_domain_completeness/PDC_EXCEPTION_REGISTER.md`; `SPEC` = the delivery specification above.

## Decision text quoted

- O5 (`arch_freeze_program/operator_decisions/OD-AF-35-W7-REAUDIT-GAP-RULINGS-2026-12-20.md:50`): "ruled: batch excluded with reason "post-freeze roadmap" (D7-R006..R008, D8-R010, D1-R019, D3-R020, D4-R011..R013, D2-R017, D7-R005, D8-R011); the evidence list stays in the debt dispositions record. Rows remain GAP until that evidence list is attached."
- R14 (`arch_freeze_program/operator_decisions/OD-AF-28-*.md:78-84`, heading line 78): "(a) Batch decision on a register list prepared by D (entry, complete vs exclude, reason, evidence); exclusion only where the entry is outside the frozen scope per the spec. Entries needing product code (ABSENT D7-R006..R008, D8-R010) are decided per entry." Consequence: "the "= 0" rule stays literal; only dispositions move."

## Frozen-scope reference used for the evidence column

- Scope list: `SPEC:28-40` (S-A..S-I, "all of it is mandatory for `CLOSED`"). It names scope areas, not individual PDC requirement ids.
- Exclusion list: `SPEC:56-65` (X-1..X-6). No PDC requirement id of this list appears in X-1..X-6; X-3 (`SPEC:62`) names FRZ-PLG-02 only.
- Debt rows: FRZ-DEBT-04, -05, -06 are OPEN and assigned to AFS-W7-10 (`SPEC:1561-1563`).
- Per-requirement exclusion authority in the PDC corpus: `OD-PDC-SCOPE-02`, `-03` (cited per row below).

## Rows

Gap-register status: the `GAP` file lists only requirements that need work beyond replay (`GAP:3`); a requirement absent from `GAP` appears only in `MATRIX`.

| entry (PDC id, requirement text, citation) | decision as ruled | reason | evidence on scope vs the spec | current gap-register status |
| --- | --- | --- | --- | --- |
| PDC-D7-R006 "Recurrence (interval/cron) as occurrences on SchedulerLedger; no second engine" (`MATRIX:155`; `GAP:128`) | O5 lists it in the batch; R14 says decided per entry (needs product code) | "post-freeze roadmap" | MATRIX class IMPLEMENTATION_COMPLETION, status ABSENT, ARCH_FREEZE_BLOCKER YES, scope decision "OD-PDC-SCOPE-05 A: implement" (`MATRIX:155`). Not in X-1..X-6 (`SPEC:60-65`). See "Possibly inside the frozen scope" | listed, `GAP:128`; test note "32 passed @ `3427b4280`" |
| PDC-D7-R007 "Time-zone and DST semantics for recurrence" (`MATRIX:156`; `GAP:129`) | as above | "post-freeze roadmap" | IMPLEMENTATION_COMPLETION, ABSENT, blocker YES, "OD-PDC-SCOPE-05 A: implement" (`MATRIX:156`). Not in X-1..X-6 | listed, `GAP:129` |
| PDC-D7-R008 "Recurrence misfire / catch-up policy" (`MATRIX:157`; `GAP:130`) | as above | "post-freeze roadmap" | IMPLEMENTATION_COMPLETION, PARTIAL, blocker YES, "OD-PDC-SCOPE-05 A: implement" (`MATRIX:157`). Not in X-1..X-6 | listed, `GAP:130` |
| PDC-D8-R010 "Governed secure download (only provider presigned_url)" (`MATRIX:182`; `GAP:150`) | as above | "post-freeze roadmap" | IMPLEMENTATION_COMPLETION, PARTIAL, blocker YES, "OD-PDC-SCOPE-04 A: implement" (`MATRIX:182`); `EXC:186`: approved as implement, stays PARTIAL because of EX-D8-02. Not in X-1..X-6 | listed, `GAP:150` |
| PDC-D1-R019 "Runtime factory beyond VENV_BUNDLE (OCI/sidecar deferred)" (`MATRIX:42`) | O5 batch exclusion | "post-freeze roadmap" | class DEFERRED_OUTSIDE_FREEZE_SCOPE, blocker NO, "OD-PDC-SCOPE-03 A: authorized exclusion" (`MATRIX:42`); EX-G-03 (`EXC:26`, `EXC:84`: PASS_SCOPED); not named in X-1..X-6 | not listed in `GAP` (matrix only) |
| PDC-D3-R020 "Provider plugin registration layer (LLM-PROVIDER-PLUGIN-1 Planned)" (`MATRIX:82`) | O5 batch exclusion | "post-freeze roadmap" | DEFERRED_OUTSIDE_FREEZE_SCOPE, blocker NO, "OD-PDC-SCOPE-03 A: authorized exclusion" (`MATRIX:82`); EX-G-03 (`EXC:26`); X-3 (`SPEC:62`) covers FRZ-PLG-02, which MATRIX:82 lists as the row's FRZ id | not listed in `GAP` |
| PDC-D4-R011 "InteractionProfile facade (APP-HOST-6; no class exists)" (`MATRIX:96`) | O5 batch exclusion | "post-freeze roadmap" | DEFERRED_OUTSIDE_FREEZE_SCOPE, blocker NO, "OD-PDC-SCOPE-02 A: authorized exclusion" (`MATRIX:96`); EX-G-02 (`EXC:25`); not named in X-1..X-6 | not listed in `GAP` |
| PDC-D4-R012 "OS service-manager adapters (APP-HOST-7)" (`MATRIX:97`) | O5 batch exclusion | "post-freeze roadmap" | DEFERRED_OUTSIDE_FREEZE_SCOPE, blocker NO, "OD-PDC-SCOPE-02 A: authorized exclusion" (`MATRIX:97`); EX-G-02 (`EXC:25`); not named in X-1..X-6 | not listed in `GAP` |
| PDC-D4-R013 "Host plugins in HostedApplicationProfile (APP-HOST-9E)" (`MATRIX:98`) | O5 batch exclusion | "post-freeze roadmap" | DEFERRED_OUTSIDE_FREEZE_SCOPE, blocker NO, "OD-PDC-SCOPE-02 A: authorized exclusion" (`MATRIX:98`); EX-G-02 (`EXC:25`); not named in X-1..X-6 | not listed in `GAP` |
| PDC-D2-R017 "ContextFragment name used by two different concepts (context contracts vs token-optimization pack)" (`MATRIX:61`) | O5 batch exclusion | "post-freeze roadmap" | class N/A_WITH_EVIDENCE, status PRESENT, blocker NO, FRZ-OWN-02 (`MATRIX:61`); `PDC_OWNERSHIP_MATRIX.md:18`: "N/A as duplicate ... a rename is optional and not required for freeze" (`platform_domain_completeness/`). Not in X-1..X-6 | not listed in `GAP` (N/A rows appear only in MATRIX, `GAP:3`) |
| PDC-D7-R005 "Queue-level delay/ETA (TaskRequest has none; delayed work owned by SchedulerLedger)" (`MATRIX:154`) | O5 batch exclusion | "post-freeze roadmap" | N/A_WITH_EVIDENCE, ABSENT, blocker NO, evidence "HARNESS-RESIDUAL/SCHED-01 (9 files (runtime/long_running) @ 1ebd2ab4c2e6)" (`MATRIX:154`); `PDC_OWNERSHIP_MATRIX.md:28` "PDC-D7-R005 N/A". Not in X-1..X-6 | not listed in `GAP` |
| PDC-D8-R011 "Partial outputs are owned by PartialResultContract (task metadata), not by artifacts" (`MATRIX:183`) | O5 batch exclusion | "post-freeze roadmap" | N/A_WITH_EVIDENCE, PRESENT, blocker NO, FRZ-OWN-01 (`MATRIX:183`). Not in X-1..X-6 | not listed in `GAP` |

## Possibly inside the frozen scope (listed separately; not decided here)

R14 allows exclusion "only where the entry is outside the frozen scope per the spec". For the four entries below the corpus records a scope decision of "implement" and ARCH_FREEZE_BLOCKER YES, `SPEC:56-65` contains no exclusion naming them, and R14 itself says they are decided per entry because they need product code:

- PDC-D7-R006, PDC-D7-R007, PDC-D7-R008 (`MATRIX:155-157`, decision OD-PDC-SCOPE-05 A: implement)
- PDC-D8-R010 (`MATRIX:182`, decision OD-PDC-SCOPE-04 A: implement)

Related facts only: EX-D7-02 (`EXC:170`) records D7-R006 and R008 as PASS_SCOPED because recurrence is not reachable from a production composition; `EXC:186` records D8-R010 as PARTIAL (EX-D8-02). No source cited here places any of the four outside `SPEC:28-40`; none places them inside by id either (the spec scope table does not enumerate PDC ids).

The other eight entries (D1-R019, D3-R020, D4-R011..R013, D2-R017, D7-R005, D8-R011) are classed DEFERRED_OUTSIDE_FREEZE_SCOPE or N/A_WITH_EVIDENCE with blocker NO in `MATRIX`; none appears in the gap register.

## OD-AF-47 ruling 1 (2026-12-22): the 15 partially met PDC items of FRZ-DEBT-04

Ruling (record: `docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`): the 15 items are out of the ARCH-FREEZE scope; their return conditions stay. It decides scope only: no item is completed, no PDC requirement row, exception status or EDER row is changed, and no FRZ row verdict is given here.

Composition: 13 rows of `PDC_DEBT_REGISTER.md` section 13 plus PDC-D2-R005 (`PDC_EXCEPTION_REGISTER.md`, EX-D2-03) and PDC-D1-R018 (EX-D1-06). Both registers are in `platform_domain_completeness/`. The return conditions below are quoted or restated from those two sources.

| # | PDC id | source | return condition that stays |
|---|---|---|---|
| 1 | PDC-D1-R009 | debt register section 13 | a doc status fix |
| 2 | PDC-D1-R015 | section 13 | a cross-host reuse test |
| 3 | PDC-D1-R017 | section 13 | a production consumer of the lifecycle evidence sink |
| 4 | PDC-D1-R018 | EX-D1-06 | a host wiring of the skill lifecycle verbs |
| 5 | PDC-D2-R004 | section 13 | see EX-L-05 (root cause under the extras profile) |
| 6 | PDC-D2-R005 | EX-D2-03 | the Operator accepts the composition as a feature (host or worker root registers the sweep task and a recurrence, the RAG composition root passes `source_observer`); a composition test that fails when the task is not registered |
| 7 | PDC-D3-R005 | section 13 | F-D3-10 served-model attribution |
| 8 | PDC-D3-R018 | section 13 | T-IGX-041-I and F-D3-12 |
| 9 | PDC-D3-R019 | section 13 | F-D3-09 VBN classification |
| 10 | PDC-D5-R002 | section 13 | F-D5-09 |
| 11 | PDC-D6-R007 | section 13 | F-D6-14 and F-D6-03 |
| 12 | PDC-D6-R010 | section 13 | an isolation-gate strength check |
| 13 | PDC-D6-R015 | section 13 | F-D6-20 (model-provider tenant data) |
| 14 | PDC-D7-R015 | section 13 | an UNCERTAIN reconciler and the double-execution check of plan G |
| 15 | PDC-D7-R022 | section 13 | F-D7-16 documentation fix |

Not among the 15: PDC-D6-R024, which `PDC_DEBT_REGISTER.md` section 6 (F-D6-10) keeps `PARTIAL` and which `EX-D6-05` leaves open without a rating. The ruling as applied here does not name it.
