# AFS-W7-21 promotion map at M3 af686cd4

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-21).

Written by the AFS-W7-21-P448 recorder under [OD-AF-112](../operator_decisions/OD-AF-112-ENTRY-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) point 8. The recorder rules on nothing: every status below transcribes a verdict or Operator decision already on record. M3 = `af686cd497310f2133eae49caac86428a2a77546`. This is not ENTRY, not admission and not CLOSED.

Before the change the counters listed 87 rows OPEN outside the sets allowed at ENTRY (the item text and OD-AF-112 point 8 say 86; the count with FRZ-PLG-02, the X-3 row, is 87). Result: 84 rows PASS (18 of them with a declared residual), 1 row N/A — WITH EVIDENCE, 2 rows left OPEN.

Paths in the table are relative to `arch_freeze_program/w7_records/`; the number is the line of the verdict.

## Promoted rows

| Row | New status | Verdict | Record:line | Residual | Decision |
| --- | --- | --- | --- | --- | --- |
| FRZ-BND-01 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:151` | - | - |
| FRZ-BND-02 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:152` | - | - |
| FRZ-BND-03 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:153` | - | - |
| FRZ-BND-04 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:154` | - | - |
| FRZ-BND-05 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:155` | - | - |
| FRZ-BND-06 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:156` | - | - |
| FRZ-OWN-01 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:157` | - | - |
| FRZ-OWN-02 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-OWN-03 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-OWN-04 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-OWN-05 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-CTR-01 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT | OD-AF-107; OD-AF-109 point 4 |
| FRZ-CTR-02 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:163` | - | - |
| FRZ-CTR-03 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:164` | - | - |
| FRZ-CTR-04 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT | OD-AF-107; OD-AF-109 point 4 |
| FRZ-CTR-05 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:166` | - | - |
| FRZ-CTR-06 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:167` | - | - |
| FRZ-TYP-01 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_THIRD_ROW_RULINGS_M3.md:13` | the pdc_x part of the carry count (impact-map nodes, class OUT) | OD-AF-107; OD-AF-109 point 4 |
| FRZ-TYP-02 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:169` | - | - |
| FRZ-TYP-03 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:170` | - | - |
| FRZ-TYP-04 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:171` | - | - |
| FRZ-TYP-05 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:172` | - | - |
| FRZ-TYP-06 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:173` | - | - |
| FRZ-PLG-01 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-PLG-02 | N/A — WITH EVIDENCE | Operator-answered (X-3) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:175` | - | OD-AF-109 point 8.5 |
| FRZ-PLG-03 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-PLG-04 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-PLG-05 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-PLG-06 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-PLG-07 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-PLG-08 | PASS | CLOSED, T4 residual on the UPGRADE part carried | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:23` | plugin UPGRADE part (Q-RW-19 exception, neither PASS nor N/A) and its missing reopen sentence (DF-241) | OD-AF-64 point 9 (ratified by OD-AF-67); OD-AF-85 point 4 |
| FRZ-RPL-01 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:182` | - | - |
| FRZ-RPL-02 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:183` | - | - |
| FRZ-RPL-03 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:184` | - | - |
| FRZ-RPL-04 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:185` | - | - |
| FRZ-OBS-01 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-OBS-02 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-OBS-03 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-OBS-04 | PASS | CLOSED | `AFS_W7_05_SECOND_ROW_RULINGS_M3.md:21` | - | - |
| FRZ-OBS-05 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-OBS-06 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-OBS-07 | PASS | CLOSED | `AFS_W7_05_SECOND_ROW_RULINGS_M3.md:21` | - | - |
| FRZ-SEC-02 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT | OD-AF-107; OD-AF-109 point 4 |
| FRZ-SEC-03 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-SEC-05 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_SEVENTH_ROW_RULINGS_M3.md:36` | the 12 Linux-root egress nodes not re-run at M3; E2B, Modal and Daytona live isolation stays NOT_CLAIMED (X-2) | OD-AF-112 point 2; OD-AF-18 |
| FRZ-SEC-06 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT; E2B, Modal and Daytona live provider qualification stays NOT_CLAIMED (X-2) | OD-AF-107; OD-AF-109 point 4; OD-AF-18 |
| FRZ-SEC-07 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:258` | - | - |
| FRZ-SEC-08 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT | OD-AF-107; OD-AF-109 point 4 |
| FRZ-SEC-10 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:260` | - | - |
| FRZ-REL-01 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT | OD-AF-107; OD-AF-109 point 4 |
| FRZ-REL-02 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:262` | - | - |
| FRZ-REL-04 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT | OD-AF-107; OD-AF-109 point 4 |
| FRZ-REL-06 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT | OD-AF-107; OD-AF-109 point 4 |
| FRZ-REL-07 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:28` | the three red pdc_x impact-map nodes, class OUT | OD-AF-107; OD-AF-109 point 4 |
| FRZ-PRD-05 | PASS | CLOSED | `AFS_W7_05_SECOND_ROW_RULINGS_M3.md:26` | - | - |
| FRZ-PRD-06 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-PRD-07 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:281` | - | - |
| FRZ-PRD-09 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:282` | - | - |
| FRZ-PRD-10 | PASS | CLOSED | `AFS_W7_05_SECOND_ROW_RULINGS_M3.md:26` | - | - |
| FRZ-REG-01 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-REG-02 | PASS | CLOSED | `AFS_W7_05_SECOND_ROW_RULINGS_M3.md:21` | - | - |
| FRZ-REG-03 | PASS | CLOSED | `AFS_W7_05_SECOND_ROW_RULINGS_M3.md:21` | - | - |
| FRZ-REG-04 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-REG-05 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_THIRD_ROW_RULINGS_M3.md:14` | stale ECS-S2-01 later_membership record (DF-292), repaired docs-only after the pin | OD-AF-111 point 1; OD-AF-107 |
| FRZ-REG-06 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:289` | - | - |
| FRZ-REG-07 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_THIRD_ROW_RULINGS_M3.md:20` | the reds of the final run at M3, ec04 included, tolerated and not PASS | OD-AF-111 point 2; OD-AF-85 point 2; OD-AF-107; OD-AF-112 point 6 |
| FRZ-REG-09 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-REG-10 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-DOC-01 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_SEVENTH_ROW_RULINGS_M3.md:37` | interaction_surface defect in five documents (DF-240, DF-293), repaired docs-only after the pin | OD-AF-112 point 3 |
| FRZ-DOC-02 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:312` | - | - |
| FRZ-DOC-03 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:313` | - | - |
| FRZ-DOC-04 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:314` | - | - |
| FRZ-DOC-05 | PASS | CLOSED | `AFS_W7_05_FINAL_ROW_RULINGS_M3.md:18` | - | - |
| FRZ-DEBT-01 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:317` | - | - |
| FRZ-DEBT-03 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:319` | - | - |
| FRZ-DEBT-04 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_SEVENTH_ROW_RULINGS_M3.md:11` | PDC-D6-R024 | OD-AF-109 point 8.3 |
| FRZ-DEBT-05 | PASS | CLOSED-WITH-DECLARED-RESIDUAL | `AFS_W7_05_SECOND_ROW_RULINGS_M3.md:32` | the three red pdc_x impact-map nodes, class OUT in the import closure | OD-AF-107; OD-AF-109 point 4 |
| FRZ-DEBT-06 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:322` | - | - |
| FRZ-FRZ-03 | PASS | CLOSED | `AFS_W7_05_FOURTH_ROW_RULINGS_M3.md:13` | - | - |
| FRZ-FRZ-04 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:326` | - | - |
| FRZ-FRZ-05 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:327` | - | - |
| FRZ-FRZ-06 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:328` | - | - |
| FRZ-FRZ-07 | PASS | STANDS (T4 verdict carried) | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:329` | - | - |
| FRZ-FRZ-08 | PASS | Operator-answered | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:330` | accepted exceptions EX-L-04 and EX-L-14 | OD-AF-109 point 8.4 |
| FRZ-FRZ-12 | PASS | RE-PASS | `AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:334` | - | - |

## Rows left OPEN

| Rows | Why |
| --- | --- |
| FRZ-DEBT-02, FRZ-DOC-06 | X-1 exclusion by OD-AF-82 point 2 and OD-AF-109 point 8.1. The counters script still lists them outside its exclusion set; the script change (OD-AF-112 point 7) is separate |
| X-1 rows (17) | Stay OPEN by the specification and OD-AF-112 |
| FRZ-FRZ-01, 02, 09, 10, 13 | W8 set; ruled in W8-03 |

No row was left OPEN for a missing, refused or failed verdict.

## Limits of the verdicts carried into PASS

- The second to seventh rulings are advisory reviews by reading (the first is an advisory ruling on recorded evidence); none is a G6 pass. Their independence rests on OD-AF-109 points 2 and 8.7.
- FRZ-OWN-02..05, FRZ-PLG-01, 03..08, FRZ-DOC-05: the first ruling states that their 4-6 `pdc_x` files rest on Seg F and were not identified; if any is one of the three impact-map files the row is an OD-AF-107 residual instead. No later record settles this.
- FRZ-FRZ-04: the carry record states the M3 pin is by delegate, not ratified.
- The STANDS rows rest on the carry record row review of 2026-12-29.

## Observations, not changed by this item

- The checklist rule that a parent row stays OPEN while either sub-row is open does not fit FRZ-SEC-05 and FRZ-SEC-06: their parent rows and A sub-rows are now PASS, their B sub-rows (NOT_CLAIMED provider part, X-2) stay OPEN. The rule text is not edited.
- The A sub-rows of the X-1 parents in the checklist classification table remain OPEN, although the checklist requires sub-row A to reach PASS or N/A for ARCH-FREEZE. They are outside this item (only rows that block ENTRY in the counters); the counters do not read them.
- Rows already PASS before this change (for example FRZ-HRN-02, HRN-05, CMP-01..08, STA-03) were not edited; their declared residuals are recorded in the ruling records, not in their checklist cells.
- OD-AF-112 point 4 (EBH-7 allowlist) is not applied here.

## Checker outputs after the change

| Command | Before the change | After the change |
| --- | --- | --- |
| `uv run python -m scripts.governance.arch_freeze_counters --expect entry` | exit 1; PASS 116, OPEN 109; malformed none | exit 1; PASS 200, N/A — WITH EVIDENCE 1, OPEN 24, BLOCKED 0; malformed none |
| `uv run python -m scripts.governance.verify_arch_freeze_plan_traceability` | exit 0 | exit 0; all checks passed; FRZ=225, families=26, PASS=200, OPEN=24, BLOCKED=0, NA_WITH_EVIDENCE=1, matrix crosscheck enabled |

Remaining counter violations, complete:

- `FRZ-DEBT-02 is OPEN outside the sets allowed at entry`
- `FRZ-DOC-06 is OPEN outside the sets allowed at entry`
