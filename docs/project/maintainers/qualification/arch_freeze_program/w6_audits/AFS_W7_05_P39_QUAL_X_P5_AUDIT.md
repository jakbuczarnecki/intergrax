> Transcribed from the auditor's final message, 2026-12-23.
> "transcribed verbatim; the transcriber changed no word"
# Independent audit: QUAL-X-P5

## Header

| Field | Value |
| --- | --- |
| Item | AFS-W7-05-P39 (register row EDER-D-0405) |
| Auditor role | Independent, read-only auditor |
| Independence | I authored none of the records judged here and none of the code under them. I edited no file, changed no git state and created no worktree. |
| Audit tree | `D:/Projekty/intergrax/.claude/worktrees/agent-ae4731b86e48c982b` |
| Audit SHA | `ea0ab5511c5356aaa8b5d58704fc849427259295` (no tracked changes before or after the test run) |
| Date | 2026-12-23 |
| Specification | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W2-03 (:241) and section 1.8a (:119) |

Path shorthands:
- **RM**: `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- **INV**: `docs/project/maintainers/qualification/QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md`
- **CAT**: `tests/qualification/qual_x/_p5_freeze_selection_catalog.py`
- **SUP**: `tests/qualification/qual_x/_p5_freeze_selection_support.py`
- **TST**: `tests/qualification/qual_x/test_qual_x_p5_freeze_qualification_suite_assembly.py`
- **AUD**: `docs/project/maintainers/qualification/iiac_evidence/QUAL-X/audit/AUD-QUALX/AUDIT_REPORT.md`
- **M3E**: `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_05_M3_evidence/`

## Commands

| # | Command | Exit | Result |
| --- | --- | --- | --- |
| 1 | `git rev-parse HEAD`; `git status --short` | 0 | Expected SHA, clean; same after the test run |
| 2 | `uv run --no-sync python -m pytest tests/qualification/qual_x/test_qual_x_p5_freeze_qualification_suite_assembly.py -q --tb=short` | 0 | **24 passed, 0 failed, 0 skipped, 0 xfailed**, 203.12 s |
| 3 | `uv run --no-sync python -B -` (inline read-only script importing CAT) | 0 | Counts and file resolution given below |
| 4 | `git diff --check 8910f580d8 595d03beb4` | 0 | Clean |
| 5 | `git diff 595d03beb4 HEAD` on CAT, SUP and TST | 0 | Change history given below |

The P5 integrity batch and the assembly test are the same single file (INV:700, INV:757-762; CAT:554). The P5 record names no further test file, so command 2 is the complete batch. It ran once, serially.

## Claim table

"P5 commit" means `595d03beb4156b12257a1de1a5fc238cd04dd67f`, which added the manifest. Its parent is START_HEAD.

| # | Claim | Source | Verified | Evidence |
| --- | --- | --- | --- | --- |
| 1 | START_HEAD is `8910f580d8c53a7eb6aac0c61029f9a752c26f3a` | RM:2269; INV:685 | Yes | CAT:10; TST:61-62; the SHA is the parent of the P5 commit and an ancestor of the audit SHA |
| 2 | One manifest (SSOT), owned by QUAL-X, with support module and integrity batch; no new runner | RM:2269; INV:693-701 | Yes | CAT:12-13, CAT:100-347; collection uses `tests/qualification/governance/pytest_node_integrity.py:15-54` |
| 3 | Families F01-F12 plus one DIM-B row, with the listed selection IDs and Q mapping | INV:703-719 | Yes | 13 entries, 12 Dimension A and 1 Dimension B (command 3); TST:65-72 |
| 4 | Q01-Q12 are all covered | INV:689 | Yes | TST:70-72 (exact set equality) |
| 5 | Execution surface per family | INV:707-718 | Yes, as a dated record | Matches the P5 commit. F01 now has 8 modules and F11 has an added module (limitation L2) |
| 6 | Node registries are delegated to the P2, P3 and P4 catalogs, not duplicated | INV:721 | Yes | CAT:434-455; 26 + 10 + 21 nodes, 57 unique |
| 7 | Every catalog entry resolves | Audit task | Yes | 37 of 37 distinct files exist; 57 of 57 mandatory nodes collect (TST:122-127, TST:274-282, green) |
| 8 | Dimension A and B are separated; B cannot satisfy A | RM:2269; INV:733-738 | Yes | CAT:331-346; the 36 Dimension A targets exclude only the PROD-Q live module (command 3); see L4 |
| 9 | FRZ-REG-01..09 gaps are visible in the ledger | RM:2269; INV:723-733 | Yes | CAT:350-431: 10 rows, REG-01..09 all OPEN, PARTIAL or "candidate"; TST:75-80 |
| 10 | FRZ-REG-10 is defined at P5 and is not a global PASS; new global FRZ PASS = 0 | RM:2269; INV:731 | Yes | CAT:425-430; `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:270-279` shows REG-01..10 OPEN |
| 11 | FRZ-REG-06 and W2-C are TRACKED FREEZE DEBT; FRZ-REG-07 is not demonstrated | INV:728-729, INV:745 | Yes, as a dated record | Matches the P5 commit; superseded later by CAT:393-406 (L2) |
| 12 | FRZ-REG-08 PARTIAL; EBH2A-D-076/140 tracked with unchanged ownership | INV:730, INV:747 | Yes | CAT:407-415; `testing_support/architecture/public_contract_boundary/debt_registry.py:15,21` |
| 13 | The clean-checkout procedure exists and declares itself PARTIAL | INV:729 | Yes | CAT:551-579; TST:227-229 |
| 14 | Green policy is explicit: skip, partial run or SHA mismatch is not PASS | INV:123-135, INV:776-782 | Yes | TST:201-224; `_p4_determinism_environment_support.py:80-98`; CAT:560-564 |
| 15 | P5 integrity batch: 21 passed | RM:2269; INV:762-764 | Yes for the count; the historical run was not repeated | TST has 21 tests at the P5 commit; 24 tests, all passed, at the audit SHA |
| 16 | Production delta = 0; only the listed files changed | INV:691, INV:750-755 | Yes | The P5 commit changes 5 files, none under `intergrax/`. The roadmap is the fifth and is missing from the list (L5) |
| 17 | `git diff --check` clean | INV:766 | Yes | Command 4 |
| 18 | P5 does not close QUAL-X, authorize ARCH-FREEZE or replay the full regression | RM:2269; INV:768-774 | Yes | CAT:324; CAT:556-559 |
| 19 | Nothing selected is missing, skipped or xfailed without a recorded reason | Audit task | Yes, statically | No skip or xfail marker in the 36 target modules or the 3 modules they aggregate; no target appears in `known_red_register.v1.json`; the W2-C exclusion is recorded at CAT:264-273 and tested at TST:232-237 |
| 20 | "Next: QUAL-X-FINAL after independent P5 audit" | RM:2269; INV:776 | Not met historically | FINAL ran with no P5 audit on record. RM:2269 already marks the wording historical (L1) |

**Were assertions narrowed to pass?** No. From the P5 commit to the audit SHA no original test was removed or changed, and SUP is unchanged. Three tests were added:
- W2-C module exclusion
- W2-C metadata alignment
- Dimension A targets cover all mandatory nodes

The third came with a real repair in `1c2b18cd89`: target selection previously omitted the delegated proof modules. The growth from 21 to 22 to 24 tests explains the difference from the record.

**M3 evidence.** `M3E/run_scopes.txt:138-140` lists the assembly test in run `qual_x_0`. `M3E/runs.txt:1` pins that run to `026479a835588a281517cf302e390e6770b725bc`, not to the audit SHA. Its result, 30 passed (`runs.txt:19`), also includes the P2 batch. The `qual_x` directory and all 36 target modules are unchanged between the two SHAs, but product code under `intergrax/` is not.

## AUD-QUALX coverage note

**Covered**
- The scope was QUAL-X Population A only, at `d9ea0d6e87b939e4cefb9971c6bbd4fbcaecc0ce` (AUD:8, AUD:12).
- It ran the 35 modules then returned by the P5 target function, including the 57 mandatory nodes, plus 6 other modules: 630 passed (AUD:36-41). The assembly test was therefore executed in that run.
- It recorded the manifest's growth from 32 to 35 modules (AUD:28).

**Not covered**
- It gives no verdict on QUAL-X-P5 and does not check the P5 record claim by claim. P5 appears only in the P0 note, as part of the packages "P1–P5" (AUD:61).
- It predates the current manifest. The 36th module, `test_qual_x_reg04_allowlist_minimality.py`, does not exist at that SHA, and 8 of the other 35 have changed since.
- The acceptance decision OD-QUALX-ACCEPT-2026-11-07 covers Population A (`CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:18`). I found no mention of P5 in it.

## Limitations

- **L1. Order of work.** This audit is retrospective. It supplies the missing record but does not show that a P5 audit preceded QUAL-X-FINAL.
- **L2. Dated text in INV.** Lines 707, 717, 728, 729 and 745 describe the P5 commit, not the current catalog. INV:733 names the catalog ledger as authoritative. INV:687 and INV:731, and CAT:427, still say the audit is pending.
- **L3. Dimension A was not executed.** I ran the assembly batch only. The 36 target modules were collected, not run, except the assembly file itself. P5 does not claim that run (CAT:556-559). The ledger's "535/535" (CAT:403) belongs to `9a175177` and an earlier 32-module selection.
- **L4. Weak assertions, present since the P5 commit.**
  - TST:95-108 compares node IDs, but the DIM-B row has none, so it cannot detect a Dimension B module among the targets. I checked that directly (claim 8).
  - TST:111-119 accepts both Dimension A statuses. SUP `historical_linkage_cannot_mandatory_pass`, run through TST:67, is stricter for historical-only rows.
  - TST:271 requires only 6 or more targets.
- **L5. Minor record gaps.** INV:750-755 omits the roadmap from the changed files. The integrity node list (CAT:502-527) names 23 of the 24 tests; the missing one is TST:274, which still runs with the file.
- **L6. Historical run.** The original "21 passed" log was not examined. The count is confirmed from the test source at the P5 commit.

None of these contradicts a claim P5 makes about its own deliverable, so I do not treat them as material to this row.

## Verdict

**QUAL-X-P5: PASS** at `ea0ab5511c5356aaa8b5d58704fc849427259295`, with limitations L1-L6 accepted by name. The main ones are that the audit is retrospective, Dimension A was collected but not executed, and dated inventory text differs from the current catalog.

This verdict covers one roadmap row. It declares no certification, no platform-level G6 or IIAC PASS and no FRZ promotion. It does not close EDER-D-0405: that row's condition also requires this record to be linked from RM:2269 and the "Next" wording there to be aligned.

DONE: QUAL-X-P5 PASS, assembly+integrity 24/0, catalog entries 13 resolved 13