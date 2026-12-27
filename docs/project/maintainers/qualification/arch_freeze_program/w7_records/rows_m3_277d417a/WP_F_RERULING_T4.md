# Addendum to WP-F at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P318)

Recorded from the independent row auditor's reply (item id in the title).

All three rows are PASS, and there are 0 unclassified known reds. Nothing was committed, no test suites were run, and the throwaway worktree of `origin/development` `f995d383df` is removed.

In the table, Q is `docs/project/maintainers/qualification` and AF is `Q/arch_freeze_program`.

| Row | Verdict at T4 | Basis |
| --- | --- | --- |
| FRZ-FRZ-03 | **PASS** (carried from T3) | See the points below the table. |
| FRZ-FRZ-04 | **PASS** | `Q/ARCH_FREEZE_SHA_LADDER.md` lines 12-14 (IMPLEMENTATION, FREEZE_CERTIFICATION, TEST_EXECUTION), 28 (FCS) and 29 (M3) all hold T4 as LOCKED. I ran `arch_freeze_ladder_check.py --require G2,R,FCS,M3` and got `violations: []`. |
| FRZ-AUD-10 | **PASS** (LIVE) | Ruleset 20844442 "Protect main": `enforcement: active`, `bypass_actors: []`, a `pull_request` rule, and required checks `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`. All four succeeded at T4 (runs 51983167953 and 51983167884). |

**FRZ-FRZ-03 basis**
- My run at T3 of the 36 freeze-selection modules gave 612 passed, 0 failed, 0 skipped, with all 57 mandatory nodes.
- `git diff T3 T4` outside `docs/` is four files: three `compat_x` files and `prod_q/test_prod_q_p0_integrity.py`. None is a selection module, and I found no import of them in the selection's directories.
- One document input did change. `harness_01/public_authoring_nexus_detector.py:18,21` reads `EXTENSION_AUTHOR_GUIDE.md` and `AGENT_CREATION_GUIDE.md`. I read their T3..T4 diff: it replaces `profile.resolve` with `resolve_from_profile`, renames one file and changes one table row. No added Python import touches Nexus, so I judge it behaviour-neutral for the detector.
- No selection module appears in the T4 red-set addendum, and I found none in the node lists of the known-red register.

**Rulesets** (`ruleset_20844442.json`, `ruleset_26765454.json`, `ruleset_26771061.json`)
- Their sha256 values equal those recorded on 2026-12-21 in `AF/w7_records/AFS_W7_05_FRZ_AUD10_LIVE_RULESET_RECORD.md`, so the three rulesets are byte-identical to that read.
- `.github` did not change from T3 to T4.
- "Protect development" (26771061) still has only `deletion` and `non_fast_forward`, with no required check.

**Known reds**
- Register: 57 rows, of which 38 FIXED, 13 PROVEN-ENV and 6 OUT. Unclassified: 0.
- `AF/AFS_W7_05_T4_RED_SET_ADDENDUM.md:80`: 42 nodes (A 4, B 16, C 12, D 10), unclassified 0, for the runs it names only.

**What does not match** (none of these changes a verdict)
- KR-31 still reads FIXED with `measured_red_count` 0, although three of its nodes are red. This is recorded and accepted under OD-AF-79 and OD-AF-81; do not cite it as green.
- The G2 row of the ladder (line 26) still carries old text saying "FCS and M3 stay pending".
- The addendum says PR #2350 repaired 17 `compat_x` nodes. That matches the 17 failures I found at T3. The T4 pin record reports 435 passed in run 51979871987.
- The M3 pin is by the delegate and is not ratified by the Operator, as the ladder itself says.

**Not verified**
- I did not run the freeze selection, `evol_x` or `compat_x` at T4, and `ci full` did not run at T4.
- I looked for changed documents by file name only, so a test that reads documents by directory pattern could have been missed.
- I did not read the logs of runs 51979871987 or 51984358924.
- The ruleset files are your saved read of 2026-12-26T21:46:26Z. I did not read GitHub again, and I did not check classic branch protection or other repository settings.
- I did not rule FRZ-AUD-05 or FRZ-FRZ-12; they wait for run 52013211953.

DONE: WP-F addendum at T4: FRZ-FRZ-03 PASS (carried), FRZ-FRZ-04 PASS, FRZ-AUD-10 PASS (LIVE), unclassified known reds 0
