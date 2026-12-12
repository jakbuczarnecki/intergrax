# EDER non-author read of nine rows (AFS-W2-03, record F)

## Reader and revision

- Reader: `igx-reviewer` agent, id `ad72612a8c69ce74d`, read-only, author of none of the nine rows. Assigned by the orchestrator of this item; this implementer re-read every cited line (see "Cross-check").
- Revision of the read: `2695eac3a3176527a4cf44c946bf46b96463a794` (`development`).
- Equivalence: the reader worked at `ce5268b298646da498740e9bd78d5404319fbc75`. The orchestrator verified that the roadmap, `register.jsonl`, `EDER_D_0542_GATE_RUN.txt` and `V_AUD_INDEPENDENT_VERIFICATION.md` are byte-identical at `2695eac3a`, that `e568efca34f34fde293522aa4797bc1219933072` is an ancestor of it, and that `scripts/governance/check_enterprise_debt_register.py` exits 0 at `ce5268b29` on the same register. The read therefore applies to `2695eac3a`. The two roadmap wording fixes of this PR (commit 1) postdate the read and touch only RM:2019 and RM:2043.
- RM = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`.

## Results

| Row | Clause by clause | Location | Deciding quote | Verdict |
|---|---|---|---|---|
| EDER-D-0480 | Row says "qualified, no independence implied"; no independent-audit claim | RM:2014 | "qualified, no independence implied (DP-05)" | CLOSE |
| EDER-D-0483 | same | RM:2015 | "qualified, no independence implied (DP-05)" | CLOSE |
| EDER-D-0485 | same | RM:2017 | "qualified, no independence implied (DP-05) on committed HEAD" | CLOSE |
| EDER-D-0484 | Label present; audited code state named as the tree at that commit | RM:2017 | "**DOCS TREE PIN** ... the audited code state is the tree at that commit" | CLOSE |
| EDER-D-0490 | same | RM:2031 | same quote | CLOSE |
| EDER-D-0493 | same | RM:2037 | same quote | CLOSE |
| EDER-D-0542 | Gate transcript shows command, SHA and exit 0; older-revision confirmation exists | `EDER_D_0542_GATE_RUN.txt`; ECS-S5-16 `V_AUD_INDEPENDENT_VERIFICATION.md:33` | "e568efca...", "exit code 0"; "EQOA-A4-006 | EVIDENCED_NO_DEFECT | CONFIRMED" | CLOSE |
| EDER-D-0489 | Row claims independent classification, no linked record | RM:2019 (before commit 1) | "were independently classified as" | KEEP OPEN |
| EDER-D-0502 | Dependency direction not stated unambiguously | RM:2043 (before commit 1) | "(QINF prerequisite only)" | KEEP OPEN |

Notes: RM:2021 (EBH-2F) is a REJECTION entry and RM:2032 (EBH-2G) is a BLOCKED entry; neither is a closure pin and neither is relied on by 0484, 0490 or 0493. RM:2031 and RM:2037 are the rows relied on.

## Limits

- The 0542 transcript is the producer's own and was not re-run by the reader.
- The ECS-S5-16 `V_AUD_INDEPENDENT_VERIFICATION.md` names no auditor (line 4 says only "independent of the producer run"); its confirmation is at an older revision, not at `e568efca3`.
- This is not a G6 audit and not organisationally independent. The reader is an agent of the same programme.
- No register row is changed here; `register.jsonl` is untouched. Status changes are for the register owner.
- 0489 and 0502 need a new read after commit 1 of this PR (RM:2019 and RM:2043 now read differently).

## Cross-check by the implementer

Read at `2695eac3a` (plus commit 1 for RM:2019 and RM:2043): RM:2014, 2015, 2017, 2019, 2021, 2031, 2032, 2037, 2043; `EDER_D_0542_GATE_RUN.txt` (command, SHA `e568efca3...`, exit code 0); ECS-S5-16 `V_AUD_INDEPENDENT_VERIFICATION.md` lines 4, 8, 14, 33. All nine verdicts agree. One inexactness found: see the note in `EDER_CLOSURE_RECORD_AFS_W2_03_D.md` (2026-12-12). Direction check for 0502: RM:2043 states the QINF closure "Unblocked HARNESS-W4" and RM:2019 tracks QINF as mandatory after W3; so QINF is the prerequisite and W4 the dependent, as now worded.

## Second read of EDER-D-0489 and EDER-D-0502 (2026-12-12)

- Reader role: `igx-reviewer` agent `a8931ea66c841d809`, read-only, a different agent from the first reader and not the author of the roadmap text. It read exact blobs at `94f571c60dfd562678b12587a7e79d02c145782d` (`development`, includes the two roadmap wording fixes of the previous PR).
- EDER-D-0489: CLOSE. RM:2019 reads "Final W3/Q2 recertification qualified, no independence implied (DP-05)"; the row claims no independent audit, so the closure condition is met.
- EDER-D-0502: CLOSE. RM:2043 reads "HARNESS-QINF-01 is a prerequisite of HARNESS-W4; this closure releases that prerequisite only". RM:214, 352, 396, 445, 446, 1018, 1077, 2019 and 2044 do not contradict it.
- Check result: `scripts/governance/check_enterprise_debt_register.py` run on the register blob of `94f571c60` by the orchestrator: exit 0.
- Validity: the read holds only while RM:2019 and RM:2043 are unchanged from `94f571c60`; the closing PR verifies that and does not edit the roadmap.
- Limits (same as the first read): the reader is an agent of the same programme, not organisationally independent, and this is not a G6 audit.
- Side finding (not part of the verdicts, to be corrected separately): RM:2043 and RM:445 say "Independent exact-SHA audit accepted" for HARNESS-QINF-01 with no linked audit record, while RM:396 says no independence is implied. This read did not resolve it.
- Register effect: the nine rows are closed in the register by the PR that adds this section (first read for 0480, 0483, 0484, 0485, 0490, 0493, 0542; this second read for 0489 and 0502).
