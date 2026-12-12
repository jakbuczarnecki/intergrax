# ECS-S5-40 - V-AUD independent verification of the BLOCKS verification record

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-40 V-AUD). Evidence: V-AUD, V-DEC.

Verifier: independent V-AUD verifier session (Claude Code, `igx-implementer` role, own worktree). It did not write, review or merge the producer record.
Producer record: `docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-40/BLOCKS_VERIFICATION_RECORD.md` (PR #1467, merge `9a2355ef9`).
Revision verified: `origin/development` = `9a2355ef9f62987423c1152aac9ad27caee5abf3`. The producer read `3390aebb1`, an ancestor of this revision; the commits between them touch none of the five ids except the ECS-S5-34 currency record (read below).

## Commands and exit codes

All read-only (`git`, `grep`, `sed`, `ls`), each exit 0. The record cites no test command, so none was run.

| Command | Result |
|---|---|
| `git fetch origin development`; `git rev-parse origin/development HEAD` | both `9a2355ef9...` |
| `git cat-file -t 3390aebb1...` | `commit`; the ECS-S3-08 merge (#1459) |
| `git log --oneline 3390aebb1..HEAD` | 13 commits; none is a D-2, C-DEC or V-AUD record for the five ids |
| grep of the five ids in `enterprise_campaign/` | only the producer record and `ECS-S5-34/EVIDENCE_CURRENCY_RECORD.md` (line 21: TOOL-LIFE-X independence not demonstrable) |
| grep of the five ids in `EQO_B2_DISPOSITION.jsonl` and `EQO_ARCH_FREEZE_IMPACT_MATRIX.jsonl` | all five `OWNER_DECISION` / EQO-X-08; all five `BLOCKS` / `BLOCKS_ARCH_FREEZE` / `BLOCKED` |
| rows `FRZ-(OBS/RPL/SEC/REL/REG)-nn` in the freeze acceptance checklist, status column | 42 rows, 42 `OPEN` |
| rows `FRZ-DEBT-01..06` in the same checklist | six rows, all `OPEN` |
| `OD-*` rows in `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | see A7-029 |

## Re-derived facts

- X-08 read, B2 disposition, impact matrix: as cited (five ids, owners, `BLOCKS_ARCH_FREEZE`, `BLOCKED`, `WAIT_FOR_OPERATOR`). Confirmed.
- `EC25_BLOCKS_EVIDENCE_RECEIPT.md`: verdict cells as cited; it states it changes no BLOCKS impact and is not independent. Confirmed.
- `PDC_SHA_LADDER.md` line 38 `GLOBAL_AUDITED_SHA` `969cbd964` `PASS_SCOPED`; line 39 `FINAL_CLOSURE_PUBLICATION_SHA` `feaa2a87d` (PR #603; commit subject "Merge pull request #603 ... pdc-x-p9-close"). `PDC_INDEPENDENT_AUDIT.md` line 21: G-01 `VERIFIED_FIXED`. Confirmed.
- Roadmap line 801: TOOL-LIFE-X `CLOSED - INDEPENDENTLY ACCEPTED` @ `1548640708c8`. `H01-F015` is present in `intergrax/runtime/nexus/tools/invoker.py`; the C0 test file and `intergrax/contracts/middleware_hook_action.py` exist. Confirmed (existence only, not re-run).
- `W7_PT_VBN_PREP_DOSSIER.md` line 53: `PT-VBN / FIND-VBN-PARTIAL` `NOT STARTED`. `WP12_OPEN_QUESTIONS.md` line 48: `A7-005 [DS-5]`. Confirmed.
- Specification: C24 maps to ECS-S5-40 and ECS-S7-07; D-2 covers "a change to or from a BLOCKS impact". Confirmed.

## Verdicts

| Finding | Producer disposition | Verdict | Basis |
|---|---|---|---|
| EQOA-A1-017 | KEEP BLOCKS | CONFIRMED | No D-2 or V-AUD exists; the receipt is not independent; ECS-S5-34 adds that TOOL-LIFE-X independence is not demonstrable from the repository. Blocker is exact: Operator decision on the roadmap label, or a V-AUD bound to an exact SHA; owner Operator / TOOL-LIFE-X stage owner. Not wrongly kept. |
| EQOA-A2-017 | KEEP BLOCKS | CONFIRMED | Ladder and G-01 facts hold. The snapshot is outdated, but a refreshed snapshot alone is not verification; the BLOCKS change needs D-2 (owner PDC-X / Operator). Not wrongly kept. |
| EQOA-A3-021 | KEEP BLOCKS | CONFIRMED | 42 of 42 rows `OPEN`. Missing input: independent freeze evidence; owner ARCH-FREEZE / PDC-X; settled in ECS-S7-07 (C24). |
| EQOA-A7-005 | KEEP BLOCKS | CONFIRMED | `FRZ-DEBT-01..06` `OPEN`, `PT-VBN` not started, DS-5 track confirmed. The PT-VBN source is `W7_PT_VBN_PREP_DOSSIER.md`. |
| EQOA-A7-029 | KEEP BLOCKS | CONFIRMED_SCOPED | Correction: the register has eight original rows and seven are not open (`OD-IC-01` COMPLETE; `OD-EVOL-11`, `OD-EVOL-FORMAL`, `OD-ENT-00` SUPERSEDED; `OD-ENT-01` EXECUTED; `OD-ENT-02` COMPENSATING; `OD-ENT-08` COMPLETE), not "six". `OD-ARCH-FREEZE-01` is `OPEN` ("ARCH-FREEZE entry is not authorized"). Keep-BLOCKS and the blocker are unchanged. |

## Checks on the record itself

- No BLOCKS removed and none wrongly kept: no merged D-2 record or independent verified fix exists for any of the five at this revision.
- Counts (5 / 5 / 0 / 0) are consistent with the table.
- The record's reproduce grep covers only `enterprise_campaign` and `arch_freeze_program`; this verification also searched the register, ladder, checklist and ECS-S5-34. Same result.
- No register, status, decision or impact was changed here. No Operator decision was taken.

## Overall verdict

CONFIRMED_SCOPED: all five keep-BLOCKS dispositions and their blockers stand; one factual correction (A7-029: seven, not six, non-open decisions). C24 stays open until ECS-S7-07.
