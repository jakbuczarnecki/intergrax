# ECS-S5-42-D: cross-cutting register, producer record

Item: ECS-S5-42-D (producer). Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, ECS-S5-42, section 1.8, contracts C-DSP and C-AUD.

**This record does not claim the ECS-S5-42 criterion.** Independent verification is a separate later item. ECS-S5-32 and ECS-S5-34 are still open.

Input revision: `development` @ `0233217605daf0c09971eb9e1c7f72ddf5329830` (merge of PR 1852). The brief named `0b89f1f55`; development had advanced by PR 1852 before the work started, and that revision is the one recorded in the register.

Files: `CURATED_ROWS.json` (hand-curated rows and the not-read map), `build_cross_cutting_register.py` (builder, `--check`), `CROSS_CUTTING_REGISTER.json` and `CROSS_CUTTING_REGISTER.md` (generated; do not edit).

## 1. Enumeration rule (recompute it)

Population = every `.md`, `.json` and `.jsonl` file directly inside, or one directory level below, `ECS-S5-27`, `ECS-S5-32` to `ECS-S5-41` and `ECS-S2-01` under `docs/project/maintainers/qualification/enterprise_campaign/`, except directories whose name starts with `evidence`. That is 81 files. The builder fails if a matched file is neither cited by a row (read) nor listed with a reason in `not_read`, or is listed in both. `sources.read` (28), `sources.not_read` (53) and `sources.also_cited_outside_rule` are in the JSON.

Rows come from two places:

- Campaign B closure (`ECS-S5-27/CAMPAIGN_B_CLOSURE.jsonl`, 81 lines): derived mechanically. `work_area` lines (12) are rollups and are skipped; the builder asserts that each rollup's `finding_count` equals the number of finding rows of that item. All other kinds (finding, w2_item, carried_finding, candidate_outside_51) become a row `B:<id>`.
- Curated rows (`CURATED_ROWS.json`): the remarks and findings of the latest independent verdicts (V4 R-1 to R-8, V5 R5-1 to R5-8, DIST-SCALE-X, TOOL-LIFE-X, SKILL-X), ECS-S2-01 GATE_VERDICT F1 to F8 and REPIN_5 5b, ECS-S5-36 A5-007 findings and blockers, ECS-S5-37 limitations, ECS-S5-38 known-red rows, ECS-S5-39 MRP and EDER-N rows, the BLOCKS impacts of ECS-S5-40, the Campaign C dossier surfaces and findings, and three known red tests.

Every row carries the source path, the line and a quote that must still occur on that line (checked, independent of CRLF or LF). Where a later record supersedes an earlier one, the latest is cited.

## 2. Classification rules (challenge them)

- Severity is copied as written: for rows with an EQOA id from `ECS-S3-09/W4_ACCOUNTING.jsonl` (quote checked on its line); for other curated rows the word written on the source line (checked to occur there). Otherwise `UNRATED`. No severity is invented or raised.
- FIXED: a full commit sha that is an ancestor of the input revision (`git merge-base --is-ancestor`, run by the builder) plus a test file that exists.
- DISPOSITIONED: a settling record is cited, with its kind (delivered fix, requalification, owner decision, no action).
- EXACT_BLOCKED: the missing input, owner, revision and unblocking input are all present in a source, and the owner names no `ECS-S` item (an external owner: Operator, ARCH-FREEZE, another program). `D-1` to `D-5` are named, not decided.
- OPEN_EC: everything else that is unresolved. A Campaign B blocker whose owner text names an ECS item, or whose four fields are incomplete, is OPEN_EC. `work` is `now` only when a source states a concrete fix an agent can make; the row then lists existing files and a proposed test. Otherwise `waits`.
- An exact blocker is not a disposition (specification 1.8). No agent accepts a limitation.

## 3. Result at the input revision

| Status | Rows |
| --- | --- |
| FIXED | 2 |
| DISPOSITIONED | 60 |
| EXACT_BLOCKED | 56 |
| OPEN_EC | 85 (23 work an agent can do now, 62 wait) |
| Total | 203 |

Severity (as written): BLOCKER 2, HIGH 8, MEDIUM 11, MEDIUM-LOW 1, LOW 21, INFO 8, UNRATED 152. The status-by-severity table is in `CROSS_CUTTING_REGISTER.md`. The two BLOCKER rows are `A4-003` (DISPOSITIONED) and `A2-002` (EXACT_BLOCKED; D-2). The large UNRATED share is because most sources state no severity; the register does not rate them.

OPEN_EC rows an agent can do now (files and the proposed test are in the register): V5-R5-1, V5-R5-4, V5-R5-5, V5-R5-6, V5-R5-8, DSX-N3, DSX-N4, DSX-E2, DSX-F7, DSX-DSN-ARGV, TLX-C-F2, SKX-R6, RP5-5b-1, RP5-5b-2, RP5-5b-3, RP5-5b-4, RP5-5b-6, A5-007-F4, A5-007-F5, C-VERIF-WORDING, KRT-NEXUS-ECHO, KRT-CHUNKER, KRT-D6-REPAIR.

The 62 rows that wait depend on PR 1857, ECS-S5-30, ECS-S5-31, ECS-S6-01, an owner outside EC, or an Operator decision named on the row.

## 4. Acceptance clauses (producer view, nothing claimed)

| Clause | State | Reason |
| --- | --- | --- |
| Every cross-cutting finding dispositioned or exact-blocked on an external owner | NOT MET | 85 rows are OPEN_EC. |
| 0 EC-owned unresolved BLOCKER | MET by the register content | No OPEN_EC row has severity BLOCKER. This holds only for severities as written; unrated rows could hide one, which the independent verification must test. |
| Independent verification recorded | OPEN | A separate later item; this is the producer part. |

## 5. Not read, limits

- 53 matched files are listed in `not_read` with a reason (superseded verdicts, DW1/DW2 working inputs, run records, 8805-line `PATH_REQUALIFICATION.json`, earlier ECS-S2-01 gate and re-pin records, the machine copy of the dossier). `ECS-S5-40/V_AUD_INDEPENDENT_VERIFICATION.md` was only grepped.
- Outside the rule: `ECS-S3-09/*` was read only for the severity lines of `W4_ACCOUNTING.jsonl` that rows use and one grep of `INDEPENDENT_VERDICT_7.md`; `ECS-S5-03/EVIDENCE.md` by grep; `known_red_register.v1.json` and the enterprise debt register were not checked for current state.
- Dispositions of Campaign B rows are taken from the closure rows and verdict 5; their correctness is for the independent verification (ECS-S5-44 verifies dispositions).

## 6. Runs

Recorded in the pull request description (commands and exit codes).
