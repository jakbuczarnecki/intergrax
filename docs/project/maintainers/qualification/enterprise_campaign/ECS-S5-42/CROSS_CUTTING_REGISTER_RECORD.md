# ECS-S5-42-D: cross-cutting register, producer record

Item: ECS-S5-42-D (producer). Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, ECS-S5-42, section 1.8, contracts C-DSP and C-AUD.

**This record does not claim the ECS-S5-42 criterion.** Independent verification is a separate later item. ECS-S5-32 and ECS-S5-34 are still open.

Input revision: `development` @ `2ca908197dbbd97b7891e7ed5413f693a2dfedf0` (PR 1888, P8). This is the update item ECS-S5-42-D2 over the first register (PR 1852, 203 rows). PRs used as evidence: 1860 and 1861 (P1), 1864 (P3), 1865 (P2), 1867 (P5), 1870 (P6), 1871 (P4). PR 1881 (P7) is in; it does not settle the cost row. PR 1888 (P8) is merged (head ca3783d8a, merge commit 2ca908197) and settles V5-R5-1-TRACE and V5-R5-1-ADR3. ECS-S2-03, ECS-S5-30 and ECS-S5-31 are done (accepted roadmap items); no row waits on them any more, see section 3.

Files: `CURATED_ROWS.json` (hand-curated rows, the `read_no_row` map and the not-read map), `build_cross_cutting_register.py` (builder, `--check`), `CROSS_CUTTING_REGISTER.json` and `CROSS_CUTTING_REGISTER.md` (generated; do not edit).

## 1. Enumeration rule (recompute it)

Population = every `.md`, `.json` and `.jsonl` file directly inside, or one directory level below, `ECS-S5-27`, `ECS-S5-32` to `ECS-S5-41` and `ECS-S2-01` under `docs/project/maintainers/qualification/enterprise_campaign/`, except directories whose name starts with `evidence`. That is 82 files (81 before the V3 review `ECS-S5-34/INDEPENDENT_REVIEW_TOOL_LIFE_X_V3.md`). The builder fails unless a matched file is in exactly one of: cited by a row (`sources.read`, 30), `read_no_row` (41, a statement and a disposition) or `not_read` (11, a reason). `sources.read`, `sources.read_no_row`, `sources.not_read` and `sources.also_cited_outside_rule` are in the JSON.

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

| Status | Before (203 rows) | Now (232 rows) |
| --- | --- | --- |
| FIXED | 2 | 22 |
| DISPOSITIONED | 60 | 73 |
| EXACT_BLOCKED | 56 | 91 |
| OPEN_EC | 85 (23 now, 62 wait) | 46 (12 now, 34 wait) |

Severity (as written; unchanged rule): BLOCKER 2, HIGH 8, MEDIUM 11, MEDIUM-LOW 1, LOW 28, INFO 9, UNRATED 173 (before: 2, 8, 11, 1, 21, 8, 152). The status-by-severity table is in `CROSS_CUTTING_REGISTER.md`. New residual rows keep the severity of their source row or UNRATED. FIXED and DISPOSITIONED here mean settled by a merged PR or an owner record, not independently verified.

Settled on merged evidence: TLX-R1, S2-F8 (non-ASCII part), RP5-5b-1..4, 6, 7 (compare_digest part), DSX-N3, N4, E2, DSN-ARGV, V5-R5-4, 5, 8, TLXV3-F3, KRT-CHUNKER, KRT-NEXUS-ECHO (identity part), V5-R5-1-TRACE and V5-R5-1-ADR3 (PR 1888). Dispositioned: V5-R5-6, TLX-C-F2, SKX-R6, A5-007-F4/F5, C-VERIF-WORDING, TLXV3-F4, KR-05, 07, 10, 15, 20. What each PR leaves open is a row: S2-F8-P46, RP5-5b-7-CLS, DSX-N3-RES, DSX-N4-RES, DSX-E2-RES, V5-R5-6-EXTRAS, C-VERIF-READING, KRT-NEXUS-ECHO-COST. KRT-D6-REPAIR was not reproduced by PR 1871 and is not settled.

V3 review rows: TLXV3-F1 (LOW, not fixed: the same Operator decision D-4 as MRP-DEFAULT-ALLOW; recommended option in neutral words: a bundle without the side-effect port does not authorize a side-effecting tool that no rule names), TLXV3-F2, F3, F4, R2 and the seven "not verified" items TLXV3-NV-1..7.

KRT-NEXUS-ECHO-COST (UNRATED in the register): usage is not measured on the ACP cognitive path, and aggregate_execution_metrics sums `cost or 0.0`, so an unknown cost is aggregated as zero. Product defect, owner EC, an agent can do it. Proposed severity MEDIUM (not stated by any source): spend is understated, no wrong effect is executed. Not accepted as a limitation. PR 1881 makes the answer paths report None and does not settle it.

OPEN_EC rows an agent can do now (12; files and test are in the register): V4-R1, SKX-D7, S2-F5, S2-F6, S2-F8-P46, MRP-RECON, DSX-F9, TLXV3-NV-2, TLXV3-NV-3, KRT-NEXUS-ECHO-COST, KRT-D6-REPAIR, PDC-XD12-REGRESSION.

New row V5-R5-1-CONFIG (EXACT_BLOCKED, owner AHS): the config_x ambient env gate is red on `intergrax/runtime/execution/budget/owner_accounting_factory.py::build_owner_accounting_from_environment`, an unclassified injectable environment read added by `67b261562` (PR 1842, AHS-XP-02). Unblocking input: AHS classifies the read in the gate or removes it.

The 34 rows that wait depend on ECS-S2-01-RP6 (final re-pin before ECS-S6-01), ECS-S5-43, ECS-S5-44, ECS-S6-01, an independent verifier, or an Operator decision named on the row. ECS-S2-03, ECS-S5-30 and ECS-S5-31 are done; the builder now rejects an OPEN_EC row whose settle text waits on them (`DONE_ITEMS`). Their records were re-read against each dependent row. None of them settles a row on its own; what each covers and what is left:

- ECS-S2-03 (`EVIDENCE.md`) re-pinned the base to `4cc2afcb9` and inventoried the 960-path window; it states "Per-path owners and witnesses for them were not feasible" and "No independent replay was run for any commit after `4dc76c0ea`". S2-F3 and S2-F4 stay open: left is the replay ledger rows for paths changed since the pin and a named owner and process for changes between merges, by ECS-S2-01-RP6. S2-F1 (compat members) and S2-F2 (the 24-file COMPAT-X set in parts) also belong to ECS-S2-01-RP6.
- ECS-S5-30 (`SURFACE_CLASSIFICATION_RECORD.md`) classified all 962 window paths (17 surfaces FULL_REQUAL_REQUIRED, 0 UNKNOWN) and states "B2: CLASSIFIED, replay and evidence OPEN" and that no blocker is closed. A5-007-F1, F2, B1 and B2 stay open (RP6, then ECS-S6-01 and the ARCH-FREEZE owner tasks). A5-007-B6 is "NOT_REPAIRABLE_IN_THIS_SCOPE" there with an external owner (AFS-W6-04 gate owner; PT-PB is an Operator decision), so it is now EXACT_BLOCKED.
- ECS-S5-31 (`REQUALIFICATION_BINDINGS.md`) "is not a requalification, changes no qualification status and reruns no PT-Q gate"; no replay ran. B:EQOA-A2-030 part c and B:CF-S5-36-BLOCKERS stay open with live targets (RP6, ECS-S6-01, the AFS-W6-04 owner; B4 to ECS-S5-44 or a separate verifier). For these two derived rows the settle text comes from the new `b_overrides` map in `CURATED_ROWS.json`.
- A5-007-F3 and A5-007: routing named: B3 ECS-S6-01, B4 ECS-S5-44 or a separate verifier, B5 the roadmap owner, B6 the gate owner.

Operator decisions named on rows: D-2 (accepted limitations: DSX-N4-RES, TLX-R2, SKX-O1, SKX-PROMPT, V4-R2), D-4 (MRP-DEFAULT-ALLOW with TLXV3-F1, V4-R3, C-VERIF-READING, C-CONFIG-X, C-GOV-X, C-CTRL-X), D-5 (C-COMPAT-X, C-EBH-567, C-REPLAY-X, KR-08). Environment freeze or extras: DSX-F7, DSX-N3-RES, DSX-E2-RES, TLXV3-NV-1, V5-R5-6-EXTRAS, SKX-QDRANT, PDC-D3-F02-EXTRAS, KR-06, KR-12. Other owners: AHS (V5-R5-1-STATE, V5-R5-1-CONFIG), ARCH-FREEZE (A3-012-L1, A3-012-L2, KR-08, KR-09, TLXV3-F2 with AFS-W2-09; D-2 applies to TLXV3-F2 only if the Operator accepts the limit instead of a migration), the AFS-W6-04 gate owner (A5-007-B6).

## 4. Acceptance clauses (producer view, nothing claimed)

| Clause | State | Reason |
| --- | --- | --- |
| Every cross-cutting finding dispositioned or exact-blocked on an external owner | NOT MET | 46 rows are OPEN_EC. |
| 0 EC-owned unresolved BLOCKER | MET by the register content | No OPEN_EC row has severity BLOCKER. This holds only for severities as written; unrated rows could hide one, which the independent verification must test. |
| Independent verification recorded | OPEN | A separate later item; this is the producer part. |

## 5. Not read, limits

- Each population file is exactly one of: cited by a row (30), `read_no_row` with a statement and a disposition (41), or `not_read` with a reason (11). The 11 unread files: eight jsonl data files and `PATH_REQUALIFICATION.json` (data behind records that were read), `CAMPAIGN_B_CLOSURE_SUMMARY.json` (counts), and `ECS-S2-01/REPIN_2_INDEPENDENT_VERDICT.md` (not opened; its findings are carried by REPIN_3 and REPIN_4).
- The `read_no_row` statements record what was read; they are the producer's reading, for the verifier to challenge.
- Some evidence rests on records, not runs: the KR rows (owner register, not re-run) and the DSX and TLX fixes (PR records). No product test was run by this item.
- Outside the rule: `ECS-S3-09/*` was read only for the severity lines of `W4_ACCOUNTING.jsonl`; the enterprise debt register was not checked for current state. `xd_12` is registered as KR-31 (resolved by PR 1433) and was seen red again in the PR 1871 run; not re-run here.
- Dispositions of Campaign B rows are taken from the closure rows and verdict 5; their correctness is for the independent verification (ECS-S5-44).

## 6. Runs

Recorded in the pull request description (commands and exit codes). New test invariants: every population file in exactly one home, a statement for each read file, a reason for each unread file, every exact blocker with four parts and an external owner, and F-1 tied to MRP-DEFAULT-ALLOW. One red mutation each was run and restored.
