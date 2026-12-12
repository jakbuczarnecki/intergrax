# ECS-S3-09 independent verdict 8: PR 1713 (follow-ups to verdict 7)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (item ECS-S3-09).

## Subject and independence

- PR 1713, branch `ecs-s3-09-v7`, subject revision `4a086ab3cda3d7b094ca8875f91498e412e62832` (equal to the PR head when checked). Two commits on `development`, 12 files.
- A separate agent session (role verifier, item ECS-S3-09-V8). It produced none of the checked files. It may share a model family with the producer; this is an agent-session verdict, not a human acceptance and not a qualification status.

## Verdict (a): the PR as a truthful, mergeable record: PASS (with findings, none blocking)

Every V7 point is corrected at its cause or correctly left open; no status is promoted and no gate or test is weakened. The builder reproduces its outputs with no tracked change. Two blocker texts changed without a fresh verdict (V8-1) and one blocker text omits information the register already holds (V8-2); neither makes the record false.

## Verdict (b): item Acceptance, read literally: NOT MET

| Acceptance clause | Result | Note |
|---|---|---|
| All 174 W4 rows carry a spec 1.8 disposition | NOT MET | 147 dispositions, 27 exact blockers; an exact blocker is not a disposition. A7-033 moved from blocker to `CLOSED_WITH_EVIDENCE` (not a word of the 1.8 definition; it stands for a settling owner decision, OD-EQO-09=A, see V8-4) |
| The other rows are listed for their owning S5 task | MET | the 12 S5 rows are unchanged by this PR (no S5 row is among the 16 changed rows); a listing is not a disposition |
| 186 of 186 rows accounted | MET | 186 unique rows base and head |
| Earlier dispositions (34) unchanged | NOT MET | read literally: 27 untouched, 2 keep the disposition but gained evidence or a pointer (A8-005, A8-008), 5 superseded (A2-033, A2-036, A2-044, A2-046, A3-017). The record says "29 unchanged", true only for the disposition word |
| No BLOCKS impact removed without D-2 | MET | `arch_freeze_impact` of all 186 rows equals the base |
| Every disposition independently verified | NOT MET at the subject revision | 13 rows are now ingested from verdict 7; A7-033 has none (pending); A7-034 and A3-001 keep a verdict that predates their changed text (V8-1). After this file is ingested the clause can be MET for the dispositions; the 27 blockers stay blockers |

## No weakening

- Checklist: only prose in the live-scoped paragraph and 17 blank lines removed; the 225 criterion rows and every status cell are unchanged; the 8 off-vocabulary status strings are unchanged.
- Accounting data: 16 rows differ from the base: 13 gain a verdict and lose `PENDING_REVERIFICATION`; A3-001 and A7-034 change blocker text; A7-033 changes disposition. `arch_freeze_impact`, severity and owning task differ nowhere.
- Tests: one count `37 -> 36` (the A7-033 blocker leaves; 27 exact blockers plus 9 routed remain 36); the other changes add tests. The replay-x fix binds the real registers by an import before patching; no assertion is removed.

## Per-row findings: the changed W4 rows

Rows judged here; the builder may read this table (first word of the verdict cell).

| Finding | Verdict | Basis |
|---|---|---|
| A7-033 | ACCEPT with conditions | the 14 mapping rows match, uid by uid, line by line, owner by owner, against the A7 entries (14 with `owner=OWNER_MISSING`), the register (one `A7_ENTRY` row each, `owner_raw=OWNER_MISSING`, `owner_ref` set, `owner_status=CONFIRMED`) and ECS-S3-12 (`CONFIRMED`, same owner, cohort `GAP:MISSING`); no entry is missing or double. Conditions: (1) the owner is a program-level accountable owner (DP-47 model); `accountable_person` is empty by design; (2) the confirmation is the Operator decision OD-EQO-09=A in aggregate ("120 gap owners"), not a per-row Operator choice; (3) the source registers still show no owner column, the finding's own scope sentence is therefore true of the sources and false of the consolidated register; (4) `README.md` section 10 of the register still says the 14 entries need Operator assignments (stale, V8-3) |
| A7-034 | ACCEPT as exact blocker | the 37 named `reg_id` equal the 37 `UNRATED` rows of the register exactly (no missing, no extra); the reopen-condition claim is true (every row carries one). Text incomplete: V8-2 |
| A3-001 | ACCEPT as exact blocker | the stale sentence is fixed, the table is fixed (9 table blocks, each with a header; 225 rows before and after), no status changed; what stays open is the status-qualifier decision for the 8 off-vocabulary cells. The blocker names five of the eight rows and says "and others" (V8-5) |

### Does A7-033's own acceptance condition hold

The finding's invariant is "every active exception or debt has an accountable owner" and its recommendation "Register owners assign owners". Judged by the register of record (`register.jsonl`, 1073 rows, every `owner_status=CONFIRMED`) and the ECS-S3-12 record (1073 of 1073 `CONFIRMED`, independent review ACCEPTED), the condition holds for the 14 entries at program level. The mapping alone does not prove it; the Operator decision OD-EQO-09=A (2026-11-26) does, and ECS-S3-12 review ACCEPTED it, noting the decision names the 120 owners by count and cohort, not row by row. Judgement: ACCEPT with the four conditions above. If the Operator wants a named person per row (`accountable_person`), the condition does not hold, but no document asks for that.

## Checks by number

1. V7-1: the live-scoped paragraph now lists exactly the table's live sub-rows (REG-08, SEC-01/05/06/09, REL-03/05/08/09/10/11, PRD-04/11/12 plus the named PRD-01/02/03/08, SEC-04); compared with the 18-row table: complete. V7-2: fixed, no status touched. V7-3: A7-033 dispositioned by evidence (above). V7-4: the 37 rows are named. V7-5: relative imports are resolved. V7-6: fixed by import order in the closure-counter file; the failing order (counter file, then mechanical gates) now passes. V7-7: the dangling sentence is gone; OD-REM-06 C8 (every open FRZ criterion classified) is still not met by this PR, as before.
2. A7-033: see the row and the section above.
3. A7-034: 37 of 37 match. A3-001: the narrowed blocker covers the open decision; see V8-5.
4. Ingestion: exactly the 13 rows of the verdict 7 per-row table change; each maps ACCEPT to CONFIRMED, rejecting any other word (a test covers it). Hidden conditions: "ACCEPT as exact blocker" (A2-033, A2-036, A2-044, A2-046, A3-017) becomes `CONFIRMED` on a row whose disposition is `EXACT_BLOCKER`, so it confirms the blocker, not a disposition; A3-017 also carries the producer's own HRN-04 assignment and no HRN-07 node; A5-008 carried "see V7-5" (now fixed); A8-005 carried "pruning of package lists not verified"; A8-008 carried "heading still says owner to confirm" (still true: `AUTONOMOUS_WORK.md` line 139). None is recorded in the accounting row.
5. The 27 exact blockers in `W4_BLOCKER_CHECK.jsonl` all carry revision (40 hex), required input, unblock route and accountable owner in the text, plus `consulted` and consumer in the check; the 9 routed blockers likewise. Settled now from repository evidence without an Operator decision: none in full. Partly: A7-034 (V8-2: 25 of 37 rows hold a rater's proposed HIGH awaiting only the Operator's confirmation under the severity rubric; 12 are `UNRATED` because the cited claim no longer matches the revision) and A7-023 (the owner part of 4 of its 10 entries is now in the register after the same mapping; ticket or accepted-limitation records are still open, so the row stays a blocker).
6. The 34 earlier findings: 5 changed (A2-033, A2-036, A2-044, A2-046, A3-017; `DELIVERED_EARLIER -> EXACT_BLOCKER`, because verdicts 5/6 rejected the earlier delivery and the producer recorded a successor), 2 gained evidence without a disposition change (A8-005, A8-008), 27 untouched. This PR changes none of the 34 dispositions; it adds a verdict to 7 of them. "34 earlier unchanged" does not hold literally (see clause table).
7. `scripts/check_no_upward_application_imports.py`: relative resolution is correct for `__init__.py` and ordinary modules (the package is the directory in both cases); a relative import above the root is dropped. At HEAD the scan prints `no upward application imports: OK`. Planted `intergrax/runtime/_plant_v8.py` with `from ..applications import host` and with `from .. import applications`: both reported, exit 1; an `__init__.py` with `from . import applications` in a new package is correctly not reported (resolves to the package's own `applications`). Planted file removed; `git status` clean; scan clean again. Edge: V8-6.
8. The builder has no `--check` flag (`main()` ignores arguments); a plain run rewrote all outputs with no tracked change. Reproduction holds.

## Findings

| ID | Severity | Finding |
|---|---|---|
| V8-1 | LOW | A7-034 and A3-001 changed blocker text and `blocker_check` but keep `CONFIRMED` from `W4_INDEPENDENT_VERDICTS_S3_09.md` for the old text, with no closure correction and no `PENDING_REVERIFICATION`; A7-033 was handled the other way. Rows in the table above supply fresh verdicts the builder can ingest. |
| V8-2 | LOW | The A7-034 blocker asks for "owner-supplied severity" for 37 rows and says "register owners". `severity_rating_log.jsonl` holds one record per row: 25 are "Proposed HIGH, awaiting Operator confirmation" (rubric section on BLOCKER/HIGH: the Operator confirms before the value is written), 12 stay `UNRATED` because the evidence no longer matches. The accurate unblock input is the Operator's confirmation of 25 proposals and an owner restatement of 12 stale claims. The text hides that most of the work is already done. No input is invented by naming it. |
| V8-3 | LOW | `enterprise_debt_register/README.md` section 10 (2026-11-17) still says the 14 OWNER_MISSING entries need assignments by the Operator; OD-EQO-09=A (2026-11-26) superseded it. A reader of the register README reaches the opposite conclusion to the A7-033 closure. Correct by a note, not by edit of history. |
| V8-4 | INFO | `CLOSED_WITH_EVIDENCE` is not in the 1.8 disposition list. Three rows use it (A3-018, A6-008, A7-033), as did the base. Mapping to a settling owner decision (A7-033) or justified no-action is the producer's; the spec does not define the label. |
| V8-5 | LOW | The A3-001 blocker names FRZ-EVOL-01/06/08/09/10 "and others". The eight cells are EVOL-01/06/07/08/09/10, FRZ-FRZ-11 and AUD-10. The remaining open item is stated, but not exhaustively named. |
| V8-6 | INFO | `_import_base` accepts one level too many: for package `intergrax.runtime`, `from ...applications import x` resolves to top-level `applications` and is flagged, although Python raises `ImportError` for that statement. A false positive on code that cannot run; no such import exists. The test `....` case (one level more) returns `None` as intended. |
| V8-7 | INFO | The record statement "29 unchanged" counts dispositions only; the two evidence-changed rows (A8-005, A8-008) and the seven rows with a closure correction are not "unchanged" in the literal sense of the acceptance clause. |

## Checks run

- One pytest process, no `-n`: the s3_09 accounting file, `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py`, `test_roadmap_replay_x_closure_counter_integrity.py` then `test_roadmap_replay_x_mechanical_exit_gates.py` (the order that failed in verdict 7): 84 passed.
- `scripts/check_no_upward_application_imports.py` at HEAD: clean; plant and restore done as above.
- Builder rerun: no tracked change. Base and head `W4_ACCOUNTING.jsonl` compared field by field (16 rows differ, all listed above).
- Own recomputation: A7 entries (14), register rows by `origin.id`, ECS-S3-12 confirmations, UNRATED set (37), checklist table blocks and row counts (225).
- `igx_goal test-claim` and `test-record` were not run for this verdict.

## Not verified

- Broad or full-tier test runs; the producer's test totals.
- Live settings, external audits, and the sources of the 27 blockers beyond the fields listed in check 5; the content of OD-EQO-09=A beyond its quoted text and the ECS-S3-12 review.
- That the owners chosen for the 14 entries (ARCH-FREEZE, PROD-Q, MCP-SERVER-X) are the right ones on the merits; only that the register and ECS-S3-12 agree.
- A8-005 pruning of package lists; the A8-012 and A6-005 evidence beyond what verdict 7 states.
