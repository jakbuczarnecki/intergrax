# ECS-S5-42-D4: cross-cutting register, producer record (update of D, D2 and D3)

Item: ECS-S5-42-D4 (producer; D, D2 and D3 earlier). Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, ECS-S5-42, section 1.8, contracts C-DSP and C-AUD.

**This record does not claim the ECS-S5-42 criterion.** Independent verification is a separate later item. ECS-S5-32 and ECS-S5-34 are still open.

**D5 (ECS-S5-42-D5) update:** input revision `development` @ `ce1d02775bf836c8db4fcecffe7c1b01854beb96` (PR 1989, P37). Sections 12 to 16 below are the D5 state and supersede the counts of sections 8 to 11; this record does not claim the criterion, and no independent verification is claimed.

**D6 (ECS-S5-42-D6) update:** input revision `development` @ `0f87e79c0332c7134a6492b402ba0cbe6b279fa4` (PR 1987). Sections 18 to 22 below are the D6 state and supersede the counts of sections 16 and 17 where they differ. The generated register is the state; this record is the reading.

Input revision of D4: `development` @ `eb6cc42ef97953ab57c356db8e6dbd34581ef6a6` (PR 1947, AHS-W1-03). D4 updates the D3 register (271 rows at `5af3f6a09`) for the packages ECS-S5-42-P27 to P31 (PRs 1942, 1943, 1941, 1946, 1948) and PR 1939 (AFS-W3-22-P18); the new state is in sections 8 to 11, which also say where the older text below is superseded. The D3 text below (sections 1 to 7) describes the state at `5af3f6a09` unless a D4 section corrects it.

Input revision: `development` @ `5af3f6a09c6af43b826a7e1766d5cdd0a1b9f19a` (PR 1924, ECS-S2-01-RP6). This is the update item ECS-S5-42-D3 over the D2 register (232 rows at `2ca908197`, PR 1888), which updated the first register (PR 1852, 203 rows). D3 adds PRs 1892, 1896, 1900, 1902, 1903, 1905, 1906, 1908, 1913, 1914, 1917, 1920-1923, 1926, 1927, 1929 (P9 to P26), the independent verdicts V2 (`INDEPENDENT_VERDICT_ROWS.md`, PR 1919) and V3 (`INDEPENDENT_VERDICT_ROWS_2.md`, committed verbatim, sha256 `1bc05341f0352ec43a2e009a2b6b38ecf83210c45fc5f4a20b5961dbcf7ff3f8`) and `ECS-S2-01/REPIN_6.md`. Earlier text below that cites `2ca908197` describes the D2 state.

Correction of a citation: the V2 record `INDEPENDENT_VERDICT_ROWS.md` names its specification as `docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`. That path does not exist; the specification is `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`. The V2 record is left as written; this is the correction. PRs used as evidence: 1860 and 1861 (P1), 1864 (P3), 1865 (P2), 1867 (P5), 1870 (P6), 1871 (P4). PR 1881 (P7) is in; it does not settle the cost row. PR 1888 (P8) is merged (head ca3783d8a, merge commit 2ca908197) and settles V5-R5-1-TRACE and V5-R5-1-ADR3. ECS-S2-03, ECS-S5-30 and ECS-S5-31 are done (accepted roadmap items); no row waits on them any more, see section 3.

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

| Status | D2 (232 rows, `2ca908197`) | Now (271 rows, `5af3f6a09`) |
| --- | --- | --- |
| FIXED | 22 | 48 |
| DISPOSITIONED | 73 | 85 |
| EXACT_BLOCKED | 91 | 104 |
| OPEN_EC | 46 (12 now, 34 wait) | 34 (17 now, 17 wait) |

FIXED and DISPOSITIONED mean settled by a merged PR or an owner record, not independently verified. Each claim below was checked against code and tests at `5af3f6a09`, not against PR titles.

**Status changes of existing rows (46 OPEN_EC at D2):**

- OPEN_EC to FIXED (commit, test): V4-R1 (P10, PR 1902, `_CurrentEngineAgentExecutor`), TLXV3-NV-2 (P16, PR 1906), TLXV3-NV-3 (P10), S2-F5 and S2-F6 (P11, PR 1900), KRT-NEXUS-ECHO-COST (P9 PR 1892 with P12 PR 1896).
- OPEN_EC to DISPOSITIONED: SKX-D7 (P10: store port with in-memory default; limit stated, no durable backend), V5-R5-2 (V2 read), DSX-F9 (P23, V2; residue is new row DSX-F9-3), S2-F2 (REPIN_6 section 6; residue in S2-F3-RP7 and S2-F1), S2-F3 (green at the RP6 base; remainder is the new open row S2-F3-RP7), S2-F4 (REPIN_6 section 9 names the owner and process: ECS-S2-01-RP7), S2-F8-P46 (P11, P15, P23; V2 mutated only 7 of 59 rows), TLXV3-NV-4 (V2, with D1 fixed by P21 and D2, D4 open), TLXV3-NV-5 (V2 then V3 read 39 files), MRP-RECON (P14, P17, P18; the proof run was not rerun), EDER-N-REG (the test passes at `5af3f6a09`; the closing commit was not identified).
- OPEN_EC to EXACT_BLOCKED: V4-R8 (Operator, D-2), V5-R5-1 (AHS and the verifier of verdict 5), CUR-B4 (external Protocol 03 reviewer or Operator, D-2), TLX-C-F5 (Operator, real PostgreSQL), SKX-D8 and SKX-D9 (Operator, D-2), S2-F1 (Operator, classifier source `COMPAT_EXACT_DELTA.json`: RP6 re-pinned but the 20-against-12 delta stays red), RP5-5b-5 (Operator, D-4), A5-007-F3 (the orchestrator: the routing B3, B4, B5, B6 is not written), MRP-OPPROFILE (Operator, D-4, live wait lkw-indexing-operation-profile), A2-001 (Operator, CUR-B1 and CUR-B2), KRT-D6-REPAIR (the 92-file list of verdict 5 was never recorded, so the order dependence is not reproducible; D-2).
- Stays OPEN_EC, text updated for RP6 merged and RP7 named: A5-007-F1, A5-007-F2, A5-007-B1, A5-007-B2, A5-007, and the b_overrides of B:EQOA-A2-030 and B:CF-S5-36-BLOCKERS. Unchanged: CUR-B3, CUR-B5, A5-007-B3, B4, B5, TLXV3-NV-7, B:EQOA-A2-027, B:EQOA-A2-023, B:EQOA-A3-019 (all wait on ECS-S6-01, ECS-S5-44 or a verifier).
- PDC-XD12-REGRESSION stays OPEN_EC (now): P13 (PR 1905) mapped 19 modules, but the test is red again at `5af3f6a09` for 5 modules touched later (marketplace `uca_acquisition_strategy`, `admission_wiring`, `governance_evidence_persistence`, `meaningful_side_effect_authorization`, `mse_hitl_effect_gate`). Smallest fix: map them in `changed_since_impact_map.v1.json`.

**New rows:** from V2: V2-QW-1, V2-IF-1, V2-AA-1, V2-AA-2, TLXV3-NV-4-D1, DSX-F9-1, DSX-F9-2, S2-F8-P46-D1 (FIXED, P20 to P23); DSX-F9-3, TLXV3-NV-4-D2, TLXV3-NV-4-D4, V2-QW-2, V2-AA-RES, V2-APPROVER-EQ (OPEN_EC). From V3: V3-F1 to F4 (FIXED by P24, P25, P26), V3-F5 (DISPOSITIONED, legacy guard on claim), V3-F6 to V3-F13 (FIXED by P24, P25, P26), V3-F5-RES, V3-F6-RES, V3-F9-RES, V3-RES-LEDGER, V3-RES-IDEMP-INMEM, V3-INFO (OPEN_EC), V3-LIVE-STORES (EXACT_BLOCKED, Operator, no live Redis, Cassandra or PostgreSQL), S2-F3-RP7 (OPEN_EC waits ECS-S2-01-RP7), R-POLICY-BUNDLE, R-STEP-USAGE, R-FINALIZE-TRACKER, R-BOOTSTRAP-LATCH (OPEN_EC, section 7).

**Claims of the order that turned out wrong or only partly true:** (1) F12 and F13 of V3 are not residuals: PR 1926 (P24) fixed both (RLock across mutate and persist, `_fenced` superseded ledger) with `test_concurrent_consumption_in_one_run_is_one_locked_step` and `test_superseded_ledger_refuses_every_later_write`; they are FIXED. (2) RP6 did not settle S2-F1: the exact shim delta stays red by design (Operator decision). (3) KRT-D6-REPAIR cannot be settled: the 92-file list was never recorded. (4) PDC-XD12-REGRESSION is not closed by P13: five new modules are unmapped at the head. (5) EDER-N-REG no longer fails at the head, so it is not a debt-register triage any more.

Settled on merged evidence (kept from D2): TLX-R1, S2-F8 (non-ASCII part), RP5-5b-1..4, 6, 7 (compare_digest part), DSX-N3, N4, E2, DSN-ARGV, V5-R5-4, 5, 8, TLXV3-F3, KRT-CHUNKER, KRT-NEXUS-ECHO (identity part), V5-R5-1-TRACE and V5-R5-1-ADR3 (PR 1888).

V3 review rows (D2): TLXV3-F1 (LOW, not fixed: the same Operator decision D-4 as MRP-DEFAULT-ALLOW; recommended option in neutral words: a bundle without the side-effect port does not authorize a side-effecting tool that no rule names), TLXV3-F2, F3, F4, R2 and the seven "not verified" items TLXV3-NV-1..7.

New row V5-R5-1-CONFIG (EXACT_BLOCKED, owner AHS): the config_x ambient env gate is red on `intergrax/runtime/execution/budget/owner_accounting_factory.py::build_owner_accounting_from_environment`, an unclassified injectable environment read added by `67b261562` (PR 1842, AHS-XP-02). Unblocking input: AHS classifies the read in the gate or removes it.

Rows that wait (17) depend on ECS-S2-01-RP7 (closing re-pin, named only in `REPIN_6.md`), ECS-S5-44, ECS-S6-01, an independent verifier, or an ARCH-FREEZE owner task. ECS-S2-03, ECS-S5-30 and ECS-S5-31 are done; the builder rejects an OPEN_EC row whose settle text waits on them (`DONE_ITEMS`). ECS-S2-01-F2 (running) classifies the AHS-XP-03 memory stores (REPIN_6 section 7) and ECS-S2-01-RP7 covers the later heads; both are cited as owners of what they cover and neither is claimed as done.

Operator decisions named on rows: D-2 (accepted limitations: DSX-N4-RES, TLX-R2, SKX-O1, SKX-PROMPT, V4-R2, V4-R8, SKX-D8, SKX-D9, CUR-B4, KRT-D6-REPAIR, V5-R5-1), D-4 (MRP-DEFAULT-ALLOW with TLXV3-F1, V4-R3, C-VERIF-READING, C-CONFIG-X, C-GOV-X, C-CTRL-X, RP5-5b-5, MRP-OPPROFILE), D-5 (C-COMPAT-X, C-EBH-567, C-REPLAY-X, KR-08). Environment freeze or extras: DSX-F7, DSX-N3-RES, DSX-E2-RES, TLXV3-NV-1, V5-R5-6-EXTRAS, SKX-QDRANT, PDC-D3-F02-EXTRAS, KR-06, KR-12, TLX-C-F5, V3-LIVE-STORES. Other owners: AHS (V5-R5-1-STATE, V5-R5-1-CONFIG), ARCH-FREEZE (A3-012-L1, A3-012-L2, KR-08, KR-09, TLXV3-F2 with AFS-W2-09), the AFS-W6-04 gate owner (A5-007-B6), the orchestrator (A5-007-F3).

## 4. Acceptance clauses (producer view, nothing claimed)

| Clause | State | Reason |
| --- | --- | --- |
| Every cross-cutting finding dispositioned or exact-blocked on an external owner | NOT MET | At `5af3f6a09` (D3): 34 rows OPEN_EC. At `eb6cc42ef` (D4, section 9): 29 rows OPEN_EC, 11 an agent can do now (files and test on each row) and 18 that wait on ECS-S2-01-RP7, ECS-S6-01, ECS-S5-44, the roadmap owner or an Operator or ARCH-FREEZE owner. |
| 0 EC-owned unresolved BLOCKER | MET by the register content | No OPEN_EC row has severity BLOCKER (also at D4). Holds only for severities as written; the UNRATED count is in `CROSS_CUTTING_REGISTER.md` and the independent verification must test it. |
| Independent verification recorded | OPEN | A separate later item; this record is the producer part and does not claim it. |

## 5. Not read, limits

- Each population file is exactly one of: cited by a row (30), `read_no_row` with a statement and a disposition (41), or `not_read` with a reason (11). The 11 unread files: eight jsonl data files and `PATH_REQUALIFICATION.json` (data behind records that were read), `CAMPAIGN_B_CLOSURE_SUMMARY.json` (counts), and `ECS-S2-01/REPIN_2_INDEPENDENT_VERDICT.md` (not opened; its findings are carried by REPIN_3 and REPIN_4).
- The `read_no_row` statements record what was read; they are the producer's reading, for the verifier to challenge.
- Some evidence rests on records, not runs: the KR rows (owner register, not re-run) and the DSX and TLX fixes (PR records). No product test was run by this item.
- Outside the rule: `ECS-S3-09/*` was read only for the severity lines of `W4_ACCOUNTING.jsonl`; the enterprise debt register was not checked for current state. `xd_12` is registered as KR-31 (resolved by PR 1433) and was seen red again in the PR 1871 run; not re-run here.
- Dispositions of Campaign B rows are taken from the closure rows and verdict 5; their correctness is for the independent verification (ECS-S5-44).

## 6. Runs

Recorded in the pull request description (commands and exit codes). New test invariants: every population file in exactly one home, a statement for each read file, a reason for each unread file, every exact blocker with four parts and an external owner, and F-1 tied to MRP-DEFAULT-ALLOW. One red mutation each was run and restored.

## 7. Residuals named by the order of ECS-S5-42-D3

Verified by reading the code at `5af3f6a09` (no run): the out-of-order `release_child_budget` (no descendant check, `ledger.py`), the per-instance lock, the legacy Redis key guard on claim only, the in-memory idempotency reconcile without a lease check, the PostgreSQL cancel that raises after 5 s while the driver cancel may finish late, legacy correlation rows decoded without `query_tenant_id`, repeated worker failure only logged and no lease renewal, replay `int(u[1])` truncation, approver equality by exact string, `evaluate_meaningful_side_effect` stamping no bundle, `step_usage.py` under-count and per-execution-id delta, `finalize_llm_tracker` with no caller, and the `_BOOTSTRAPPED` early return. Each is an OPEN_EC row with an owner (ECS-S5-42, next package), files and a test. Rows R-POLICY-BUNDLE, R-STEP-USAGE, R-FINALIZE-TRACKER and R-BOOTSTRAP-LATCH have no source record other than the order, so their severity is UNRATED and they cite this section.

Not verified: TLXV3-NV-4-D4 (declarative invoker blocking the loop, shared `binding.user_id`), the backfill half of V3-F6-RES, the 14 V3 INFO notes (row V3-INFO), the cited `bootstrap` smallest fix, and whether the 17 now-rows are free of other callers. Not run: the LKW proof run, the COMPAT-X and replay sets at the head, any live Redis, Cassandra or PostgreSQL test, the full test suites. The tests named as evidence of FIXED rows were not re-run by this item except as listed in the pull request. P41 and `experience_strategy` rows of S2-F8-P46 are labelled no behaviour to witness and were not challenged.

## 8. V3 INFO notes (D4 triage at `eb6cc42ef`)

Each of the 14 INFO notes of `INDEPENDENT_VERDICT_ROWS_2.md` section 4 was checked against the code and tests at `eb6cc42ef` (read, not trusted from the PR text). Row V3-INFO is DISPOSITIONED as delivered_fix only because every note has its own outcome below; the open ones are rows.

| Note | Outcome |
| --- | --- |
| N1 Redis store reads bytes keys only | Not fixed. get_status and get_completed_result use `data.get(b"status")`; row V3-INFO-N1. |
| N2 queue worker wiring default SQLite checkpoint store | Fixed in part (PR 1948): opened clients are closed if worker creation fails. The default store is still fixed; row V3-INFO-N2. |
| N3 checkpoint store corruption | Fixed in part (PR 1948): the save path raises CheckpointDurableCorruptionError. get_latest still lets a raw validation error through; row V3-INFO-N3. |
| N4 decision checkpoint unconditional update | Fixed (PR 1948): snapshot_revision is bumped; test_unconditional_checkpoint_update_bumps_snapshot_revision. |
| N5 NULL checkpoint revision | No change. The store refuses the row (fails closed) and the startup migration back-fills NULL. Not re-run by D4. |
| N6 outcome without intent | Documented no-change (PR 1948): put_outcome docstring and a test. |
| N7 activation store persist_hook | Not changed by any package; row V3-INFO-N7. |
| N8 request digest omits tenant_id | Not changed by any package; row V3-INFO-N8. |
| N9 live claim with another operation or owner | Both refuse execution; Redis raises, SQLite and in-memory return BLOCKED_ACTIVE. Row V3-INFO-N9. |
| N10 compensation enqueue | Fixed (PR 1948, setdefault). |
| N11 LIKE escaping | Fixed (PR 1948, _escape_like and ESCAPE). |
| N12 set_decision write lock | Fixed (PR 1948, BEGIN IMMEDIATE). |
| N13 PostgreSQL execute rollback | Fixed (PR 1948). |
| N14 snapshot decoder | Fixed (PR 1942, _require_int and _require_float refuse bool, negative, NaN, inf). |

Rows below carry the producer's own text; none of them is an accepted limitation.

- V3-INFO-N1 (INFO)
- V3-INFO-N2 (INFO)
- V3-INFO-N3 (INFO)
- V3-INFO-N7 (INFO)
- V3-INFO-N8 (INFO)
- V3-INFO-N9 (INFO)

## 9. New residual rows and package verification (D4)

New rows from the order of ECS-S5-42-D4 (severity is the producer rating; the independent verification tests it):

- R-PROMO-APPROVER-EQ (LOW, producer rating): `promotion_bridge.py` line 360 tests `approval.approver_id in {requested_by, user_id, auth_subject, created_by}` by exact string. requested_by and the principal ids are stripped by canonical_principal_id_from_request_identity; approver_id is stored as given. A case or whitespace variant passes, so the check is a real but narrow bypass (the requester cannot write approvals).
- R-REDIS-CLUSTER-CLAIM (UNRATED): the two-key claim script of PR 1943 is not Redis Cluster safe (the store docstring says so); no live Redis or Cluster run.
- R-WORKER-LEASE-LOG-TEST (UNRATED): the lease-overrun log is tested through its helper only.
- R-FINALIZE-TRACKER-PATHS (UNRATED): finalize_llm_tracker is pinned by a source-text assertion; only the normal-completion path was read.
- R-J-REUSE-STALE (UNRATED): all 5 J reuse entries are stale since PR 1946 (J-01 sha 8656fb7d8; J-02, J-04, J-07, J-08 sha e6020efc3).

Rows set FIXED (15) after reading the merged diff and the test at `eb6cc42ef`; the caveat is in each row note: V3-RES-LEDGER and V2-AA-RES, R-STEP-USAGE, R-FINALIZE-TRACKER (PR 1942); V3-F5-RES, V3-F6-RES, V3-F9-RES, V3-RES-IDEMP-INMEM (PR 1943); TLXV3-NV-4-D2, TLXV3-NV-4-D4, V2-APPROVER-EQ, R-POLICY-BUNDLE, R-BOOTSTRAP-LATCH (PR 1941); DSX-F9-3 (PR 1946); PDC-XD12-REGRESSION (PR 1939, test run exit 0).

Rows a package claimed but that are not FIXED: V2-QW-2 (PR 1941 documented the lease limit, logs the overrun and settles a mismatch row; it added no renewal and no handler time bound, so the handler can still be reclaimed after 300 s). Fixed only in part, and still FIXED because the row demanded less than the ideal: TLXV3-NV-4-D2 (a typed error, not an UNKNOWN status), V3-F9-RES (connection discard instead of a generation check; fake connection only), V3-F5-RES (fail-closed readers; the cluster limit is the new row).

ECS-S2-01-F2 (PR 1931) was running in D3 and is merged. ECS-S2-01-RP7 is running and not merged: the rows owned by it (S2-F3-RP7, A5-007, A5-007-F1, A5-007-F2, A5-007-B1) stay OPEN_EC with text that says so.

## 10. Remaining OPEN_EC rows: possible now and waiting

Possible now (11, each has files and a test on its row): V2-QW-2 (lease renewal on the task-row claim), V3-INFO-N1, V3-INFO-N2, V3-INFO-N3, V3-INFO-N7, V3-INFO-N8, V3-INFO-N9, R-PROMO-APPROVER-EQ, R-REDIS-CLUSTER-CLAIM, R-WORKER-LEASE-LOG-TEST, R-FINALIZE-TRACKER-PATHS. Each file path was checked to exist at `eb6cc42ef`.

Waiting (18): S2-F3-RP7, A5-007, A5-007-F1, A5-007-F2, A5-007-B1 (ECS-S2-01-RP7 merge); A5-007-B2, A5-007-B3 (ECS-S6-01 and the ARCH-FREEZE FCS owner); A5-007-B4 (ECS-S5-44 or a separate verifier); A5-007-B5 (roadmap owner); CUR-B3, CUR-B5, TLXV3-NV-7, R-J-REUSE-STALE (ECS-S6-01); B:EQOA-A2-023, B:EQOA-A2-027, B:EQOA-A2-030, B:EQOA-A3-019, B:CF-S5-36-BLOCKERS (Operator, ARCH-FREEZE owner tasks, ECS-S2-01-RP7 and ECS-S6-01 as the row text names).

## 11. Runs and limits (D4)

The D4 item changed no product code. Evidence runs at `eb6cc42ef` (all exit 0): `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py` 3 passed; the P27, P28, P29 and P31 unit test files (177 passed); `test_meaningful_side_effect_bundle_provenance.py` and `tests/qualification/dist_scale_x/test_dist_scale_x_review_defects.py` (79 passed, 1 skipped: the J reuse entries are stale, NOT RUN). Builder `--check`, the register test file and the status mutation are listed in the PR description with their exit codes.

Limits: no live Redis, PostgreSQL or Cassandra run of the P26, P28 or P31 code (row V3-LIVE-STORES, EXACT_BLOCKED on the Operator); nothing here is independently verified; the stale-head count of the replay freshness test was not recomputed.

## 12. D5: new rows (ECS-S5-42-D5)

Rows added by D5 (one line each; the severity is UNRATED, a producer reading only):

- R-LEDGER-CLAIM-RENEWAL (UNRATED): fixed by PR 1970 (P35).
- R-WAKE-ROW-CLAIM-RENEWAL (UNRATED): fixed by PR 1979 (P36).
- R-TOOL-CLAIM-RENEWAL (UNRATED): fixed by PR 1989 (P37).
- R-FROZEN-EXC-CONTEXTLIB (UNRATED): fixed by PR 1962 (P34).
- R-REG-1941-REENTRY (UNRATED): regression of PR 1941, repaired in PR 1958.
- R-REG-1941-BINDING-TEST (UNRATED): regression of PR 1941, repaired in PR 1954.
- R-REG-1955-ACTIVE-CLAIM (UNRATED): regression of PR 1955, repaired in PR 1962.
- R-REG-ECS-GATES-1950 (UNRATED): regressions of earlier ECS-S5-42 packages, repaired in PR 1950.
- R-TOOL-THREAD-AFTER-RETURN (UNRATED): open, EC can work on it now (corrected: the claim is settled UNCERTAIN; the residual is a missing test).
- R-FROZEN-EXC-VPI (UNRATED): open, EC can work on it now.
- R-POLICY-TOOL-INTEGRATION-RED (UNRATED): open, EC can work on it now.
- R-LKW-ATTEMPT-LIFECYCLE-RED (UNRATED): open, waits (suspicion, not bisected).
- R-PREVERSION-ADOPT (UNRATED): open, waits.
- R-ENV-PACKAGES-NOT-RUN (UNRATED): the packages import after an offline sync of the declared extras; the named files were run (dispositioned, requalification).
- R-PARALLEL-SEMANTIC-HASH-FLAKE (UNRATED): open, EC can work on it now (test uses hash(), red under some hash seeds).
- R-X4-E2E-KAFKA-NOT-RUN (UNRATED): exact-blocked on the Operator (live Kafka broker).

## 13. D5: changed rows, before -> after

Input revision `ce1d02775bf836c8db4fcecffe7c1b01854beb96`; the register before had 282 rows (FIXED 63, DISPOSITIONED 86, EXACT_BLOCKED 104, OPEN_EC 29) and has 298 after (FIXED 81, DISPOSITIONED 88, EXACT_BLOCKED 105, OPEN_EC 24). Fix commits are the squash merge commits on development; each was read in the code and the test file exists. D5 did not re-run the tests of FIXED rows; it cites the PR runs and says so in each row note.

OPEN_EC -> FIXED (10): V2-QW-2 (PR 1958, task row lease renewal), V3-INFO-N1, V3-INFO-N9, R-REDIS-CLUSTER-CLAIM (PR 1955; the last one fails closed with RedisClusterLegacyGuardError, cluster support is NOT delivered), V3-INFO-N2, V3-INFO-N3, V3-INFO-N7 (fixed in part, documented in part), R-PROMO-APPROVER-EQ, R-WORKER-LEASE-LOG-TEST, R-FINALIZE-TRACKER-PATHS (PR 1958).
OPEN_EC -> DISPOSITIONED (1, no_action): V3-INFO-N8 (the tenant stays out of the digest; the reason is a technical reading by the producer, not an Operator decision).
Unchanged state, text refreshed: S2-F3-RP7, A5-007, A5-007-F1, A5-007-F2, A5-007-B1 to B5, CUR-B3, CUR-B5, TLXV3-NV-7, R-J-REUSE-STALE, B:EQOA-A2-023, A2-027, A2-030, A3-019, B:CF-S5-36-BLOCKERS (still OPEN_EC, waits). RP7 (PR 1977, ce4c11303) is merged but resolves none of them: the freshness gate run once by D5 at this revision (task d5-fresh) exits 1, 7 failed, 8 passed, because rows are stale for paths changed after 66f8bfc48 (REPIN_7 section 7 named 28 of them). The counter and REPLAY-X re-pins are done once by the ARCH-FREEZE owner at a later stabilization revision; EC verifies and cites that record. This is a wait, not done.
EXACT_BLOCKED, text refreshed: S2-F1 (PR 1980, Operator decision 2026-12-14, twelve further members; the criterion text change is PR 1985, which is open, so ECS-S2-01 stays open and the row does NOT say it is met; PR 1980 reports 6 failures in test_compat_x_pdc_x_p7_repin_delta.py needing the later re-measure; its two named tests are reported passing in the PR text and were not re-run), V3-LIVE-STORES (now also names the P32 refusal and the P35 Lua renewal).
FIXED, note only: S2-F8-P46-D1 was already FIXED in D3 (PR 1923); RP7 only made the row 52 text name the witness node, so "fixed by RP7" in the order was wrong. MRP-RECON basis: PR 1949 added four bundle-less PRE_MODEL decisions.

New: 8 FIXED rows (P34, P35, P36, P37 and four regressions), 6 OPEN_EC, 1 EXACT_BLOCKED (section 12). Correction round of D5: R-ENV-PACKAGES-NOT-RUN moved from EXACT_BLOCKED (Operator) to DISPOSITIONED (requalification), because the packages are declared extras pinned in uv.lock and import after an offline sync; section 17 has the runs.

## 14. D5: facts of the order that did not hold or needed a correction

- Of the 29 OPEN_EC rows, 11 "work now" rows are resolved as listed (not 11 fixed: V3-INFO-N8 is a disposition, and R-REDIS-CLUSTER-CLAIM is a fail-closed refusal). 18 waited and 18 still wait.
- VpiDataPackResumePreflightError is the only frozen dataclass exception still without the P34 decorator (AST scan of every top-level directory by D5); it is raised and caught in one file and no failing path was found (row R-FROZEN-EXC-VPI).
- test_policy_tool_integration.py: still 2 failed, exit 1 (run once, task d5-policy). Cause read: the invoker calls record_governance_policy_decision_evidence_for_active_identity, introduced by 01fe7ae35; the test never sets an identity. No documented owner; proposed ECS-S5-42, test-only repair (row R-POLICY-TOOL-INTEGRATION-RED).
- LKW: test_knowledge_intake_foundation.py 34 and test_web_url_ingestion.py 6 are still red, 40 failed, 10 passed, exit 1 (run once, task d5-lkw), all AttemptLifecycleError. PRs 1951 and 1964 did not fix them. PRs 1970 and 1979 report the same set red on their bases, so no P-package causes it. The cause is NOT bisected; the suspects are 23de16074 (PR 1868) and 8021c450a (PR 1909). Proposed owner ARCH-FREEZE, not documented as accepted (row R-LKW-ATTEMPT-LIFECYCLE-RED).
- REPIN_7 observation (pre-version data adopted in place by two PR 1931 stores) is row R-PREVERSION-ADOPT; the postgresql/adapter.py replay needs only psycopg, which now imports; what is left is the replay run by the ledger owner (row S2-F3-RP7).
- Regressions found beyond the two named: PR 1941 also broke test_adr3_imp_03_bind_run_does_not_mutate_execution_identity_on_binding (repaired by PR 1954), and earlier ECS-S5-42 packages left the getattr and quality gates red (repaired by PR 1950).

## 15. D5: every PR in eb6cc42ef..HEAD (44 commits)

Resolve or add a row: 1955 (P32), 1958 (P33), 1962 (P34), 1970 (P35), 1979 (P36), 1989 (P37); regressions 1954 and 1950; 1977 (RP7) and the RP7 commits 6335b168d, d12ec8137, 3fd807f23, 9f08e2c59, 6a1b74888 (wait text of the replay rows, S2-F8-P46-D1 note); 1980 (S2-F1); 1949 (MRP-RECON note); 1951, 1964 (checked for the LKW suspicion, no fix).
Judged irrelevant, one reason each: 1952 (D4 itself); 1950 counted above; 1953 (pin requalification, no product code); 1956, 1957, 1981 (AHS-W1/W2 certification documents); 1959, 1961, 1963, 1965, 1967, 1973, 1982 (new AHS adaptive code; no register row names those files, except promotion_bridge.py already covered by R-PROMO-APPROVER-EQ); 1960 (test caching of architecture gates); 1933 (REPLAY-X ledger rows, a ledger change, not a finding); 1785 (gates for architecture tests no CI job runs); 1968, 1969, 1971, 1972, 1975, 1976, 1984 (prepared ARCH-FREEZE drafts); 1974, 1978, 1988 (EDER register test contract and proposals); 1983 (path containment in shadow workspace and sandbox; no register row, one similar flaw left in tools/providers/workspace/service.py per the PR, not a register finding of EC); 1985 is not merged (cited in S2-F1).

## 16. D5: totals, remaining OPEN_EC, runs and limits

OPEN_EC: 24 (before 29). EC can work on 4 now: R-TOOL-THREAD-AFTER-RETURN, R-FROZEN-EXC-VPI, R-POLICY-TOOL-INTEGRATION-RED, R-PARALLEL-SEMANTIC-HASH-FLAKE. 20 wait: S2-F3-RP7, A5-007, A5-007-F1, A5-007-F2, A5-007-B1 to B5, CUR-B3, CUR-B5, TLXV3-NV-7, R-J-REUSE-STALE, B:EQOA-A2-023, A2-027, A2-030, A3-019, B:CF-S5-36-BLOCKERS (owners and unblocking inputs in each row), R-LKW-ATTEMPT-LIFECYCLE-RED, R-PREVERSION-ADOPT. EC-owned unresolved BLOCKER rows: 0. The criterion clause 1 stays NOT MET (OPEN_EC rows exist) and clause 3 is OPEN.

Runs by D5 at `ce1d02775` (igx_bounded logs in `.tmp/session/tasks/`, not committed): d5-register (tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py) exit 0, 19 passed; d5-policy exit 1, 2 failed; d5-lkw exit 1, 40 failed, 10 passed; d5-fresh exit 1, 7 failed, 8 passed; builder run and `--check` exit 0. Not run: the tests of FIXED rows (cited from the PR texts) and live Redis and Kafka (section 17 lists the correction-round runs).
Limits: nothing here is independently verified; PR texts are cited as written; the LKW cause is a suspicion; ownership by ARCH-FREEZE of the LKW reds and the re-pins is proposed or stated by the order, not documented as accepted; tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py only mentions this directory and was not run.

## 17. D5 correction round: packages and the tool-thread residual

Environment: `uv sync --offline --frozen --inexact --extra dev-ci --extra dev-ci-rag --extra integrations-postgresql` in the D5 worktree only (exit 0, no network; pyproject.toml and uv.lock unchanged). celery, redis, langchain_core and psycopg import. They are declared extras pinned in uv.lock, so the earlier "not installed, Operator" claim is withdrawn.

Runs at `ce1d02775` (`uv run --no-sync pytest`, once each, via igx_bounded, no `-n`, no broker contacted):
- d5-env-1: the 9 files of PR 1979 (the celery dispatcher and wake files and test_background_causal_evidence_admission_paths.py): exit 0, 91 passed.
- d5-env-2: adds test_obs_universal_spine_cross_process_x4_e2e.py: exit 2, collection error `ModuleNotFoundError: confluent_kafka` (also needs a live Kafka broker); not run (row R-X4-E2E-KAFKA-NOT-RUN). test_redis_idempotency_store.py is not run: it needs a live Redis (row V3-LIVE-STORES).
- d5-env-3: test_unified_execution_entry_j3.py and test_parallel_semantic_batch_pattern.py: exit 1, 4 passed, 1 failed (`test_parallel_semantic_batch_invokes_semantic_top_k`, `tool_traces[0]` is websearch.query, not rag.retrieve).
- Cause of that failure, shown by comparison: the test embedder uses the randomized `hash(token)`. Two further plain runs at ce1d02775 gave pass and fail; with `PYTHONHASHSEED` 1 to 6 it passes at both c15f0263b (P36, before PR 1989) and ce1d02775, and with seed 7 it fails at both (a separate detached worktree at c15f0263b, not committed). eb6cc42ef and c15f0263b also passed in plain runs by chance. So it is a test-owned flake, not a regression of PR 1989 (row R-PARALLEL-SEMANTIC-HASH-FLAKE, test-only repair).
- postgresql/adapter.py replay: psycopg imports; per REPIN_7 line 25 the replay needs psycopg only. What is left is the replay run and the removal of the pending entry by the ledger owner at the single re-pin (row S2-F3-RP7). D5 did not run the replay and did not edit the ledger or the pending set.

R-TOOL-THREAD-AFTER-RETURN, traced: the earlier claim "expires into recovery" was wrong. With a pre-effect claim, a timeout (invoker.py line 1491) gives UNCERTAIN, or NOT_STARTED when the effect never started (lines 1508-1510); the ABANDONED disposition (lines 1511-1526) carries the same certainty; `after_external_effect` (invoker.py line 475) classifies a failed side-effect result other than NOT_STARTED as uncertain (idempotency_pre_effect_coordinator.py lines 48-59) and calls `mark_uncertain_with_claim` (lines 228-233). The row is UNCERTAIN before the call returns and the stores answer `ClaimOutcome.UNCERTAIN`, so a second call raises InvocationUncertaintyError (lines 349-350). A proven NOT_STARTED timeout settles safe_terminal. The timeout branch returns and does not retry in the same call. Without a claim (line 482) there is no ledger row, by design. The residual is only that no test pins this; the row stays OPEN_EC for ECS-S5-42-P38.


## 18. D6: new rows (ECS-S5-42-D6)

- R-REDRIVE-INTERRUPT-RECORDS-FAILED (UNRATED): open, EC can work on it now. An interrupted wait (CancelledError, KeyboardInterrupt) with a live tool thread records the durable operation FAILED, a timeout records UNKNOWN. Found by D6 with the real redrive gates; evidence and file:line are in the row. Not shown to cause a second effect.
- R-UNCERTAIN-FLAG-PARITY (UNRATED): the in-memory idempotency ledger drops `external_effect_may_have_started` when a row turns UNCERTAIN, the SQLite and Redis ledgers keep it; no consumer reads the flag of an UNCERTAIN row (dispositioned, no_action). Evidence is in the row.

## 19. D6: changed rows, before -> after

- R-TOOL-THREAD-AFTER-RETURN: OPEN_EC -> FIXED (PR 1995, `ecb59ffad`, 18 tests of the P38 file at the merge; the ordinary invoke path). D6 adds, for `invoke_sanctioned_physical_redrive`, 8 ledger-layer tests to the P38 file (admission and reconcile replaced; they show only what the ledger does with a claim) and a new file `test_ecs_s5_42_d6_real_redrive_admission.py` (10 tests) with the real admission, coordinator and reconcile. Section 20 has the result and its limits; the commit of the row stays PR 1995 because D6 is not merged.
- R-FROZEN-EXC-VPI: OPEN_EC -> FIXED (PR 1995, `ecb59ffad`).
- R-POLICY-TOOL-INTEGRATION-RED: OPEN_EC -> FIXED (PR 1995, `ecb59ffad`; test-only repair).
- R-PARALLEL-SEMANTIC-HASH-FLAKE: OPEN_EC -> DISPOSITIONED (delivered_fix) by this PR; it becomes FIXED when a later update can cite the merge commit of this PR (a FIXED row needs a commit that is an ancestor of the input revision).
- S2-F1: stays EXACT_BLOCKED. PR 1985 is merged (`e8d278577`: twenty-four added and two removed); ECS-S2-01 is not met and still awaits the independent GATE-V2 verdict; the inventory drift and the single re-pin remain.
- B:EQOA-A4-007 and B:CAND:ECS-S5-19-C01 (the two derived rows that name `context_engine_resolver.py`): stay EXACT_BLOCKED, text refreshed. The Operator chose option 1 (a guard and a negative test) in chat on 2026-12-14 (PR 1993); PR 1994 (`8f7b2df6b`, AFS-W3-22-P61) merged the guard. The independent read that the EDER row waits for is the remaining input. The builder takes the new text through `b_overrides` (extended for derived EXACT_BLOCKED rows; the field set is `missing`, `owner`, `unblock`, `revision`, `note`).

## 20. D6: sanctioned redrive path (Part B), corrected after the first review

The first D6 tests replaced `assert_sanctioned_physical_redrive_dispatch_admitted` and the suspended-work reconcile, so they showed only that a claim on an UNCERTAIN or STARTED ledger row is refused. The real reconcile deletes an UNCERTAIN row (in_memory_idempotency_store.py lines 360 to 362, sqlite_idempotency_store.py line 658, redis_idempotency_store.py lines 430 to 432) and an expired STARTED row with the effect admitted, and nothing there checks that the old tool thread has ended. With a valid recovery authority the ledger is therefore not what stops a second run.

Result with the REAL admission, coordinator and reconcile (`test_ecs_s5_42_d6_real_redrive_admission.py`, in-memory and SQLite ledger; the durable record built by the F8 helper, the real qualification Class B tool; only the tool body is a blocked thread):

- (a) Timeout of the redrive while its tool thread runs: the durable record is physical UNKNOWN, intent TERMINATING (`ext_op.mark_unknown()`, invoker.py line 2094); the ledger row UNCERTAIN. A second redrive of the same durable operation is refused before the ledger is touched (`SanctionedPhysicalRedriveDispatchRejectedError`, physical NOT_STARTED required, sanctioned_physical_redrive_dispatch_admission.py lines 84 to 87), with a live and with an expired lease; ledger rows and durable record are identical, the tool is called once. The late completion of the thread changes neither the ledger nor the durable record and does not make it redrivable.
- (b) Interrupted wait (CancelledError, KeyboardInterrupt, simulated at the wait): the durable record is physical FAILED, intent ACTIVE; the ledger row STARTED with the effect admission durable. The second redrive is refused by the same admission check, before the ledger; same invariants after the late completion. The record is not NOT_STARTED, so there is no defect of the kind "record stays redrivable". But FAILED while the effect may still run is a different classification from the timeout (UNKNOWN): row R-REDRIVE-INTERRUPT-RECORDS-FAILED (OPEN_EC, work now). The test asserts only that the record is not NOT_STARTED and does not pin FAILED.
- (c) The original `invoke` timed out with its thread alive and redrive authority is then transferred: a bare timeout leaves the record UNKNOWN without worker binding, revocation or certified owner-loss evidence, and the transfer is refused (external_operation_state_store.py lines 643 to 654; test in the new file). The transfer with all of that present needs: physical UNKNOWN, consumed certified owner-loss evidence, a prior worker binding, an authoritative revocation of the bound epoch, a higher epoch (lines 639 to 658). The proof is a revocation of the worker execution epoch (worker_execution_certified_owner_loss.py lines 187 to 194; the result of the worker repository lookup is not used, lines 78 to 79). The revocation fences durable commits of the old owner (external_operation_ownership.py line 137, external_operation_state_store.py lines 405 to 409), not the provider call. Nothing in the invoker, the admission or the store looks at a still running tool thread. What remains against a second provider effect is the provider-side physical idempotency key of the Class B contract (redrive_external_operation_authority.py line 199, the admission check on the bound identity); D6 did not test that, and no test runs a redrive with transferred authority while the first thread is alive.

Mutation checks (committed first, mutated, run, restored by git, never committed), on the real-gates file: (1) disabling the physical NOT_STARTED check in the admission: 6 of the 8 tests then in the file fail (timeout: refused by the intent check, a different exception than expected; interrupted wait: refused by the ledger, `InvocationUncertaintyError` at a live lease); the 2 precondition tests pass. (2) Disabling the physical and the intent check: the same 6 fail (timeout: refused by `assert_may_begin_physical_attempt`, ExternalOperationStartSuppressedError, external_operation_ownership.py lines 103 to 106). So the timeout case has three independent layers on the durable record, the interrupted case has one (physical NOT_STARTED) plus the ledger, and the ledger is bypassed once the record check is gone and the lease has expired. Earlier ledger-layer mutations on the P38 file: invoker.py line 2335 `boundary.may_have_started` -> `False` fails the 4 timeout tests; settling UNCERTAIN in the BaseException branch fails the 4 interrupted-wait tests.

Flag on UNCERTAIN: no consumer reads it; the in-memory store drops it, SQLite keeps it, and Redis keeps it too (the transition script sets the status only, redis_idempotency_store.py lines 219 to 253; claim answers UNCERTAIN before any flag check, lines 154 to 156; the reconcile script deletes an UNCERTAIN row whatever the flag is, lines 430 to 445). Redis read only: no live Redis, `test_redis_idempotency_store.py` not run.

## 21. D6: PRs after `ce1d02775` and facts that needed correction

Read: 1985 (S2-F1 text), 1993 and 1994 (context engine guard), 1995 (three closures). Judged without effect on a row: AHS PRs 1966, 1986, 1990 and 1991 (the changes of `search_controller.py` leave the owner-accounting default of RP5-5b-5 untouched), D5 itself (1992), and 1987 (EDER cards; `register.jsonl` of the debt register changed, no row of this register cites it). Corrections: the P38 residual of D5 ("a missing test") is closed by PR 1995 only for the ordinary path; D6 added the redrive path. The order named "the PR 1995 plus my redrive tests" as the evidence of R-TOOL-THREAD-AFTER-RETURN; the redrive tests are in this PR, not in 1995, and the row says so.

## 22. D6: totals, runs and limits

Totals: 300 rows (before 298): FIXED 84 (before 81), DISPOSITIONED 90 (before 88), EXACT_BLOCKED 105 (before 105), OPEN_EC 21 (before 24). EC can work on 1 now: R-REDRIVE-INTERRUPT-RECORDS-FAILED; the other 20 wait (owners in each row).

Runs by D6 (worktree of the branch ecs-s5-42-d6, `uv run --no-sync pytest`, once per part, no `-n`): embedders before the fix with PYTHONHASHSEED=7, both files: exit 1, 1 failed, 3 passed; the second file alone under seeds 1 to 6, 8 and 9: exit 0 each; after the fix both files under seeds 1 and 7 and unset: exit 0, 4 passed each; P38 file: exit 0, 26 passed; P38 and P37 files before the boundary variants: exit 0, 53 passed; policy integration and P34 files: exit 0, 54 passed; test_context_engine_ref_guard.py: exit 0, 14 passed; mutation A and B on the P38 file: exit 1, 4 failed and 22 passed each (restored by git); real-gates file (before the case (c) test: 8): 10 passed (exit 0), mutation 1 (physical check off) exit 1, 6 failed, 2 passed, mutation 2 (physical and intent check off) exit 1, 6 failed, 2 passed (both restored by git). Register test after the last register edit: exit 0, 19 passed; builder run and `--check`: exit 0.

Limits: nothing here is independently verified; PR texts and the producer's reading are cited as written; D6 did not run the PR 1980 tests, the COMPAT-X repin file, or the real-reconcile redrive.


## 23. P39: the interrupted wait (ECS-S5-42-P39)

Input revision moved from 0f87e79c0 to 18e9b8539 (PR 1996, D6).

New rows:
- R-LLM-ATTEMPT-INTERRUPT-RECORDS-FAILED (UNRATED): open, EC can work on it now (owner: item ECS-S5-42-P42). Same pattern as the tool path, found in the LLM attempt (llm_external_operation_attempt.py lines 240 to 242, callers base_llm_adapter.py lines 391 to 393 and 400 to 402, provider_stream_admission.py lines 83 to 84 and 100 to 105). Not fixed by P39.
- R-REDRIVE-LIVE-FIRST-THREAD-SECOND-CALL (UNRATED): dispositioned (no_action; technical reading, not an Operator decision). A redrive with a live first thread makes a second call with the same key and fingerprint; the Class B contract declares provider-side idempotency, not verified against a real provider.
- R-BOUNDARY-PERMIT-LEAK-ON-INTERRUPT (UNRATED): dispositioned (delivered_fix). With a dependency boundary an interrupted wait raised an invariant RuntimeError and left the permit held; fixed by detaching first.

Changed rows:
- R-REDRIVE-INTERRUPT-RECORDS-FAILED: OPEN_EC -> DISPOSITIONED (delivered_fix) by this PR; it becomes FIXED when a later update can cite the merge commit of this PR.
- R-PARALLEL-SEMANTIC-HASH-FLAKE: DISPOSITIONED -> FIXED (PR 1996, `18e9b8539`).

Suspicions checked: S1 (cooperative cancellation claims CANCELLED while the thread lives) is wrong: the tool port reports not_supported and the record is UNKNOWN with intent TERMINATING. S2 (permit released early) is the opposite: the permit was never released.


## 24. REG5: register refresh to the merges up to dde28e714 (ECS-S5-42-REG5)

Input: origin/development at `dde28e714841049822971dc53705985791576556` (PR 2045), merged again before the final check. The INPUT_REVISION constant of the builder was not changed (the builder is outside the edit scope of this item), so FIXED rows cannot cite merges after `45171b134`; the delivered fixes below are DISPOSITIONED (delivered_fix) with the merge SHA in the basis and become FIXED when a later update moves the input revision.

New rows:
- R-REG5-WB08-MODULE-FATE (UNRATED): EXACT_BLOCKED: four WB08 modules have an owner record (OPD-04, PR 2022, 8a8008025) but no recorded fate. Owner ARCH-FREEZE.
- R-REG5-RETRY-BUDGET-MODULES (UNRATED): no_action (technical reading): LocalProviderRetryBudget and StepRetryBudget are not referenced by product code outside their own modules; reopen on a product reference.
- R-REG5-NEXUS-HITL-NOTIFIER (UNRATED): delivered_fix (PR 2023, 562056a8d): the HITL integration tests inject a notification adapter; a new test pins the refusal without one.
- R-REG5-HYBRID-PROOF (UNRATED): delivered_fix (PR 2045, dde28e714): strict host, the host's own indexing authorization, named substitutions.
- R-REG5-HYBRID-PROOF-RESIDUALS (UNRATED): open, waits for the proof owner: os.environ not restored by run_flagship_proof outside pytest; the wrong-tenant case no longer reaches indexed_configuration_revision_unavailable.
- R-REG5-DG001-INMEMORY-VECTOR (UNRATED): open candidate defect, read only: two dg001 support scripts set the in-memory vector store for a strict host.
- R-REG5-OLLAMA-TESTS (UNRATED): EXACT_BLOCKED: three LKW host tests need a live Ollama server; not run with one; not a pass.
- R-REG5-PR2046-TEST-REPAIRS (UNRATED): delivered_fix (PR 2046, b67b8e9c5): test-only repairs; REG5 read the file list, not the full diff.
- R-REG5-MCP-DEFAULT-TENANTS (UNRATED): no_action (technical reading): the default tenant is reached only in the explicit local-development mode.
- R-REG5-CATALOG-BOOTSTRAP-PARTIAL (UNRATED): no_action (technical reading): a core-preset registration before bootstrap_catalogs leaves 11 integrations; no shipped caller found by text search.
- R-REG5-LKW-TEST-COVERAGE (UNRATED): EXACT_BLOCKED: no CI workflow names applications/local_workspace_application/tests; the run needs the Operator's consent; not counted beyond 209 test files.

Changed rows (status before -> after):
- MRP-OPPROFILE: EXACT_BLOCKED -> DISPOSITIONED (delivered_fix, PR 2018, c0c9d7514, OPD-16; measured by PR 2047, 96fc5ba49). Limits are in the row: fake provider, stubbed trust admission, ExecutionReconstructionIntegrityError not shown gone, backfill covers the host tenant only, a conflict leaves the stored workspace, has_applicable_rule ignores the enforcement mode, the background worker stays refused.
- MRP-DEFAULT-ALLOW and TLXV3-F1: both stay EXACT_BLOCKED with one shared note (a register test pins that they name the same decision). The note records that PR 2018 delivers OPD-16a for the invoker path only (no port, no rule: refused); the declarative enforcer default and the public policy_bundle field of CatalogDeclarativeToolInvoker are unchanged, so a gate built directly still allows a tool no rule names.
- MRP-RECON: stays DISPOSITIONED; the limit text now cites the PR 2047 measurement.
- R-LKW-ATTEMPT-LIFECYCLE-RED: OPEN_EC -> DISPOSITIONED (delivered_fix, PR 2013, d49e732a4); REG5 did not bisect or rerun.
- B:EQOA-A1-012 and B:EQOA-A2-030 (parts b and d): stay open; OPD-03 requires a named owner and a reopening condition and no record read names them (the S3-09 ledger has no row for either id).
- B:EQOA-A4-034: stays EXACT_BLOCKED, owner ARCH-FREEZE (OPD-04), open until FRZ-REL-02 evidence names the inline retry budget at an exact SHA.
- B:EQOA-A4-027 and B:EQOA-A4-015: stay EXACT_BLOCKED (independent check pending); the text now cites PR 2029 (7a44d20ad). The branch commits named before are not ancestors of the merge.
- B:EQOA-A7-030: stays EXACT_BLOCKED; text updated to the DS-3 audit (PR 2006) and rerun (PR 2044, 79470679b), both CONDITIONAL; open C-4, F-03, F-04, SSOT-D3, F-12. The C-4 disclosure addendum is appended to TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md (producer's text; the auditor decides).

Totals: 315 rows (before 304): FIXED 87 (before 87), DISPOSITIONED 101 (before 93), EXACT_BLOCKED 107 (before 105), OPEN_EC 20 (before 19). EC can work on 0 now; all 20 open rows wait (owners in each row).

Runs by REG5: builder run and --check, register test file (see the PR). The only other run was a probe of bootstrap_catalogs in fresh processes (row R-REG5-CATALOG-BOOTSTRAP-PARTIAL). Nothing here is independently verified; the PR texts are cited as written.

Left out, because it could not be confirmed: the brief's 'redis registered first gives a loud ValueError' measurement (not reproduced); a count of LKW test functions or of files without a result (not counted); the order of integration_health_debug_router.py and package_wiring.py against bootstrap_catalogs (not established); the content of the PR 2046 test diffs (not read); the independence of any delivered fix (none claimed). Rows not changed although touched by the brief: B:W2:ECS-S5-13 (outside its items). Contradicted rows found: A4-027 and A4-015 named branch commits that are not in the history (corrected to the PR 2029 merge); R-LKW-ATTEMPT-LIFECYCLE-RED named a suspicion that the PR 2013 body replaces with a stated cause.

## 25. REG6: register refresh to candidate 131143c2f8 (ECS-S5-42-REG)

`INPUT_REVISION` is `131143c2f8b768d2b308108e448db84894bbed77`. Producer work by one AI session. Findings that exist only in the refresh inputs are listed
here so that their rows have a source; the state and reason of each are on the row.

- R-REG6-LOW-ITEM1 (LOW): host_task.py:489-494 publishes a terminal FAILED event when a resume is refused with CheckpointResumeValidationError.
- R-REG6-LOW-ITEM13 (LOW): build_harness environment: checked, every caller restores os.environ; not a defect.
- R-REG6-LOW-ITEM15 (LOW): invoker certainty after a handler was entered.
- R-REG6-RAG-RETRIEVE (HIGH): rag.retrieve tenant argument not bound to the run tenant (FRZ-TEN-04, FRZ-TEN-11, FRZ-HRN-08 at bff06c0269).
- R-REG6-LKW-TASKID (LOW): LKW model runtime proof passed a run id as Task.task_id.
- R-REG6-LKW-E2E (UNRATED): two LKW cross-provider e2e nodes red, also red on development 5ddf7cc80b; cause not analysed.
- R-REG6-KR31 (UNRATED): three pdc_x impact-map nodes red (46 modules unmapped).
- R-REG6-REG07-NODE (UNRATED): red node test_the_shipped_context_entry_point_does_not_block_a_strict_catalog.
- R-REG6-EBH7-F10 (UNRATED): ebh7 F10 test pair red.
- R-REG6-STATEX-PARSER (UNRATED): raw snapshot parser in intergrax/debug/progress_service.py (state_x q02, q39, q40 red).
- R-REG6-S105-TENANT (UNRATED): default tenant on a wired host in the S1-05 check.
- R-REG6-PPTEN-DOC (INFO): outdated line number in the docstring of campaign_b_w2_alpha probes pp_ten.py.
- R-REG6-TRACEX-GATE (UNRATED): host_tenant_gate.py was absent from the TRACE-X P6 restart/resume inventory.
- R-REG6-A5006-PATH (UNRATED): A5-006 stale path network_egress.py.
- R-REG6-FRZ-EVOL (UNRATED): FRZ-EVOL-01/06/07/08/09/10 status qualifiers (A3-001, OPD-123) need the closure publication preflight change B-06, B-11 first.
- R-REG6-A2029-CITING (UNRATED): A2-029 (OPD-120): documents citing the three EBH-6 records are not edited.
- R-REG6-PR2361-OPEN (UNRATED): open points of PR 2357 and PR 2361 (Celery and cloud queue by-id paths, rag.delete_documents graph unlink, toc store, local contractor mode, 56 replay-X rows, no RB-2).
- R-REG6-HOSTS-NO-TENANT (LOW): intergrax_assistant and poc_template hosts pass no tenant to build_harness_host_runtime.
- R-REG6-SCH-EXACT-TENANT (INFO): execution gate compares tenant ids exactly; a lab recurrence rule of another tenant fails at wiring.
- R-REG6-PAUSED-LOG (INFO): the unreadable paused-row log named the tenant of the row.
- R-REG6-OLLAMA-NODE (INFO): test_scenario_runtime_close_releases_the_admission_thread fails only without the ollama extra.

### Changed rows

- To FIXED: V4-R3 (OPD-134), S2-F1 (clause 1 is now its own row, S2-D-CLAUSE1), R-REG5-HYBRID-PROOF-RESIDUALS, R-REG5-DG001-INMEMORY-VECTOR (commit ea7018d1f7; its tests were not re-run).
- To DISPOSITIONED: V4-R2, V4-R8, DSX-N4-RES, DSX-F6, DSX-F12, TLX-R2, TLXV3-R2, SKX-O1, SKX-PROMPT, SKX-D8, SKX-D9, RP5-5b-5 (Operator decisions), CUR-B1, CUR-B2 (OPD-116), A1-017 (OPD-121).
- To OPEN_EC: A2-001 (waits for CUR-B3 and CUR-B5), A2-017 (OPD-122 not yet carried out).
- Text only: C-VERIF-READING (OPD-118), A2-002 (OPD-116 note), B:EQOA-A2-030, B:EQOA-A4-031, B:EQOA-A4-040, B:EQOA-A2-049.
- 98 new rows: 30 FIXED, 25 DISPOSITIONED, 27 EXACT_BLOCKED, 16 OPEN_EC. Seven ECS-S2-01 re-pin records are listed in `read_no_row`.

### Totals

- Before: 315 rows: FIXED 87, DISPOSITIONED 101, EXACT_BLOCKED 107, OPEN_EC 20.
- After: 413 rows: FIXED 121, DISPOSITIONED 141, EXACT_BLOCKED 115, OPEN_EC 36.

### Limits

- B:EQOA-A4-031, B:EQOA-A4-040 and B:EQOA-A2-049 stay EXACT_BLOCKED although OPD-134, OPD-135 and OPD-136 decide them: a Campaign B row takes its status from `ECS-S5-27/CAMPAIGN_B_CLOSURE.jsonl`, which is outside this refresh. The builder rule was not changed.
- FIXED rows rest on the cited records and on an existing test file; this refresh did not re-run those tests. Several closures are static readings by an AI session, as the row notes say.
- The seven re-pin records were scanned, not read in full.

### Runs

- `build_cross_cutting_register.py` (write, then `--check`) and `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py`.

Nothing here is independently verified.

## Addition after the merge of ECS-S2-01-RP16V

Three rows for `ECS-S2-01/INDEPENDENT_CHECK_RP16.md`: RP16V-C1 and RP16V-C2C4C5 (DISPOSITIONED), RP16V-C3 (OPEN_EC). Totals: 416 rows: FIXED 121, DISPOSITIONED 143, EXACT_BLOCKED 115, OPEN_EC 37. Register test file: 19 passed.

Nothing here is independently verified.

## ECS-S5-42-RES2: residual rows

Analysis: `RESIDUALS_RES2.md`. Input revision `daa0ea37e8a909b4bfaad88b9fbaf2fe71d5b618`. No product code changed.

### Changed rows

- To FIXED: REC-G1-G2, REC-3-D2, TEN3-F2-F3.
- Still OPEN_EC with a new settle text, now work `now`: SCH2-4-7, R-REG6-SCH-EXACT-TENANT, REC-5, SCH2-10, RP16V-C3,
  S34-TS-SK-INFO, R-REG6-LKW-E2E.

### Totals

- Before: 416 rows: FIXED 121, DISPOSITIONED 143, EXACT_BLOCKED 115, OPEN_EC 37.
- After: 416 rows: FIXED 124, DISPOSITIONED 143, EXACT_BLOCKED 115, OPEN_EC 34.

### Runs

- The changed identity, ACP, tool-gate and worker tests: 46 passed. Their mutation runs failed as expected.
- The cross-provider e2e file: 2 passed, the 2 nodes of R-REG6-LKW-E2E failed.
- `build_cross_cutting_register.py` (write, then `--check`) and `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py`.

Nothing here is independently verified.

## ECS-S5-42-FIXB: product repairs of the residual rows

Input revision `4ce53fc64b01ad1cc05a0db0f2002e3d058ee256` (the repair commit).

### Changed rows

- To FIXED: SCH2-4-7, R-REG6-SCH-EXACT-TENANT, REC-5, SCH2-10, RP16V-C3, S34-TS-SK-INFO, R-REG6-LKW-E2E.

### Choices and limits

- SCH2-10: the legal application passes the identity authenticated on the request, not a harness service principal.
- SCH2-4-7 point 7: no product code calls `list_due` or `cancel`, so no wiring guard requires the tenant filter.
- The PostgreSQL change was not run against a PostgreSQL server.
- SK-4 adds version 2 of the two skill prompts under `prompts/`. The `scripts/docs/generate_sk_exp*_usage.py`
  generators still write version 1.0.0 and were not changed.

### Totals

- Before: 416 rows: FIXED 124, DISPOSITIONED 143, EXACT_BLOCKED 115, OPEN_EC 34.
- After: 416 rows: FIXED 131, DISPOSITIONED 143, EXACT_BLOCKED 115, OPEN_EC 27.

### Runs

- New and changed tests with the direct unit tests of the changed modules (30 files): 485 passed, 7 skipped.
- After the lint and format changes, the legal serving tests and the cross-provider e2e file: 20 passed.
- `build_cross_cutting_register.py` (write, then `--check`) and `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py`: 19 passed.

Nothing here is independently verified.

## Repair of the independent check findings

ECS-S5-42-FIXC, input revision `af3f1ae0d08dc9d59880bc7f724b561c1c697886` (the repair commit). Findings of `INDEPENDENT_CHECK_FIXB.md`.

| finding | repair | test | what is left |
|---|---|---|---|
| F1 | An authenticated legal caller is stored as a `SERVICE` principal (same tenant and user), by the mapping research_application uses. `AuthContext` does not tell an API key from another provider, so the closed answer applies to every authenticated caller: none is a human approver. | `test_legal_serving_identity.py` (`hitl.submit_response` refuses), `test_legal_runs_tenant_binding.py` (HTTP, Task carries `SERVICE`) | A human signing in to this router through another provider cannot approve. The shipped legal host configures API keys only. |
| F2 | A body tenant or user that differs from any authenticated value is refused with 400; the authenticated tenant wins. | `test_legal_serving_identity.py`, `test_legal_runs_tenant_binding.py` | An API key without `user_id` takes the user from the body in `body_or_context`. That user is on the Task, not in a verified identity. |
| F3 | Test only: the two nodes also search with the score threshold off. | `test_vendor_knowledge_cross_provider_e2e.py` | No foreign tenant or workspace document is indexed there; the check bounds hits to the workspace's own documents. |
| F4 | A bundle that raises leaves the registry as it was; the exception goes on unchanged. | `test_skill_bundle_removal_refused.py` | - |
| F5 | Removal of any earlier skill is refused, also one in the bundle's own manifest. Trimming to the enabled skills is unchanged. | `test_skill_bundle_removal_refused.py` | - |
| F6 | The `scope_id` format per kind is stated next to `ResourceQuota.scope_kind`. No behaviour change. | - | No report schema version change. |

A request with a verified identity runs memory recall, which needs an embedding provider. The HTTP test replaces the
embedding call with an offline double: without the optional embedding package the request ended in 502
`MemoryControlBackendError`. This follows from passing the identity to the Task (FIXB), not from the principal type
(read from the recall code path, not run with a `USER` identity).

Runs: legal application tests, `tests/unit/skills` (416 passed), the three quota test files (46 passed), the LKW
cross-provider e2e file (4 passed), then the legal host tenant binding file after adding the double (2 passed). The
legal application run had 43 passed and that one HTTP test failed before the double. Nothing here is independently
verified.

## Repair of the second independent check findings

ECS-S5-42-FIXD, input revision `7a842b01db769a8dc3bbdbb6932a17d426b51bda` (the last product commit). Findings of `INDEPENDENT_CHECK_FIXC.md`.

| finding | repair | test | what is left |
|---|---|---|---|
| G1 | The legal application declares `llm-ollama`, `observability-otlp` and `rag-langchain-embeddings` next to `vector-qdrant`. `uv.lock` changed only in the dependency edges of the legal application. | `test_application_dependency_model.py` (extras derived from the shipped manifest and default settings; failed before each addition) | Not run in a container or against an Ollama server. |
| G2 | Test only: two hosts, one per tenant, over one physical document store and vector storage. Each owner finds its corpus and no search returns the other source. No leak seen. | `test_managed_workspace_api.py` | The embedding call is an offline lexical double. |
| G3 | An authenticated context without a tenant is refused with 403. API key settings already require a tenant per key. | `test_legal_serving_identity.py` | - |
| G4 | Not in this item. | - | As recorded by the check. |

G1, chat model: `LEGAL_LLM_PROVIDER` (default `ollama`) is stored by the settings and read by no product code, and the
legal agent builds its context with a stub adapter, so no Ollama chat model is called. The extra is declared because it
is the shipped default.

Observed while reading, not repaired (outside this item):

- The legal Dockerfile starts `legal_application.host.main:app`, which is the strict production placeholder and raises
  on every request; only `create_legal_process_app(process_composition=...)` serves.
- `applications/dispute_sim_application` binds embeddings to `ollama` and lists `vector-qdrant` only. By reading, its
  shipped run route carries no verified identity, so memory recall does not run; its agents have RAG off and MCP is off
  by default. The missing extra is latent. Not run.

Nothing here is independently verified.

## Repair of the FIXD check findings and two further observations

ECS-S5-42-FIXE, input revision `00a005f8990da328ec7aaa817e7944a0e121dc92` (the product commit). Findings of `INDEPENDENT_CHECK_FIXD.md`.

| finding | repair | test | what is left |
|---|---|---|---|
| H1 | `LEGAL_LLM_PROVIDER` / `LEGAL_LLM_MODEL` select the legal host's LLM profile; else `INTERGRAX_LLM_*`; else no profile (refused). An unknown provider is refused. | `test_legal_llm_selection.py` (3 of its 5 cases failed before the change) | The adapter registry is replaced by a recorder; no model was called. The application declares `llm-ollama` only. |
| H2 | Test only: after both owners search, the other tenant's vector records are stored under the owner's workspace id and the store may return the owner's records only. | `test_managed_workspace_api.py` | See below. |
| H5 | Not repaired. | - | A decision is needed. |
| H6 | The legal `BUILD_AND_DEPLOY.md` says that `LEGAL_INCLUDE_MCP=true` needs the `mcp` extra. | - | The extra is still not declared. The MCP host was not started. |
| dispute_sim and research extras | Both declare `observability-otlp` and `rag-langchain-embeddings`. `uv.lock` changed only in their dependency edges. | `test_application_dependency_model.py` (now derived from each shipped environment profile) | Not run in a container. |

H2 under mutation: with the tenant condition removed from `matches_payload`, the node fails at the store assertion: the
store query returns nothing, because the reconstruction of a hit also checks the scope and refuses the foreign record
(read from `native_provider_boundary.py`, not traced in the run). Workspace ids are server-generated `uuid4` values, so
the product does not give two tenants the same id.

H3 and H4 of the check are repaired in another item; no rows are added for them here.

### X1: an LKW host's sync worker takes queued jobs of another tenant

Cause of the `host_tenant_mismatch` seen while strengthening the test. It does not depend on the workspace id.

- The LKW sync worker is built over the document store queue (`local_workspace_application/workspaces/sync_runtime.py`).
  `DocumentStoreTaskWorker._drain` calls `claim_pending` without a tenant (`queueing/providers/document_store/colocated_worker.py:216`),
  and `claim_pending` then takes pending rows of every tenant (`document_store_task_queue.py:785`, filter only when
  `tenant_id` is given).
- The claiming host runs the job through `TenantBoundHostTaskExecution`, which refuses another tenant
  (`runtime/task/host_tenant_gate.py:35`). The operation ends `failed` with `host_tenant_mismatch`.
- So with two hosts, one per tenant, on one durable store (the same `INTERGRAX_MONGODB_URI`), a tenant's own sync fails
  whenever the other host's worker claims it first. Nothing foreign is executed or read: the gate fails closed.
- Seen in two of three runs of the two-tenant node while both workers ran. The node now stops the first host's worker before
  the second host syncs. Not run with MongoDB or two processes. Other users of the worker were not checked.

### Container entry points and remaining extras

- The `docker/Dockerfile` of legal, research, dispute_sim and governed_contractor starts `<app>.host.main:app`, a
  `StrictProductionAsgiPlaceholder` that refuses every request, so the image `HEALTHCHECK` on `/health` cannot pass.
  Read in each Dockerfile and `host/main.py`; no image was built.
- The dependency test names the gaps it found outside this item in `_UNDECLARED_EXTRAS`: `observability-otlp` for
  local_workspace_application and governed_contractor_application, `llm-ollama` for attestation_demo,
  intergrax_assistant, lab and poc_template. The PostgreSQL store, rerank, search and document parser providers were not
  checked.

Runs: legal `tests/host` and `tests/serving` (51 passed); the dependency, env contract, LLM and read allowlist wiring and
legal manifest and skill tests (60 passed); the LKW workspace API file with the dispute_sim and research host tests (38
passed, the two-tenant node failed on X1 in its earlier form); the final node (passed; failed with the tenant condition
removed); the legal dependency case with `llm-ollama` removed (failed). Nothing here is independently verified.

## Tenant-bound queue worker and remaining extras (FIXF)

Product commit `c0974cee9580ca492a00534da2f9f546859cd30c`.

### X1 repaired (MEDIUM): the worker claims for the host's tenant and the LKW host binds it

Severity MEDIUM: a tenant reads no other tenant's data (the execution gate fails closed), but one tenant's host can
make another tenant's job fail. It needs two tenant-bound hosts on one durable store. Library change in `c0974cee9580ca492a00534da2f9f546859cd30c`, LKW
wiring in `acfa19f27d9166dbe380e25507d53bfb160a69c1`.

- `DocumentStoreTaskWorker` takes an optional `tenant_id`. Bound, it claims and recovers that tenant's rows only;
  unbound, it behaves as before. Both scans read by the `<tenant>:` row key prefix, so foreign rows do not use up the
  bounded pending scan (tested with 1100 foreign rows). A tenant id containing `:` would share a prefix; the row's
  tenant is still compared.
- Queue passes: the claim and the recovery of interrupted running rows are filtered. The promotion of due delayed rows
  stays shared: it moves rows to the pending index and settles nothing. Stale index cleanup inside a claim reads the
  bound tenant's rows only. Dead-lettering happens only when a claimed or recovered row is settled. Wake republishing
  claims nothing.
- The vendor knowledge sync worker is bound. Its queue was already namespaced per tenant.
- LKW: the factory passes the tenant authority's `host_bound_tenant_id`, which is set on a fail-closed posture only,
  through `mount_managed_workspace_routes` to `build_managed_workspace_sync_runtime`. The raw configured tenant is not
  passed: an authority that accepts client-named tenants must have a worker that serves them.
- The two-tenant node is a strict composition. Its worker stop is removed, and it checks that the first host leaves a
  job of the second tenant pending. It and the new host test failed before the wiring.

### Residual: a host whose authority binds no tenant stays unbound

The LKW factory always passes a registry projection, and manifest development assembly (any environment that is not
strict) refuses one, so the factory composed no laboratory host in a test run. The test of the unbound case therefore
makes only the posture read by the tenant authority laboratory. A composition that calls
`mount_managed_workspace_routes` without the tenant stays unbound as before; `model_runtime_proof` builds its own
runtime that way.

### Residual (MEDIUM): a recovery list that names another tenant leaves the worker unbound

When `LOCAL_WORKSPACE_TENANT_CONNECTION_BOOTSTRAP_TENANT_IDS` or `LOCAL_WORKSPACE_SLACK_TENANT_ID` names a tenant other
than the host's, the worker stays unbound, because connected-source sync does not pass the execution gate and those
jobs must still run. Such a host can still claim another host's folder job on a shared store and fail it. The shipped
settings and `.env.example` leave both values empty, so no shipped configuration produces this; an operator can, and
nothing compares either value with the host tenant.

### Extras

- `llm-ollama` for attestation_demo, intergrax_assistant, lab and poc_template; `observability-otlp` for
  local_workspace and governed_contractor; `integrations-postgresql` for governed_contractor; `llm-cohere-native` for
  legal and dispute_sim (the only extra that names `cohere`). `uv.lock` changed only in those dependency edges.
- The dependency test now also covers the relational store, rerank, search and parser providers.
  `_UNDECLARED_EXTRAS` is empty.

### Providers with no runtime extra to declare

`docling` is named by the `dev` extra only, and no extra names `requests`, which `jina_rerank` and `google_cse` import.
The test records them as having nothing to declare. No image was built.

Runs: `tests/unit/queueing` with vendor knowledge `test_sync_*` (650 passed); the application dependency test (25
passed); build context, runtime graph and proof ownership tests (32 passed); five `pdc_x` files, read only (34
passed), all at the library commit. After the LKW wiring: the LKW host, workspace and hosting files that build or
reach the worker (215 passed). Nothing here is independently verified.

## Repair of the FIXF check findings (FIXG)

Product commit `0ba068ebe0de1992df233e1575f820695c2d2395`. Findings from `INDEPENDENT_CHECK_FIXF.md`. Nothing here is
independently verified.

### V1 repaired (MEDIUM): startup ingestion recovery stays inside the host's tenant

`KnowledgeIngestionRecoveryService` takes the tenant the sync worker is bound to. A bound host does not fail, requeue,
reconcile or remove another tenant's operation or locator, nor a locator whose tenant cannot be read. The scan pages
with the store cursor, so foreign rows ahead do not use up its limit. A laboratory host behaves as before.

### V2 repaired (MEDIUM): a recovery list that names another tenant stops the start

A fail-closed host now raises `local_workspace_host_recovery_tenant_mismatch` with the setting name, not the values,
before connected-source rehydration, the worker or recovery. This replaces the FIXF residual on the recovery list. The
rule is written in `.env.example` and the README. A laboratory host is unchanged. Two connected-source wiring tests and
one Slack lifecycle test relied on a mixed pair; their fixtures now name one tenant, with the same assertions. No
shipped configuration sets either value.

### V4: tests for the surviving mutations

New tests each failed under one temporary mutation (recovery prefix removed, claim tenant comparison, recovery tenant
comparison, vendor knowledge binding); the files were restored.

### Other all-tenant passes of the application (read, not run)

- Connected-source recovery and rehydration: limited to the listed tenants; covered by the V2 refusal.
- Sync worker claim and recovery: bound since FIXF.
- Artifact retention sweep: configured tenants of the host's own local artifact store only.
- Governance provisioning at startup: host tenant only.
- Authorization transaction cleanup and `recover_running_operations_for_tenant`: per tenant, no production caller.
- Slack companion start and file watcher sidecar: no store pass at startup.
- Background ingest Kafka consumer: not a startup pass; its tenant handling was not traced.

### V3 open (LOW)

Not repaired; it needs a change under `intergrax/`. The new tests show that rows of `tenant-a:b` are not claimed or
recovered by the worker of `tenant-a`; they can still fill its bounded scans.

### V5 open (LOW): confirmed by reading, not run

`intergrax/integrations/_shared/p2/clients.py:70` (`DynamoDBDocumentStore.query`) accepts `partition_key`, `limit` and
`row_key_prefix` only. `document_store_task_queue.py:806` to `810` passes `cursor=cursor` on every claim, also when it
is `None`, and line 1072 passes `row_key_upper_bound` from `_promote_due_delayed`; both raise `TypeError` on this
store. Both arguments came with commit `ce6fbf67ca`; its parent passes neither. The bound recovery passes only
supported arguments. A search of `applications/` found no setting or profile that selects DynamoDB. The provider stays
selectable: it is in the integration catalog, and the cloud platform default for `aws` maps the document store to it.

### V6 open (INFO)

Not repaired; both observations need a change under `intergrax/`.

### Runs

LKW tests: 16 host and hosting files (106 passed, 4 failed before the last format and fixture changes), the Slack
lifecycle, host binding and recovery files after them (13 passed), 17 `tests/workspaces` files (167 passed) and
`test_managed_workspace_api.py` (7 passed). The two unit files for the queue binding and vendor knowledge sync (20
passed). One of the 4 failures was the Slack fixture, repaired. The other 3 stop on
`ModuleNotFoundError: langchain_ollama` in this environment and were not run on the base commit.

## Repair of the three remaining queue findings (FIXH)

Product commit `59c9700b833ed6edf11c8748c7838237873f5765`. Findings V3, V5 and V6 of `INDEPENDENT_CHECK_FIXF.md`. Nothing here is independently
verified.

### V5 repaired (LOW): the DynamoDB document store serves the query contract

`query` takes the cursor, the inclusive upper bound, the equalities and the sort, with the cursor format of the other
stores. A plain page is a keyed read with `ExclusiveStartKey`; equalities and sort read the whole key range first and
use the shared query helper. The cursor key is derived from region and table name, as the Cassandra store derives it
from its configuration. Running the queue showed two further faults, repaired here: boto3 refuses the float values the
queue writes (now written as `Decimal`, read back as int or float), and `get` was not a consistent read. All of this
ran over a fake table, not against DynamoDB.

### V3 repaired (LOW): foreign rows do not use up a bound scan

The prefix `a:` still matches tenant `a:b`; the exact tenant comparison stays. A bound claim, recovery and promotion
now page with the cursor until they have seen their bound of own rows or the partition ends, and stop when a page does
not advance. The cost is one read of every foreign row ahead. An unbound pass reads as before.

### V6 repaired (INFO): promotion and padded ids

A bound claim promotes only its own due rows. A worker bound to a padded tenant id is refused
(`document_store_task_worker_tenant_padded`): enqueue stores the tenant verbatim, so stripping at the binding would
make the worker serve another stored id. LKW and vendor knowledge sync already strip before binding.

### Open: a padded tenant id is accepted by enqueue

Probe: a job enqueued under `" a "` is not claimed by an unbound claim either. The claim strips the id, finds no task
row there, and drops the index row after the orphan grace period. Older than this change and unchanged by it.

### Open: the DynamoDB document store has no conditional writes

The queue therefore runs on it in its single-instance mode.

### LKW host tests not green on this machine

Three LKW host tests (test_run_and_interaction_intake_share_task_executor, test_local_workspace_backend_run,
test_host_resolved_ask_scope_reaches_retrieval) need the Ollama model nomic-embed-text, which this machine does not
have, so they are not green here.

## Repair of the two findings left open by FIXH (FIXI)

Product commit `be2022a332138d68574ad9734f28a06f1e9799f5`. Rows FIXH-DYNAMO-CONDITIONAL and FIXH-PADDED-ENQUEUE. Nothing here is independently verified.

The DynamoDB document store now offers `put_if_absent`, `replace_if_match` and `delete_if_match` through
`ConditionExpression`, comparing the whole stored data, so the queue takes its compare-and-set path on it. Only
`ConditionalCheckFailedException` returns False; other errors propagate. A table object without conditional writes
gives the plain store. A row with empty data is now read back as empty instead of as the whole item. All of this ran
over a fake table, not against DynamoDB.

Enqueue refuses a padded tenant id (`document_store_task_queue_tenant_padded`) and an empty one
(`document_store_task_queue_tenant_required`): no claim can serve either. Refusal was chosen over reading the stored
spelling because no caller was found that relies on such ids and the worker binding already refuses them.

## Settlement of the FIXG, FIXH and FIXI check (FIXJ)

Product commit `fa1087beec4d9fc53c3cf33bf36ee1c9720795cf`. Rows FIXGH-G1 to FIXGH-I5, from
`INDEPENDENT_CHECK_FIXG_FIXH.md`. Nothing here is independently verified; no Kafka, DynamoDB or other live service was used.

G1: the open question is answered by a run over the LKW worker wiring with a stand-in consumer and producer: a job of
the covered tenant `lkw-background-proof` on a host of another tenant ends `FAILED` with `host_tenant_mismatch`, and
the ingest agent is not called. With the execution gate switched off the same test fails. New: a tenant-bound host
refuses to start when the enabled file watcher names another tenant. Two hosts of different tenants on one topic and
group still take each other's jobs; this is documented, not repaired in code.

Correction (finding J2 of `INDEPENDENT_CHECK_FIXJ.md`): this section first said that the background task proof routes
enqueue under `lkw-background-proof` and that the proof job therefore fails on a tenant-bound host. That was wrong. The
name is only the laboratory default of `resolve_lkw_request_tenant`; on the booted strict host the routes enqueue under
the host tenant. They are diagnostic routes, mounted in DEV and STAGE and not in PROD.

I1: the reason written in the FIXI section above and in the code comment at enqueue, that no claim can serve a padded
tenant id, was wrong. `claim_pending` strips the id and serves no other spelling, but `claim_task_for_wake` takes the
handle's tenant as given and could claim such a row. Enqueue still refuses it, to keep one spelling per tenant. The
retention sweep schedule now strips its tenant ids as the other callers do.

H4 and I2: tests added; each failed under the checker's mutation (m12, m14, f6), the files then restored.

H3 and I4: no work needed (bases in the rows). H1, H2, I3 and I5 are OPEN_EC and wait for the Operator: none of these
limitations is accepted here.

## Settlement of the check of the FIXJ repair (ECS-S2-01-RP18)

Rows and record only, no product change. Source: `INDEPENDENT_CHECK_FIXJ.md`. Nothing here is independently verified.

J1: row FIXGH-G1 stays FIXED for what was repaired (the gate refusal of a covered foreign tenant, confirmed by the
check, and the start refusal of a foreign file watcher tenant). The unchanged part, two hosts on the default Kafka
topic and group taking each other's jobs, is now row FIXJ-J1, OPEN_EC, waiting for the Operator. It is not accepted.

J2: the sentence about the proof routes in the FIXJ section above is corrected in place.

J3: added as row FIXJ-J3 after reading both files. `docker/file-watcher-e2e.compose.yml` of the LKW application gives
the watcher tenant `lkw-file-watcher-e2e`, its services read `../.env`, and `.env.example` sets
`LOCAL_WORKSPACE_HOST_TENANT_ID=default`; a search of the `docker` and `scripts` directories of the application found
no other setting of that variable. Not run.

FIXF-NO-EXTRA stays OPEN_EC: in the root `pyproject.toml` at this revision `docling` is still named by the `dev` extra
only and no extra names `requests`. Settling it changes `pyproject.toml`, which this item does not do.

## Settlement of the rows that need no new input (ECS-S5-42-FIXK, 2026-12-30)

Base `43ffd593c3636a64ecb09d22bd88f08fbed3cbed`. Implementer work, not an independent verification and not an acceptance.
`INPUT_REVISION` is now `f9c5ff33cf61a20f8095060cdb5e6def1c85281e` (the compose edit). The builder now cites the Operator
decision, not independent verdict 5, for a Campaign B row closed by ECS-S5-27-R5.

| Row | Old state | New state | Basis |
|---|---|---|---|
| B:EQOA-A4-031 | EXACT_BLOCKED | DISPOSITIONED (delivered fix) | OPD-134; refusal at construction `eca4b67c5b`, negative test, delta check `INDEPENDENT_DELTA_D01_TSG.md` (AI session, not an external audit) |
| B:EQOA-A4-040 | EXACT_BLOCKED | DISPOSITIONED (accepted limitation) | OPD-135 |
| B:EQOA-A2-049 | EXACT_BLOCKED | DISPOSITIONED (accepted limitation) | OPD-136 |
| B:EQOA-A2-030 | OPEN_EC | OPEN_EC | parts b and d closed as limitation (OPD-115); part c open |
| B:EQOA-A7-013 | EXACT_BLOCKED | EXACT_BLOCKED | OPD-124 note added; the decision does not close the row |
| B:EQOA-A7-028 | EXACT_BLOCKED | EXACT_BLOCKED | OPD-126 note added; the decision states no EBH-7 decision |
| A2-017 | OPEN_EC | DISPOSITIONED (Operator decision) | OPD-122 carried out; PDC gate NOT green (1488 passed, 19 failed, 7 skipped), addendum in ECS-S5-40 |
| S2-F3-RP7 | OPEN_EC | FIXED | ledger rowed up to `7217e3fb8d`, freshness 16 passed there (REPIN_18.md) |
| FIXJ-J3 | OPEN_EC | FIXED | `f9c5ff33cf`; checked by reading and a static test, the proof stack was not run |
| A5-007, F1, F2, B1 to B5, B:CF-S5-36-BLOCKERS | OPEN_EC | OPEN_EC | stale "28 later paths unrowed" and `ce1d02775` texts corrected |
| R-REG6-A2029-CITING | OPEN_EC | OPEN_EC | remainder is outside the item scope (below) |
| R-REG5-OLLAMA-TESTS | EXACT_BLOCKED | EXACT_BLOCKED | three tests become five |

A7-027 has no Campaign B closure row and no row here; it stays in the W4 accounting, and its F02-14 question waits for the
Operator. AF-PKG2-D07 also names A2-027; OPD-136 states only the A2-049 detector, so B:EQOA-A2-027 is unchanged.

Wording needed for R-REG6-A2029-CITING (OPD-120), to be added as a dated qualifier with the earlier words kept and no
status label changed: "Qualifier (OPD-120, 2026-12-26): the three EBH-6 records (E01-PRE-01, E02-AUD-01, Protocol 03 B6)
are accepted by the Operator, not independent." Places, under `docs/project/maintainers/`:
`plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:588` and `:2275`;
`qualification/EBH_6_APP_TYP_DEBT_DISPOSITION_REGISTER.md:10`;
`qualification/EBH_6_OD_EBH6_08_CLOSURE_SIGNATURE_RECORD.md:5`, `:9`, `:29`;
`qualification/EBH_6_OPERATOR_DECISION_REGISTER.md:14`, `:15`. Further EBH-6 working documents mention the audit and were
not reviewed one by one.

Not verified: the replay freshness gate was not rerun; it will report the compose path as unrowed until the next re-pin.
The two added LKW tests were not rerun. `pdc_x` part A was not rerun with the missing provider packages. The file
watcher proof was not run. Rows whose text only dates an earlier re-check at `ce1d02775` were left as they are.

Second part of the same item (2026-12-30). PDC gate part A was rerun at `22f5eb1f7c` with the three provider extras
installed: 518 passed, 0 failed, 0 skipped. The first run above stays as history; the gate is still not green (3
impact-map nodes), and the A2-017 basis says so. The compose edit `f9c5ff33cf` is now rowed by ECS-S2-01-RP19
(`ECS-S2-01/REPIN_19.md`, listed under `read_no_row`), which replaces the two "not verified" sentences above about
the unrowed compose path and the missing provider packages. The runs of RP19 are recorded in `REPIN_19.md`.

## ECS-S5-42-FIXL (2026-12-31): records brought in line with the merge of pull request 2365

Base `0af969700009`. Implementer work, not an independent verification and not an acceptance. `INPUT_REVISION` is not
moved: no row was added or changed as FIXED.

| Row | Old state | New state | Basis |
|---|---|---|---|
| S2-D-CLAUSE1 | EXACT_BLOCKED | DISPOSITIONED (delivered fix) | PR 2365 merged (`b54522df57`); `ECS-S2-01/ACCEPTANCE_CHECK_AFTER_PR_2365.md` |
| S2-D-F4 | OPEN_EC | DISPOSITIONED (delivered fix) | text-only commit `f3a5f1ffef` |
| S2-R8-V4 | OPEN_EC | DISPOSITIONED (delivered fix) | `ECS-S2-01/PDC_X_EXCLUSION_ID_DELTA.md`; the fixture is unchanged |
| S2-AC-REVIEW7 (new) | - | OPEN_EC, LOW | no separate classification review of seven members (acceptance check, finding LOW) |
| S2-F1 | FIXED | FIXED | note no longer says that clause 1 waits |

The acceptance check's finding about `document_parser.py` in OD-AF-90, OD-AF-93 and
`ARCH_FREEZE_DEFERRED_FINDINGS.md` belongs to ARCH-FREEZE and is not changed here; row S2-D-F1 already records it.
The acceptance of clause 1 is bound to the unpublished candidate and has to hold again at ECS-S6-01.

Counts: total 445 to 446; DISPOSITIONED 151 to 154; EXACT_BLOCKED 112 to 111; FIXED 149 (unchanged); OPEN_EC 33 to 32.

## ECS-S5-42-REV7 (2026-12-31): classification review of seven members

Row S2-AC-REVIEW7: OPEN_EC to DISPOSITIONED (delivered fix), basis `ECS-S2-01/REVIEW_SEVEN_MEMBERS.md`. The review found no
shim and no parallel authority and three inaccurate cause texts, now corrected; paths, counts and the classifier are
unchanged. `INPUT_REVISION` is not moved. It notes that `graph/handlers.py:46` returns a node without `tenant_id` to any
run; that is the known gap of `graph.get_node` (`TOOL_SELECTOR_RULING_2.md`), covered by OPD-142.

Counts: total 446 (unchanged); DISPOSITIONED 154 to 155; OPEN_EC 32 to 31.

## ECS-S5-42-RP20 (2026-12-31)

Implementer update with re-pin RP20: not an independent verification and not an acceptance. `INPUT_REVISION` moved from
`f9c5ff33cf` to `a2c74305842d7836cc53727bb5c894a4339af6a4`. No builder rule changed.

| Rows | Old state | New state | Basis |
| --- | --- | --- | --- |
| FIXGH-H1, FIXGH-H2, FIXGH-I3, FIXGH-I5, FIXJ-J1 | OPEN_EC | FIXED | FIXM and FIXO; verdicts of the two independent checks and the code. I5 keeps residual F9 as its own row. |
| FIXN-HTTP-BUS, FIXM-F1-F4, F5, F7, F8-F13, F17-F18, F15-F19-F20, FIXO-V1, V2-V3, V4, V5-V7, V8, V9, PGC-CONNECTION-PER-OPERATION, FIXP-QUEUE-CLOSE, RMQ-RECONNECT, PGS-TENANT-SCHEMA | - | FIXED (new) | Records and checks named in each row. FIXM-F6 is in FIXO-V4. |
| FIXM-F9, F14, F16, FIXO-V6, RMQ-WORKER-LOOP, RMQ-WORKER-COVERAGE, PGS-DECISION-DIRECT, PGC-CALLER-STATEMENTS, FIXQ-COVERED-NONHOST, FIXQ-COVERAGE-BINDING, FIXQ-REFUSAL-RETENTION | - | OPEN_EC (new) | Open in the named record or check. No Operator decision covers any of them; none is accepted. |

Also: the note of FIXGH-G1 no longer calls FIXJ-J1 open; `ECS-S5-34/PHYSICAL_DOCKER_RUN_20261231.md` is cited by the
PGC, RMQ and PGS rows; `ECS-S2-01/REPIN_20.md` is listed in `read_no_row`.

Operating limits of these repairs:

- Messages on the old unsuffixed Kafka topic are not consumed: drain it first.
- A broker without topic auto-creation needs the topic setup step.
- The default replication factor -1 needs Kafka 2.4 or newer and was not run against a live broker.
- A rollback to the previous version hides delayed tasks written by the new version.
- Old `1.0` DynamoDB rows read as `1`.
- Every claim costs one extra query of the former shared partition.
- Rows written earlier to the PostgreSQL `public` schema are not read once the tenant schema exists.

Not verified: no live Kafka, RabbitMQ, DynamoDB or PostgreSQL server was used by these repairs, and the physical Docker
reruns are not claimed. Rows that depend on them are unchanged.

Counts: total 446 to 474; FIXED 149 to 171; OPEN_EC 31 to 37; DISPOSITIONED 155 and EXACT_BLOCKED 111 unchanged.

## ECS-S5-42-RP21 (2027-01-01)

Implementer update with re-pin RP21: not an independent verification and not an acceptance. `INPUT_REVISION` moved from
`a2c7430584` to `af2952782b308222b5a9986695c5335666c2b981`
(`4aa203fd8b` plus the certification Dockerfile repair). No builder rule changed.

| Rows | Old state | New state | Basis |
| --- | --- | --- | --- |
| FIXF-NO-EXTRA | OPEN_EC | FIXED | FIXR. No image was built and no docling parse was run. |
| RMQ-WORKER-LOOP, RMQ-WORKER-COVERAGE, FIXQ-REFUSAL-RETENTION, FIXQ-COVERED-NONHOST | OPEN_EC | FIXED | FIXS and the code; test doubles only. The SQLite store keeps refusal entries. The stricter FIXQ-COVERED-NONHOST contract is a decision of the orchestrating session, not of the Operator. |
| R-J-REUSE-STALE | OPEN_EC | FIXED | Physical run part 3: citations re-pointed to `878edcfddc`, P5 9 passed, 0 skipped. Holds only while `878edcfddc` is an ancestor (merge commit). |
| PGC-CALLER-STATEMENTS, FIXQ-COVERAGE-BINDING | OPEN_EC | OPEN_EC (remainder only) | FIXS reports the first as partly closed; the second leaves compositions unbound. |
| RMQ-EMPTY-POLL-SPIN, PGC-DEAD-PEER-BOUND, FIXQ-COVERAGE-BINDING-LKW | - | FIXED (new) | The closed parts, from FIXS. |
| R-J-REUSE-JOINT | - | OPEN_EC (new) | The joint-revision run of the five cited tests (ECS-S6-01). |
| RMQ-AUTO-ACK-LOSS | - | OPEN_EC (new) | RabbitMQ reconnect record and the code. No shipped application starts this worker. Needs a repair or an Operator decision. |
| LKW-CERT-WORKSPACE-MEMBERS | - | FIXED (new) | Noted in FIXR_RECORD; repaired in this re-pin by `af2952782b` with a test that failed first. The image was not built: the in-image `uv sync --frozen` is unverified. |

Also: the notes of RMQ-RECONNECT, PGC-CONNECTION-PER-OPERATION and PGS-TENANT-SCHEMA now cite physical run part 2 at
`878edcfddc`; `ECS-S2-01/REPIN_21.md` is listed in `read_no_row`. No row became an accepted limitation.

Not changed and left for an independent review: rows of the DSX group that are EXACT_BLOCKED on a physical run. Parts
1 to 3 record physical runs, but which of those blockers they settle was not judged here. The one-hour WL-7 soak was
not run.

Counts: total 474 to 480; FIXED 171 to 181; OPEN_EC 37 to 33; DISPOSITIONED 155 and EXACT_BLOCKED 111 unchanged.

## ECS-S5-42-RP22 (2027-01-01)

Implementer update with re-pin RP22: not an independent verification and not an acceptance. `INPUT_REVISION` moved
from `af2952782b308222b5a9986695c5335666c2b981` to `64b4f5b1ecbf58854de4b8a97eebb026d22bad4e`; it is later than the
ledger row head `0486a92e06` because the generator repair `b0ce29fc4a` followed it, and product code is the same at
both. No builder rule changed.

| Rows | Old state | New state | Basis |
| --- | --- | --- | --- |
| RMQ-AUTO-ACK-LOSS | OPEN_EC | FIXED | `dacb889b34`; live settlement run 7 passed. The row note lists what that run does not cover. |
| FIXM-F14 | OPEN_EC | OPEN_EC | FIXT removed the avoidable requests; the needed second requests remain. Settle is now an Operator question. |
| FIXQ-COVERAGE-BINDING | OPEN_EC | OPEN_EC (three cases) | FIXT record and the code. |
| WL7G-C1, WL7G-C2 | - | FIXED (new) | `1ceb19322d`. Memory was not measured again. |
| WL7G-C5 | - | FIXED (new) | `0486a92e06`. An existing installation creates the index once (row note). |
| WL7G-C3, WL7G-C4 | - | DISPOSITIONED (new) | As the diagnosis classifies them: harness choice, harness measurement effect. |
| P2-OVERLOAD-GENERATOR | - | FIXED (new) | `b0ce29fc4a`. The red P2 batch of part 4 stays recorded. |
| P2-OVERLOAD-SUSTAINED | - | DISPOSITIONED (new) | Supplementary test at `ba753f2aa7`, part 6. Exit criterion 4 is left to the independent review. |
| WL7G-AUDIT-RETENTION, DSQ-CASSANDRA-PREFIX, DSQ-SORT-TIES, DSTQ-NO-ADMISSION-LIMIT | - | OPEN_EC (new) | FIXU and DSQ records, part 6 and the code. The DSQ record lists no callers of the sort helper; the row says what git grep showed. |

Also refreshed: the ledger text of A5-007, its F1, F2, B1, B2 rows and `B:CF-S5-36-BLOCKERS` (RP22, cited from
`ECS-S2-01/REPIN_22.md`), S2-F3-RP7, and the notes of RMQ-WORKER-COVERAGE, RMQ-RECONNECT,
PGC-CONNECTION-PER-OPERATION and PGS-TENANT-SCHEMA (parts 4 to 6; the P2 batch of part 4 is red). No row became an
accepted limitation.

For the change-impact review: the one-hour WL-7 run is at `6b01ef1c29`, before FIXU (`1ceb19322d`) and DSQ
(`0486a92e06`), and was not repeated. The 14400 s soak was not run.

Rows of the DSX group that are EXACT_BLOCKED on a physical run keep their state. Run records that may bear on each,
for the independent reviewer (whether they settle the blocker was not judged here; all are in `ECS-S5-34/`):

| Row | Run record to check |
| --- | --- |
| DSX-N3-RES | PHYSICAL_DOCKER_RUN_20270101_WL7.md (WL-6 share of the mix), PHYSICAL_DOCKER_RUN_20270101_PART4.md |
| DSX-E2-RES | PHYSICAL_DOCKER_RUN_20270101_PART4.md (manifests) |
| DSX-F2, DSX-F3 | PHYSICAL_DOCKER_RUN_20270101_WL7.md |
| DSX-F5 | PHYSICAL_DOCKER_RUN_20270101_PART4.md (manifests) |
| DSX-F7, DSX-F8, DSX-F10 | PHYSICAL_DOCKER_RUN_20270101_PART4.md (P4, P5 and P6 chaos batches) |
| DSX-WL7-SOAK | PHYSICAL_DOCKER_RUN_20270101_WL7.md (1 h only; its settle needs the Operator or a 4 h run) |

Counts: total 480 to 491; FIXED 181 to 186; DISPOSITIONED 155 to 158; OPEN_EC 33 to 36; EXACT_BLOCKED 111 unchanged.

## ECS-S5-42-REG8 (2027-01-01)

Implementer levelling: not an independent verification and not an acceptance. `INPUT_REVISION` moved from
`64b4f5b1ecbf58854de4b8a97eebb026d22bad4e` to `738919d2be600cd283d059cf9716811f87e4a125`. No builder rule changed.
Fixes were checked by reading the commit diff and the named tests; the tests of the repairs were not run here.

Counts: total 491 to 540; FIXED 186 to 203; DISPOSITIONED 158 to 187; EXACT_BLOCKED 111 to 108; OPEN_EC 36 to 42.

| Rows | Old state | New state | Basis |
| --- | --- | --- | --- |
| S34V4-3, S34V4-4, S34V4-5, S34V4-6, S34V4-7, S34V4-8, S34V4-11, AUDA-A1, AUDA-A2, AUDA-A4, AUDA-A5, AUDA-A7, AUDA-A8, AUDC-F1, AUDC-F2, AUDC-F3, AUDC-OBS-SKILL-REGISTRY | - | FIXED (new) | V4 review and V4H, audits A to C, decision request, FIXW and FIXX records. |
| S34V4-9, S34V4-12, S34V4-13, AUDA-A3, AUDA-A6, AUDA-LIMITS, AUDB-F1, AUDB-F2, AUDB-F3, AUDB-F4, AUDC-F4 | - | DISPOSITIONED (new) | V4 review and V4H, audits A to C, decision request, FIXW and FIXX records. |
| S34V4-2, S34V4-CELERY, S34V4-PHYSICAL, AUDB-F5, PUBDEC-1-PHASE, PUBDEC-2-REOPENS, PUBDEC-3-EXCEPTIONS, PUBDEC-4-EBH7, PUBDEC-5-REFREEZE, FIXW-LIMIT-LEGACY-MSG, FIXW-LIMIT-PUBLIC, FIXW-LIMIT-SCHEDULER, FIXX-LIMIT-CLAIM, FIXX-LIMIT-BIND-RUN, FIXX-LIMIT-AUDIT-SINK | - | EXACT_BLOCKED (new) | V4 review and V4H, audits A to C, decision request, FIXW and FIXX records. |
| S34V4-10, AUDC-OBS-CONTEXT-HOOK, AUDC-OBS-PROOF-TYPEERROR, PUB-DRAFTS-REGENERATE, FIXW-LIMIT-NOT-RUN, FIXX-FLAKY-WALLCLOCK | - | OPEN_EC (new) | V4 review and V4H, audits A to C, decision request, FIXW and FIXX records. |
| TSEL-RAG-DELETE, TSEL-OPENAI, TSEL-COLLAB, TSEL-DATABASE, TSEL-DBSCHEMA, TSEL-GRAPH, TSEL-DOCUMENT, TSEL-WORKFLOW, TSEL-BILLING, TSEL-CRM, TSEL-BRAINTRUST, TSEL-A, TSEL-B | EXACT_BLOCKED | DISPOSITIONED | OPD-142. |
| DSX-N3-RES, DSX-F2, DSX-F5, DSX-F7 | EXACT_BLOCKED | DISPOSITIONED | Review V4 section 6. |
| CUR-B4 | EXACT_BLOCKED | DISPOSITIONED | OPD-117 and review V4 (scoped acceptance; residuals have own rows). |
| V4D-2 | EXACT_BLOCKED | OPEN_EC | OPD-141 accepts it, valid only with a green final CI (ECS-S6-01). |
| DSTQ-NO-ADMISSION-LIMIT | OPEN_EC | EXACT_BLOCKED | Review V4 finding V4-1 (Operator question OQ-1). |
| DSX-E2-RES, DSX-F3, DSX-F8, DSX-F10, DSX-WL7-SOAK, A3-012-L1, A3-012-L2, KR-06, KR-08, KR-09, KR-12, A0-007, A3-021, A7-005, A7-029, A3-004, A6-004, C-SKILL-X, C-PDC-X, C-CONFIG-X, C-GOV-X, C-CTRL-X, C-COMPAT-X, C-EBH-567, C-REPLAY-X, C-VERIF-READING, TLXV3-F2, R-REG5-WB08-MODULE-FATE, S2-RT-1, S2-RT-2, REC-E3, R-REG6-LOW-ITEM1, R-REG6-KR31, R-REG6-REG07-NODE, R-REG6-EBH7-F10, R-REG6-PR2361-OPEN, R-REG6-HOSTS-NO-TENANT | unchanged | unchanged | Blocker texts refreshed: ARCH-FREEZE closed (1d6173e62b), held paths still FREEZE_HOLD; DSX rows from review V4. No status changed only because ARCH-FREEZE closed. |

`OPERATOR_QUESTIONS.md` groups the rows that wait for the Operator.

Left as they were: DSQ-SORT-TIES and DSQ-CASSANDRA-PREFIX (ECS-S5-42-FIXY, another worktree). CUR-B4 rests on a
review of candidate `64b4f5b1ec`; later product changes need a delta review. Audit C text M6 is outdated after FIXX.
Not changed in `MIGRATION_AND_ROLLBACK.md` because the sentences carry no package mark, and stale: section 5 says
the LLM hook subject of audit C F3 is not assigned (FIXX repaired it) and that the A-6.7 acknowledgement has no name
(it is `acknowledge_unread_public_rows`); the LKW section says the README is not changed (FIXW changed it).

Files read: `ECS-S5-34/INDEPENDENT_REVIEW_S5_34_V4.md` (findings, sections 6 to 8, questions), `V4H_RECORD.md`,
the three audit reports (finding tables and observations), `MIGRATION_AND_ROLLBACK.md` (marked sentences, section 5),
`OPERATOR_DECISION_REQUEST.md`, `FIXW_RECORD.md`, `FIXX_RECORD.md`, `ARCH_FREEZE_CLOSURE_IMPACT.md`,
`CAMPAIGN_C_DOSSIER.md`, `BINDING_INPUT.json` (surface blockers), `OPERATOR_DECISIONS_2026-12-26.md` (the cited rows).
Not read in full: the physical run reports of 2027-01-01 (cited through the review), the ten reopen drafts,
`PUBLICATION_CLASSIFICATION.md`, `ECS-S7-04/EVIDENCE.md` beyond its blocker statement.

## ECS-S5-42-REG9 (2027-01-01)

Input revision `6580e658a9d35bc36ed73186837ac48d21b9bb2d`. Producer refresh; no acceptance and no Operator decision is made here.

- Quoted places that moved were re-read; rows A3-004, A6-004 and the surface rows were rewritten where the content changed.
- Recorded answers applied: OPD-16a, OPD-101, OPD-131, OPD-132, OPD-135, OPD-136, OPD-143 to OPD-147, OPD-02 with OPD-116. A permission to run is not a result: those rows are `OPEN_EC` with the item that must run.
- `MRP-DEFAULT-ALLOW` and `TLXV3-F1` are `FIXED` (PR 2018, `c0c9d75143`); `tests/unit/agents/persistence/test_catalog_declarative_invoker.py` passed, 14 of 14. The invoker change has no recorded independent read.
- New rows: `FIXW-W1` to `FIXW-W5` and `FIXX-X1` (`FIXED`, `e58732e398`), `FIXW-W6`, `FIXX-X2`, `FIXX-X3`, `FIXZ-LIMIT-LIVE`, `A3-030`, `C-SURFACES-NO-VERDICT`.
- `ECS-S5-28/INDEPENDENT_VERDICT_M3.md`: A3-004 and A3-030 are both MET WITH LIMITS. Their rows stay `EXACT_BLOCKED` until ARCH-FREEZE or the Operator records the disposition.
- `ECS-S7-04/INDEPENDENT_CHECK_AFCLOSE.md`: OPD-14 is met, scoped; it clears the pin part of A6-004 only.
- Builder: a Campaign B override may move an `EXACT_BLOCKED` row to `OPEN_EC` when an Operator answer removed the external blocker.
- `OPERATOR_QUESTIONS.md` has three lists: 11 questions before the qualification, 13 for publication or closure, and the items that are not questions.
- The stale sentences named in the REG8 section were corrected in `PUBLICATION/MIGRATION_AND_ROLLBACK.md`.
- `DSQ-SORT-TIES` and `DSQ-CASSANDRA-PREFIX` stay `OPEN_EC`: branch `ecs-s5-42-fixy` had no committed `FIXY_RECORD.md` at this refresh.

## ECS-S5-42-REG10 (2027-01-01)

Input revision `2a3876fc03685ae2da429fcc9aa019650d19474c`. Producer refresh; no acceptance and no Operator decision is made here. No product code and no test changed, and no product test was run by this item.

Counts: total 552 to 584; FIXED 211 to 221; DISPOSITIONED 190 to 197; EXACT_BLOCKED 96 to 98; OPEN_EC 55 to 68.

| Rows | Old state | New state | Basis |
| --- | --- | --- | --- |
| DSQ-SORT-TIES, DSQ-CASSANDRA-PREFIX | OPEN_EC | FIXED | FIXY, `cbf982f5b1` |
| FIXQ-COVERAGE-BINDING, FIXO-V6 | OPEN_EC | FIXED | FIXAA, `0fd3deb7a8`; remainders are the FIXAA rows |
| FIXD-H5, AUDC-OBS-PROOF-TYPEERROR, FIXX-FLAKY-WALLCLOCK | OPEN_EC | FIXED | FIXAB, `4b0c4ff979`; the wallclock repair is tests only and the failure was never reproduced |
| FIXW-LIMIT-PUBLIC | EXACT_BLOCKED | FIXED | FIXAB, `4b0c4ff979` |
| FIXZ-Z1, FIXY-MONGO-NULL | new | FIXED | FIXAB, `4b0c4ff979` |
| FIXY-Y1, FIXY-Y2, FIXY-Y4 | new | DISPOSITIONED | `delivered_fix`; closed by ECS-S5-42-FAAV |
| FIXAB-AB4, INVOKER-INV2, INVOKER-INV4, INVOKER-INV5 | new | DISPOSITIONED | `no_action`, basis in the row |
| FIXAA-AA1 to FIXAA-AA8, FIXAA-LIMIT-CONSTRUCTOR, FIXAB-AB1, FIXAB-AB2, FIXAB-AB3, FIXAB-AB5, FIXAB-LIMIT-BSON-TYPES, INVOKER-INV1, INVOKER-INV3, FIXY-Y3, FIXZ-Z2, FIXZ-Z3, RP23-PENDING-RUNS | new | OPEN_EC | not repaired; settle names the Operator decision, the later repair or the campaign run |
| JOINT-Q1, JOINT-Q2, JOINT-Q3 | new | EXACT_BLOCKED | open questions of `ECS-S6-01/JOINT_RUN_PLAN.md`, owner Operator |
| MRP-DEFAULT-ALLOW, TLXV3-F1 | FIXED | FIXED | independent read FAAV cited; the refusal holds on the invoker path |
| A5-007, A5-007-F1, A5-007-F2, A5-007-B1, A5-007-B2 | OPEN_EC | OPEN_EC | RP23 rows added up to `0a7392800f`; its last runs are pending |
| AUDC-OBS-CONTEXT-HOOK | OPEN_EC | OPEN_EC | not changed by FIXAB; consequence stated, question A16 |
| FIXE-CONTAINER-ENTRY, REC-E2-G3, TEN3-F5, TEN3-F6-F8 | OPEN_EC | OPEN_EC | read at `2a3876fc03`: present (F8 not re-run); owner is now the Operator |

- FIXW-W1 to FIXW-W5 and FIXX-X1 were already `FIXED` and did not change.
- `B:CF-S5-36-BLOCKERS` keeps its wording of the ledger state (rowed up to `0486a92e06`); the RP23 addition is on the A5-007 rows.
- `OPERATOR_QUESTIONS.md`: A3 removed, A12 to A24 added; list A is not answered.
- `PUBLICATION/MIGRATION_AND_ROLLBACK.md`: behaviour changes of FIXY, FIXZ, FIXAA and FIXAB added; the sentence that decision checkpoints are not checked was corrected. The held-path inventory was not regenerated.
- Record statements that do not hold: FIXAA_RECORD says a repeat of a settled task writes nothing; the independent review (AA-1) shows a concurrent repeat can reset the status.

## ECS-S5-42-REG11 (2027-01-02)

Input revision `e62b9dc87a6571ee65af7864a124b01daabbc927`. Producer refresh. No new acceptance and no new Operator decision is made here: OPD-148 to OPD-157 are applied, and `INDEPENDENT_DELTA_FIXAC.md` is cited. No product code and no test changed.

Counts: total 584 to 595; FIXED 221 to 227; DISPOSITIONED 197 to 217; EXACT_BLOCKED 98 to 77; OPEN_EC 68 to 74.

Per actor, for the 151 rows that are not settled (producer grouping by the `owner` and `settle` texts):

| Actor | OPEN_EC | EXACT_BLOCKED |
| --- | --- | --- |
| Operator (a question or an input of the Operator) | 7 | 28 |
| Campaign work | 47 | 0 |
| Later repair, or an acceptance when somebody asks for one | 20 | 0 |
| Named role or programme owner outside the campaign | 0 | 23 |
| Nobody named since ARCH-FREEZE closed (the Operator can name one) | 0 | 26 |

| Rows | Old state | New state | Basis |
| --- | --- | --- | --- |
| FIXAA-AA1, FIXAA-AA2, FIXAB-AB1, INVOKER-INV1, AUDC-OBS-CONTEXT-HOOK, TEN3-F5 | OPEN_EC | FIXED | FIXAC, `bfa0d1e384`; accepted in `INDEPENDENT_DELTA_FIXAC.md`; TEN3-F5 also `f8aa983aea` for the generated host |
| DSTQ-NO-ADMISSION-LIMIT, FIXW-LIMIT-LEGACY-MSG, FIXW-LIMIT-SCHEDULER, FIXX-LIMIT-CLAIM, FIXX-LIMIT-BIND-RUN, FIXX-LIMIT-AUDIT-SINK, DSX-F10, DSX-E2-RES | EXACT_BLOCKED | DISPOSITIONED | `accepted_limitation`; OPD-150 to OPD-153 |
| WL7G-AUDIT-RETENTION, FIXM-F9, FIXM-F14, PGS-DECISION-DIRECT, PGC-CALLER-STATEMENTS, FIXE-CONTAINER-ENTRY, REC-E2-G3 | OPEN_EC | DISPOSITIONED | `accepted_limitation`; OPD-151, OPD-152, OPD-156, OPD-157 |
| S34V4-CELERY, JOINT-Q1, JOINT-Q3 | EXACT_BLOCKED | DISPOSITIONED | `owner_decision`; OPD-153, OPD-148, OPD-149 |
| C-SKILL-X, C-PDC-X, C-CONFIG-X, C-GOV-X, C-CTRL-X, C-EBH-567, C-SURFACES-NO-VERDICT | EXACT_BLOCKED | OPEN_EC | OPD-154: one joint independent review on the final candidate; no verdict |
| S2-F7, RP5-5b-7-CLS, C-COMPAT-X | EXACT_BLOCKED | OPEN_EC | OPD-155, work item ECS-S2-01-CLX; not fixed |
| RP23-PENDING-RUNS | OPEN_EC | DISPOSITIONED | RP24: freshness 15 passed on `44afae9e4e` plus the corrected node on `94e04faeca`, not 16 on one commit |
| PUBDEC-1-PHASE | OPEN_EC | DISPOSITIONED | OD-AHE-01 switched the phase to `POST_FREEZE`; that part of OPD-143 is moot |
| FIXAC-AC1 to FIXAC-AC10, FIXAC-COMPOSITION | new | OPEN_EC | delta review of FIXAC and the composition finding of `FIXAC_RECORD.md`; not repaired |

- Not applied as a closure, because the decision wording does not cover the whole row: S34V4-10 stays OPEN_EC (OPD-150 answers the question; the two evidence documents are not aligned); FIXM-F16 stays OPEN_EC (option (a) of A5 keeps the end of the former partition query). C-COMPAT-X: OPD-155 covers the classifier; no owner is named for the DF-292 result of the surface verdict.
- Not decided: FIXAA-AA5 (A14), JOINT-Q2 (A19), TEN3-F6-F8 (A24), list B, the exception records.
- Stale texts: 32 exact blockers that named ARCH-FREEZE or one of its tasks as the acting owner now say who can act; the sentence that the held-path phase is `FREEZE_HOLD` was replaced; the A5-007 rows, `B:CF-S5-36-BLOCKERS` and `B:EQOA-A3-019` no longer wait for ARCH-FREEZE owners.
- Facts that did not hold: the FIXAC record on the index status (AC-1), corrected there; the verdict path `intergrax/file_watcher/runtime.py` is `applications/local_workspace_application/file_watcher/runtime.py`.
- Publication drafts: exception drafts renumbered HPX-0002 to HPX-0014; `invoker.py` is also under HPX-0001 with another blob; the dashboard tenant change is assigned to GOVERNANCE_BOUNDARY (producer assignment, not reviewed). The inventory and hashes were not regenerated.

## ECS-S5-42-REG12 (2027-01-02)

Input revision `3190009fd8ed7c8bf560b1c08768c8ffedc2e728`. Producer refresh after ECS-S2-01-CLX (`6bd6d8969b`) and `f0993ea8d3`. No acceptance and no Operator decision is made here. No product code and no test changed by this item, and no product test was run by it.

Counts: total 595 to 595; FIXED 227 to 229; DISPOSITIONED 217 to 218; EXACT_BLOCKED 77 to 77; OPEN_EC 74 to 71 (the last step, S34V4-10, by the orchestrator at `3190009fd8`).

| Rows | Old state | New state | Basis |
| --- | --- | --- | --- |
| S2-F7, RP5-5b-7-CLS | OPEN_EC | FIXED | ECS-S2-01-CLX, `6bd6d8969b`; `ECS-S2-01/CLASSIFIER_REPAIR.md` sections 1 and 2, with the identity test and the registry independence test; not yet independently reviewed (ECS-S5-42-REG8V) |
| C-COMPAT-X | OPEN_EC | OPEN_EC | settle text only: the classifier part is done; the surface verdict is missing and no owner is named |
| S34V4-10 | OPEN_EC | DISPOSITIONED | `f0993ea8d3` records the queue admission limit on row 4 of both documents; `3190009fd8` adds the W6 status of exit 4 (NOT PROVEN, excluded; the W6 correction controls) |

- Limit kept: `CONTRACT_SCHEMA_REGISTRY` and `RUNTIME_SCHEMA_REGISTRY` are still read directly by the classifier.
- `ECS-S2-01/CLASSIFIER_REPAIR.md` is cited by the three classifier rows.

Per actor, for the 148 rows that are not settled (producer grouping as in REG11):

| Actor | OPEN_EC | EXACT_BLOCKED |
| --- | --- | --- |
| Operator (a question or an input of the Operator) | 7 | 28 |
| Campaign work | 44 | 0 |
| Later repair, or an acceptance when somebody asks for one | 20 | 0 |
| Named role or programme owner outside the campaign | 0 | 23 |
| Nobody named since ARCH-FREEZE closed (the Operator can name one) | 0 | 26 |
