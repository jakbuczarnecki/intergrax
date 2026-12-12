# ECS-S1-16-R1 Product ownership and integrity binding (R19): evidence record v3

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16, 1.7, 1.8)
- Answers: [INDEPENDENT_VERDICT.md](INDEPENDENT_VERDICT.md) (NOT ACCEPTED, V-1..V-7) on [EVIDENCE_V2.md](EVIDENCE_V2.md).
  EVIDENCE.md, EVIDENCE_V2.md, INDEPENDENT_STATEMENT.md and INDEPENDENT_VERDICT.md are unchanged history.
- Base: `origin/development` at `54615418b1d5adbb31a68a86b9c3bd670e1d3460` (contains PR 1732).
- Product change: commit `3d33bb950d4a1765add3c3e70461afe322ff250a` (last product commit). Test-only commit after it:
  `9ec5ae0467210b0d517c552960c97d4336ed3366` (replay-x rows). Product tree is the same at both; every run of
  section 3 is of `9ec5ae046`. Only files of this directory follow it. A later change of `development` outside this
  branch is not covered (Q6).
- Platform: Windows, Python 3.12, `uv run pytest -p no:randomly`, no xdist, no Docker. The goal test-claim could not be
  used (this session holds no goal id); no run was shared with another session.
- Status of this record: produced by the item agent. It is **not** an independent statement; element 10 stays open.

## 1. What changed against V2

| Verdict finding | Change | State |
|---|---|---|
| V-3 impact map | The six exact-file entries of #1657 are removed from `impact_map.py` and the generated JSON (both files are byte-equal to their parent of #1657 again, and equal to the re-pin base `4cc2afcb9`). A test asserts the default-deny for the six paths. | Closed on this tree |
| V-5 CRLF | `tests/qualification/roadmap_replay_x/_prod_delta_disposition.py` is LF on `development` (`git ls-files --eol`: `i/lf w/lf`); #1657 no longer changes it (V2 merge note). The only edit now is wiring (section 2). Nothing to restore. | Closed, no action needed |
| V-6 allowed head | The new row cites its own head (commit `3d33bb950`, which contains the change); the head is an allowed head for this row group only. | Closed for this row |
| V-7 audit range | Audit extended to the first-parent head `2bfbe6943` (section 4). | Closed |
| V-4 compat-x / pre-merge revision | Set D not rerun by this item. #1732 (ECS-S2-01-RP2) re-pinned COMPAT-X; its independent verification is running in another session. | Open, see section 5 |
| V-1 W4 owner | No owner bound; needs an Operator decision. | Open |
| V-2 independent statement | A new statement must come from another agent. | Open |

### Impact map choice (V-3)

Choice: **remove** the six entries; do not make them FULL-impact. Reason: removal restores the default-deny that
`changed_since.py` already implements (an unmapped product path selects the FULL check set), adds no new table entry
and no new claim, and needs no proof that a given subset is sufficient: no manifest entrypoint names these modules
and the V2 domain ids were a judgement, not an import analysis. A FULL-impact entry would give the same selection
but keep six hand-written rows that say nothing the default does not. Cost: a change of these six paths always runs
the full set (intended, fail-closed).

Test: `test_unproven_runtime_modules_stay_default_deny` in
`tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py`. For each path: the file exists,
`check_ids_for_changed_path` is empty, `unmapped_product_paths` (with the real entrypoint coverage) returns the path, so
`plan_changed_since_selection` takes the escalation branch to FULL. This asserts the selected set rather than the
absence of a table row.

- Red (on the code before the change, new test only added): exit 1, 1 failed, 11 passed; first assertion failure: ids
  `ENT-A-REC-01/02/03`, `ENT-A-STA-03`, `TEN-PROVIDER`, ... selected for the lifecycle module instead of none.
- Green (after the change): exit 0, 12 passed.

## 2. Replay-x row

New file `tests/qualification/roadmap_replay_x/_ecs_s1_16_r1_prod_delta.py` (two rows, one per path, disposition text:
the six entries removed, supersedes the #1657 row of ECS-S2-01-RP3 for the path, file equals the re-pin base again;
regression evidence `test_changed_since_impact_map.py`), wired in `_prod_delta_disposition.py` (import, allowed head,
row list, scoped tuple; 6 added lines, LF). The RP3 rows are not edited and now describe the earlier state; the new row
says so.

Qualification head: `3d33bb950`, the product commit, committed before the row so the head contains the change. The gate
checks the head by membership in the allowed set, not by ancestry, so the head needs no later rewrite. Because both
paths equal the re-pin base again, the unscoped gate does not see them; the rows keep the comparison with the older
DUP-X pin valid.

## 3. Runs (revision `9ec5ae046`)

| Run | Command scope | Exit | Result |
|---|---|---|---|
| Red | `test_changed_since_impact_map.py` before the change | 1 | 1 failed, 11 passed |
| Green | `test_changed_since_impact_map.py` after the change | 0 | 12 passed |
| A | files of EVIDENCE.md section 2 (OTLP, P2C, strict GCA lifecycle, fail-closed endpoint) | 0 | 98 passed, 1 warning |
| B | authenticated strict GCA (EVIDENCE.md section 2, 16 files, ECS-S1-13 list) | 0 | 149 passed, 1 warning |
| R | `test_ec03_prod_delta_disposition.py`, `test_roadmap_replay_x_closure_counter_integrity.py`, `test_roadmap_replay_x_mechanical_exit_gates.py`, `test_roadmap_replay_x_scoped_path_net_zero.py`, `test_changed_since_impact_map.py` | 1 | 73 passed, 3 failed |

A and B ran once each after the last product change (the commit after it is test-only). JUnit files are under
`.tmp/` and not committed.

Run R, the 3 failures (`test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`,
`test_replay_x_b6_r2_reconciliation_zero`): the reported unscoped path is
`intergrax/runtime/events/spine_payload_codec.py`, last changed by #1730 (AFS-W2-08-P22, `9a33246a3`) on
`development`, with no disposition row. It is not in this diff, so it is a defect of `development` outside this item
and is not repaired here (needs its own row, owner of AFS-W2-08-P22). With one row more or less of this item nothing
else is reported; no `wrong_qualification_head`, `scoped_path_not_in_prod_diff` or other violation of the new rows.

## 4. No-gate-bypass audit (V-7)

`audit_no_gate_bypass.py --head 2bfbe6943e53ab7e5fe2c2a2c7c99f37747d8726` (the first-parent head of `origin/development`
when run; baseline `a3ca48420`, unchanged script), exit 0, 202 s. Output: `NO_GATE_BYPASS_AUDIT_V3.jsonl` and
`NO_GATE_BYPASS_AUDIT_SUMMARY_V3.json` (the V2 files stay). The 214 V2 rows are all present and unchanged in the new
file (`comm`), plus 81 new rows.

- 295 first-parent commits: **295 CLEAN**, 0 findings. 11 non-squash merges, one required set in all rows
  (`ci-smoke`, `boundary-gates`), 2 policy blobs (change at `38e947003`).
- Informational non-green: `governance-fast` in 19 rows (informational by policy). 25 commits lack the guard sentence
  in the message (the V2 anomaly list plus later ones; `not_via_guard_message` in the summary). Anomalies as in V2
  (#1438 two commits, #1535 empty squash). No new anomaly.
- Limits unchanged: the rollup holds the latest run per check; the `development` ruleset requires no status check, so
  this shows guard behaviour, not enforcement. The 81 new rows were not sampled against `gh pr view` by hand; the
  independent verdict sampled 15 of the first 214.
- New rows include the merges up to `2bfbe6943`, i.e. later than the base of this branch.

## 5. Clauses and R19 elements

| Clause | State |
|---|---|
| 1 five areas, one owner each | **Open.** Four areas as in V2. W4: no owner bound; needs an Operator decision record naming one vocabulary id (V-1). Not claimed. |
| 2 lifecycle results on the product-final revision | A and B green on `9ec5ae046` (product tree final for this item). Merge result not yet existing; after the merge the binding to the merged revision must be repeated. Open until then and until compat-x is settled. |
| 3 every binding R19 element | See table; elements 2 (compat-x) and 10 open. |

| # | Element | State |
|---|---|---|
| 1 | Write set | Met on this branch: product change = removal of six entries with red-first test; replay-x rows added, RP3 rows untouched. Run R shows one unscoped path of #1730 that is not this item's. |
| 2 | Required gates pass | **Not claimed.** compat-x depends on the running independent verification of PR 1732; set D not run here. Run R is red by a #1730 path. |
| 3, 4 | Identifiable revision, traceable results | Met (section 3; no JUnit digest committed) |
| 5, 6, 7, 8 | Integration branch, binding, ancestry, history | Base and audit head are on `origin/development`; this record only once merged |
| 9 | No gate bypass | 295 of 295 CLEAN for the policy's required set (section 4) |
| 10 | Independent evidence | **Open.** The new statement comes from another agent after this record |

## 6. What stays open

1. V-1 / clause 1: W4 owner needs the Operator.
2. Compat-x (element 2): pending the independent verification of #1732; set D is to be rerun by whoever writes the new
   statement, on the merge result.
3. Defect on `development`: no replay-x row for `spine_payload_codec.py` (#1730); three replay-x tests red.
4. Element 10: independent statement on this content.
5. Re-binding of sets A and B to the merge result after this branch merges.
