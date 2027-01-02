# ECS-S2-01 re-pin RP24 - the repair batch FIXAC and the merge of the Adaptive Harness

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner or classifier source
changed by this re-pin. The merge brings development's own changes of gate files, unchanged in meaning. Branch
`ecs-s2-01-rp24`, from `77b64f08dc6c08c08c71122221cb30eda83cf810`.

## Product change

`77b64f08dc` (FIXAC, diff against its first parent). Development `f530dfec71` (PR 2461, Adaptive Harness, 94
product files) was then merged by `2d5d84ef2d8e356174e95dc6da38c230b0ad5172`, and development `2fb8de3c77` (PR 2462,
documents and one test, no product file, no row) by `d4e26dadaa1b948ae907697e568524bf5215e1b7`. This re-pin changes
no product file.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp24_prod_delta.py`, 12 path-exact rows with head
`77b64f08dc6c08c08c71122221cb30eda83cf810`, one for every path under `intergrax/`, `agents/` and `applications/`
that FIXAC changed (test files under `applications/` included). `_without_p27_rows_for` also drops RP24 rows (no
assertion changed).

## Merge

Six files conflicted. Both sides' entries and history are kept. Counters, identities and line-bound ids were
recomputed from the merged tree with the repository's own scanner (`build_closed_world_report()`).

| Pin | Campaign branch | Development | Merged | Moved by |
|---|---|---|---|---|
| raw candidates | 7649 | 7703 | 7704 | Adaptive Harness; FIXAC +1 |
| remainder raw candidates | 7648 | 7702 | 7703 | same |
| semantic surfaces | 2139 | 2163 | 2164 | Adaptive Harness; FIXAC +1 |
| legacy-projected surfaces | 2043 | 2065 | 2067 | Adaptive Harness; FIXX +1 (RP23); FIXAC +1 |
| exclusions | 5510 | 5540 | 5540 | Adaptive Harness; FIXAC moved ids by line only |
| remainder fingerprint | as before RP24 | `f4ac6d3a...` | `f8389a3f...` | both |
| `compat.shim` candidates | 534 | 537 | 537 | Adaptive Harness |
| shim delta added paths | 63 | 66 | 66 | Adaptive Harness |
| exact delta `added_vs_basis_accepted` and the negative-control count | 34 | 37 | 37 | Adaptive Harness |

- The one new candidate, surface and persisted-without-version finding against development is
  `runtime/nexus/context/context_manager.py::ContextManager`. FIXAC (`bfa0d1e384`) added the parameter
  `persist_shared`; the scanner reads the marker `persist_` next to `model_dump`. A reconciliation row records it as
  `not_a_persisted_schema` (a service class without stored fields; its values live in task metadata, carried by
  `task_checkpoint.v1`). This is the implementer's assessment; it was not independently verified.
- New re-pin group `G-bfa0d1e38` and ticket `ECS-S2-01 RP24`.
- Exclusion ids carry line numbers. Where development's list named a line that the merged tree no longer has
  (the campaign repairs moved the call), the id was replaced by the merged line of the same call, one for one per
  file and call. No other entry of development was removed.
- `added` lists were checked against both parents: the baseline identity sets implied by development's fixture and
  scan and by the pre-FIXAC fixture and scan agree for candidates and surfaces.
- `_REVIEWED_NO_LONGER_MATCHING` in the exact-delta negative controls names
  `runtime/adaptive/agent_design_search/promotion_approvals.py`, which the Adaptive Harness removed from the
  matching set; the equality assertions stay exact.
- `measured_at_sha` names the merge `2d5d84ef2d`.

### `nexus/tools/invoker.py`

Both sides changed it and it merged without conflict. The changed lines of the merged file against each parent
equal the changed lines of the other side alone, so both changes are intact, including the INV-1 trace events of
the two refusals. The Adaptive Harness addition refuses a side effect in shadow execution inside
`_prepare_invocation`, before any pre-effect claim, so it does not meet the claim-release logic. No product-code
decision was needed.

### Development's product files

Development recorded no replay ledger row for PR 2461. On the merged tree the freshness functions named 43 stale
row heads and 52 paths without a row. Two of the unrowed paths are the known pending renamed modules of the gate
(`KNOWN_PENDING_RP4_UNROWED_PATHS`). The other 93 are files of PR 2461; `nexus/tools/invoker.py`, changed by both
sides, was covered by the ancestor rule and gets a row too.

Module `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp24_merge_prod_delta.py`: 94 path-exact rows, one per
product file of PR 2461, head = the merge `2d5d84ef2d8e356174e95dc6da38c230b0ad5172`. Their descriptions are derived
mechanically from the diff (module docstring and changed definitions), not written by reading each change. The
witness is a test that imports the module or names a symbol of it. No test does so for `promotion_approvals.py`,
`w2_evidence.py`, `signal_emission.py` and `external_effect_scope.py`; their rows name the caller through which the
witness covers them. This is weaker than the rows of the repair batches; review it as such.
`_without_p27_rows_for` also drops these rows (no assertion changed).

## Register

`RP23-PENDING-RUNS` quoted a line that the last RP23 record commit replaced, which made 8 register tests fail. The
row now quotes the line on the freshness gate, and the register output was regenerated. REPIN_24 is listed in
`read_no_row`.

## Commands

Every run went through `scripts/hooks/igx_bounded.py run --name <name> --limit <seconds> --` followed by
`.venv/Scripts/python.exe -m pytest` and the files of the run; a run counts by the state and exit code in its task
file. The replay, TRACE-X and COMPAT-X parts use the file lists of the RP23 runs; part 3 of COMPAT-X also takes
`test_compat_x_event_evolution_data_lifecycle_site.py`, which came with the merge.

## Runs on the merged state

| Name | Files | Revision | Result | Seconds |
|---|---|---|---|---|
| rp24m-replay | replay ledger files without the freshness gate, s5_42 register test, s5_27 closure tests | `44afae9e4e` | 505 passed | 201 |
| rp24m-tx1 | TRACE-X files 1-15 | `44afae9e4e` | 315 passed | 185 |
| rp24m-tx2 | TRACE-X files 16-29 | `44afae9e4e` | 285 passed | 1206 |
| rp24m-tx3 | TRACE-X files 30-43 | `44afae9e4e` | 143 passed | 194 |
| rp24m-cx1 | COMPAT-X files, part 1 | `44afae9e4e` | 166 passed | 2274 |
| rp24m-cx2 | COMPAT-X files, part 2 | `44afae9e4e` | 131 passed | 283 |
| rp24m-cx3 | COMPAT-X files, part 3 | `44afae9e4e` | 145 passed | 1307 |
| rp24m-ratchet | `tests/unit/governance/test_no_em_dash_ratchet.py` | `44afae9e4e` | 3 passed | 34 |
| rp24m-invoker | `tests/unit/runtime/nexus/tools` and `test_ahs_w6_03_shadow_execution.py` | `44afae9e4e` | 785 passed, 1 skipped | 53 |
| rp24m-freshness | row-head freshness gate, 16 tests, alone | `44afae9e4e` | 15 passed, 1 failed | 5887 |
| rp24m-freshness-red | the corrected node only | `94e04faeca` | 1 passed | 725 |

### The one red freshness test

`test_real_ledger_with_a_stale_rp7_head_is_red` found no violation. Its seeded path `promotion_bridge.py` was
covered only by its RP7 row until PR 2461 changed it and this re-pin added the merge row. The seeded old head was
therefore hidden by a newer row; the ledger itself was complete. The test now drops the later rows of that one path
with `_without_p27_rows_for`, as the other seeded tests do. Its assertion is unchanged. This edit is in a gate
test file; review it.

The cause is a stale test assumption: the victim path also has an RP24 merge row. The only change between
`44afae9e4e` and `94e04faeca` is the body of this test (the added call and its comment on the victim line). The 15
nodes that passed on `44afae9e4e` keep their result and were not run again; only the corrected node was run on
`94e04faeca`. The gate is therefore not 16 passed on one commit.

With these two runs, each of the 16 nodes of the row-head freshness gate that REPIN_23 left open has passed on the
rows of both re-pins.

## Superseded results

Runs on `1ad9c231d1`, before the merge of `f530dfec71`, are not evidence: rp24-replay (8 failed, 497 passed, the
register quote above), rp24-tx1 315 passed, rp24-tx2 285 passed, rp24-tx3 143 passed, and rp24-cx1, which was
still running when the merge changed the tree. rp24-mpins (69 passed, 2 failed: the measurement revision was not yet
set) ran on the uncommitted merge.

## Not run

CI, Docker and live services. Of the witnesses of the rows, only the files named in the runs above were run.

## Publication condition

The row heads `77b64f08dc`, `2d5d84ef2d` and the earlier ones named in `REPIN_23.md` must stay reachable from
`development` after publication: merge by merge commit, not squash.
