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

