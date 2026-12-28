# ECS-S2-01 re-pin RP15 - ARCH-FREEZE PR 2361 merged, four SCH2 review findings closed

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner or classifier source changed.
Development commit `7f6de042208e7b643574bd4dbd73933fe78269f2` (PR 2361) was merged into `ecs-s2-01-rp15` (from
`ec-integration` at `c72002a24b`) by `f284dc39c4`. The product commit is `00349f4ae3`.

Commit `00349f4ae3` also carries, besides the product fix and its tests, the first part of the re-pin (ledger module,
COMPAT-X pins and record); `ac98db7051` moves those pins to `00349f4ae3`.

## Review findings of INDEPENDENT_CHECK_SCH2.md (1, 2, 3, 8)

`schedule_resume` of a bound scheduler refuses a padded tenant id; the reconciler docstring states when a lease-expired
ledger action ends `UNCERTAIN`; two tests pin the PostgreSQL predicates of `claim_action` and `resolve_uncertain`; one
trace_x comment is corrected.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp15_prod_delta.py`.
Row head: `00349f4ae3edc0b8f4e5dc045f86f374e779814f`. 16 path-exact rows for the product paths changed since RP14 whose
combined content no earlier row head holds. The rows of ARCH-FREEZE are unchanged, including their status texts.
`intergrax/applications/_shared/host_tenant_gate.py` moved to `intergrax/runtime/task/` and has no net diff against
the window base, so it has no row.

| Path | Causing commits |
|---|---|
| `applications/lab_application/host/factory.py` | `807539b774` |
| `applications/local_workspace_application/model_runtime_proof/stages.py` | `17359de7f8` |
| `applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py` | `4beca3651c` |
| `intergrax/applications/_shared/harness_host_auxiliary_wiring.py` | `4f4247d8df`, `807539b774`, `f284dc39c4` |
| `intergrax/runtime/long_running/paused_row_isolation.py` | `0d44a9b34b` |
| `intergrax/runtime/long_running/persistence_contract.py` | `807539b774` |
| `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py` | `4f4247d8df`, `807539b774` |
| `intergrax/runtime/long_running/scheduled_resume.py` | `4f4247d8df` |
| `intergrax/runtime/long_running/scheduler.py` | `4f4247d8df`, `807539b774`, `00349f4ae3` |
| `intergrax/runtime/long_running/store.py` | `4f4247d8df`, `807539b774` |
| `intergrax/runtime/long_running/uncertain_reconciler.py` | `4f4247d8df`, `807539b774`, `00349f4ae3` |
| `intergrax/runtime/long_running/wiring.py` | `4f4247d8df` |
| `intergrax/runtime/nexus/tools/invoker.py` | `2ff335eab4`, `4f4247d8df`, `f284dc39c4` |
| `intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py` | `6b3aeb7102` |
| `intergrax/runtime/task/host_tenant_gate.py` | `2ff335eab4`, `f284dc39c4` |
| `intergrax/tools/providers/records/handlers.py` | `770a679a04`, `f284dc39c4` |

One test helper changed: `_without_p27_rows_for` in `test_roadmap_replay_x_row_head_freshness.py` also drops RP15 rows
that re-pin a batch path, as it does for RP11 to RP14 rows (no assertion changed).

## COMPAT-X inventory re-pin

Measured with the unchanged scanner on the combined tree. The counters equal the ones `development` pins.

| Counter | Before (RP14) | After |
|---|---|---|
| raw candidates | 7648 | 7649 |
| remainder | 7647 | 7648 |
| semantic surfaces | 2138 | 2139 |
| legacy-projected surfaces | 2041 | 2042 |
| exclusions | 5510 | 5510 |
| `compat.shim` | 533 | 534 |
| remainder fingerprint | `5ff0890f...cb00` | `c3197abb...6456` |
| unclassified | none | none |

Six wire exclusion ids moved by line on identical calls:

| Module | Call | Line before | Line after |
|---|---|---|---|
| `postgresql_task_checkpoint_store.py` | `model_validate` | 896 | 907 |
| `long_running/scheduler.py` | `model_validate` | 480 | 509 |
| `long_running/scheduler.py` | `model_validate` | 647 | 676 |
| `long_running/store.py` | `model_validate` | 982 | 993 |
| `nexus/tools/invoker.py` | `model_dump` | 1418 | 1499 |
| `nexus/tools/invoker.py` | `model_dump_json` | 2616 | 2731 |

### New shim hit: heuristic hit, not a compatibility shim

`intergrax/applications/_shared/host_tenant_refusal.py` (`2ff335eab4`), `source.contains:adapter`, on the import of
`ExecutionAdapter`. **Accepted by the Operator by name, OD-AF-93.** It is added to the campaign record
`COMPAT_EXACT_DELTA.json` and to the reviewed members of the negative-control test. The member list in the ECS-S2-01
acceptance text of the specification is not amended yet and needs its own specification change.
`intergrax/integrations/contracts/document_parser.py` stays pending. There is no other new hit.

**Correction 2026-12-28:** `document_parser.py` is not pending. It is accepted by OD-AF-64 point 10, ratified by the
Operator in OD-AF-67. The later "pending" notes in ARCH-FREEZE records are stale and belong to ARCH-FREEZE.

## TRACE-X

The pins did not move. The restart/resume inventory names the gate at its new path `intergrax/runtime/task/`
(class `A_CANONICAL_RESUME`, by the directory prefix) and no longer names the old path.

## Runs

Reported by the implementer, on the tree of `ac98db7051`. No PostgreSQL, Redis or Docker service was available.

| Run | Result | Time |
|---|---|---|
| Targeted unit and application tests (`rp15-a`) | 1120 passed, 11 skipped | 447.93 s |
| COMPAT-X group 1 | 150 passed | 957.74 s |
| COMPAT-X group 2 | 159 passed | 65.24 s |
| COMPAT-X group 3 | 127 passed | 1013.61 s |
| TRACE-X pin files (7) | 165 passed | 132.80 s |
| Final recovery plane and enterprise engine guards | 30 passed | 203.14 s |
| Replay ledger group and row head freshness file, one run | 424 passed | 2355.00 s |

The 11 skips: ten need PostgreSQL, one needs the OpenCV runtime.

## Known limits

- The PostgreSQL store predicates are proven with a recording store, not against a server.
- `test_vendor_knowledge_cross_provider_e2e.py` was not rerun; its two tests named in `REPIN_13.md` are known red.
- The pdc_x qualification group, which holds the three known KR-31 nodes, was not run.
- No full test tier and no full CI run.
- The open findings 4, 5, 6, 7, 9 and 10 of `INDEPENDENT_CHECK_SCH2.md` stay as recorded there.

## Publication condition

The row heads must stay reachable from `development` after publication: merge by merge commit, not squash.
