# ECS-S2-01 re-pin RP14 - combined tree after ARCH-FREEZE PR 2361

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner or classifier source changed.
The ARCH-FREEZE head `73273e431642bea69f8cb3e66bd08f33f4447fa1` was merged into `ecs-s5-42-ten3` by `d79cf0743e`
(the merged product commit). The later PR head `e4998e73c2a74f367efc4d0fa06e61dfcd240b6f` (documents and the shim
delta fixture, no product file) was merged afterwards. The files of `arch_freeze_program` and the ARCH-FREEZE decision records equal the PR head.
`intergrax/runtime/execution` equals its `120b41a11f` state.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp14_prod_delta.py`.
Row head: `d79cf0743e02bba61b4200f612a3153a35b2be5d`.

The ledger rows of ARCH-FREEZE (`_afs_w7_05_p353_prod_delta.py`, unchanged) and of RP13 hold the combined content of
every other product path changed since the RP13 head. Three paths were changed on both sides, so no earlier row head
holds their content. The freshness gate does not list merge files and reported none of them; the rows are added so
that a row head contains the combined content.

| Path | Causing commits |
|---|---|
| `applications/local_workspace_application/serving/tenant_authority.py` | `1d22698ff1`, `cf36761df2` |
| `intergrax/runtime/nexus/tools/invoker.py` | `56fc54fb5c`, `cf36761df2` |
| `intergrax/tools/providers/records/handlers.py` | `b3eacb8fcc`, `cf36761df2` |

One test helper changed: `_without_p27_rows_for` in `test_roadmap_replay_x_row_head_freshness.py` also drops RP14 rows
that re-pin a batch path, as it does for RP11 to RP13 rows (no assertion changed).

## COMPAT-X inventory re-pin

Measured with the unchanged scanner on the combined tree. All added ids come from `b3eacb8fcc` (group
`G-b3eacb8fc`). No id was removed except the two line-moved exclusion ids below. The counters equal those of the PR
head's own pins: the two candidates of RP13 are part of the ARCH-FREEZE tree.

| Counter | Before (RP13) | After |
|---|---|---|
| raw candidates | 7642 | 7648 |
| remainder | 7641 | 7647 |
| semantic surfaces | 2134 | 2138 |
| legacy-projected surfaces | 2037 | 2041 |
| exclusions | 5508 | 5510 |
| `compat.shim` | 529 | 533 |
| remainder fingerprint | `51b00914...fb4f` | `5ff0890f...cb00` |
| unclassified | none | none |

Line moves on identical statements in `intergrax/runtime/nexus/tools/invoker.py` (`56fc54fb5c`, combined by
`cf36761df2`): `model_dump` 1453 to 1501, `model_dump_json` 2683 to 2733.

New wire candidates: `document/handlers.py` `model_dump` (line 26) and `vector_store/handlers.py` `model_dump`
(line 37), both under `intergrax/tools/providers/`.

### New shim hits: heuristic hit, not a compatibility shim

All fire `source.contains:adapter`, under `intergrax/tools/providers/`.

| File | Trigger line | What the file does |
|---|---|---|
| `database/handlers.py` | 6: `from intergrax.integrations.relational_store_execution_adapter import RelationalStoreExecutionAdapter` | Database tool handlers that refuse raw SQL on the platform's profile store. |
| `document/handlers.py` | 8: `from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request` | Document tool handlers that confine `source_path` to the wired read allowlist. |
| `graph/handlers.py` | 13: `from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request` | Graph tool handlers that refuse raw Cypher on the graph RAG store and return a tenant's node to its runs only. |
| `records/handlers.py` | 11: `from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request` | Records tool handlers that reach only the run tenant's partitions. |

These four paths, and `rag/run_tenant.py`, are **accepted by the Operator as heuristic false hits, OD-AF-90**
(`run_tenant.py` also OPD-139). The member list in the ECS-S2-01 acceptance text of the specification is not amended
yet and needs its own specification change. A new hit outside these five paths stays PENDING OPERATOR DECISION; there
is none here.

## Restart/resume inventory (trace_x)

PR 2361 added `intergrax/applications/_shared/host_tenant_gate.py`; the closed-world restart/resume gate reported it
as unclassified (3 failed nodes). `_trace_x_p6_restart_resume_classification.py` now lists it as canonical-resume
pass-through. The entry was classified by the implementer and is not independently verified. By reading, the same entry
is missing at the PR head; the gate was not run there.

## Runs

Reported by the implementer. The product test run was made at `a1e90e91b2`; no local Ollama, PostgreSQL or Docker
service was contacted (their addresses were set to a closed port).

| Run | Result | Time |
|---|---|---|
| Product tests of the tenant gates and earlier missing-package files, at `a1e90e91b2` | 139 passed | 237.49 s |
| COMPAT-X group 1, at `61fbc1c0c7` | 150 passed | 1083.29 s |
| COMPAT-X group 2, at `61fbc1c0c7` | 159 passed | 90.19 s |
| COMPAT-X group 3, at `61fbc1c0c7` | 127 passed | 1381.74 s |
| Replay ledger without the freshness file, at `61fbc1c0c7` | 400 passed | 173.97 s |
| Row head freshness file, at `61fbc1c0c7` | 16 passed | 2438.12 s |
| TRACE-X pin files (7), before the inventory entry, at `61fbc1c0c7` | 3 failed, 162 passed | 152.99 s |
| TRACE-X pin files (7), rerun, at `7e76a9691f` | 165 passed | 145.22 s |
| COMPAT-X files reading the files changed by the last merge (10), at `7e76a9691f` | 170 passed | 1041.44 s |
| Replay ledger without the freshness file, rerun, at `7e76a9691f` | 400 passed | 155.39 s |

The whole COMPAT-X group and the freshness file were not repeated at `7e76a9691f`; no product file and no ledger row
changed after `61fbc1c0c7`. The three failures of the first TRACE-X run were the unclassified gate module.

## Known limits

- `tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py` (19 tests) was not run: it
  needs a real PostgreSQL.
- `test_vendor_knowledge_cross_provider_e2e.py` was not rerun; its two tests named in `REPIN_13.md` fail on
  `development` too.
- `rows_missing_for_changed_paths` still lists the two old names of renamed modules in the pending set of the
  freshness test.
- The open items of `REPIN_13.md` were not re-examined.

## Publication condition

The row heads must stay reachable from `development` after publication: merge by merge commit, not squash.
