# ECS-S2-01 re-pin RP23 - the repairs FIXW, FIXX, FIXY, FIXZ, FIXAA and FIXAB

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner, classifier source or
allowlist changed. Branch `ecs-s2-01-rp23`, from `0a7392800f25838009bcfb6a0a377ca5a23fef07`.

## Product change

Since the RP22 row head `0486a92e06665fb0d412fd66ad8cdf7e1f06dcc4`: `6b2060dabb` (FIXW), `befefcb819` (FIXX),
`e58732e398` (FIXZ), `cbf982f5b1` (FIXY), `0fd3deb7a8` (FIXAA) and `4b0c4ff979` (FIXAB). This re-pin changes no
product file.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp23_prod_delta.py`, 35 path-exact rows, one for every path
under `intergrax/`, `agents/` and `applications/` that differs from `0486a92e06`. Two of them are LKW test files and
two are documents. FIXAB does not contain FIXAA, so the one row head is the merge
`0a7392800f25838009bcfb6a0a377ca5a23fef07`, which holds the latest change of every path.
`_without_p27_rows_for` also drops RP23 rows (no assertion changed).

## TRACE-X

All 43 files in three parts. No pin changed.

## COMPAT-X pins moved

Seven tests were red on the row commit `682092222a`. Two changes of the product explain all of them.

| Pin | Change | Reason |
|---|---|---|
| 7 exclusion ids in `repin_pdc_x_p7_delta.json` | line numbers only | `postgresql_task_checkpoint_store.py` 274, 379, 950 to 339, 444, 1015; `scheduler.py` 509, 676 to 542, 709; `nexus/tools/invoker.py` 1505, 2737 to 1515, 2753. Same calls, same ordinals. |
| legacy-projected semantic surfaces, constant and fixture | 2042 to 2043 | FIXX moved `QuotaGovernanceReport` and `TenantFairnessQuotaPlan` to `schema_version` 2.0.0, which adds the legacy identity `schema.literal:2.0.0`. |

Measured against an export of `0486a92e06`: the stable candidate ids, the raw count (7649), the surfaces (2139),
the exclusion count (5510) and the fingerprint did not change. Six more exclusion ids moved by line in
`product_observability_dashboard_routes.py` and `document_store.py`; the fixture does not name them, so nothing was
edited for them. No counter moved because of wording in product code.

The red tests were:

- `test_compat_x_pdc_x_p7_repin_delta.py`: `test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone`
  and `test_the_legacy_projected_pin_matches_the_reconciliation_closure`;
- `test_compat_x_rp4_pin_negatives.py`: `test_the_pinned_exclusions_are_satisfied_by_the_inventory` and the three cases
  of `test_every_rp5_exclusion_is_pinned_and_an_inventory_without_it_does_not_satisfy_the_pin`;
- `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py`:
  `test_cx_r1_r5_closure_mechanical_inventory_and_delta`.

Two COMPAT-X tests were reported red before FIXAB (at `5f0fbc0e4b`). The report did not name them in a record read
here, and no run was made at that revision. All red tests found now are pins moved by these repairs and are settled.

## Register

Not edited here. The cross-cutting register and `MIGRATION_AND_ROLLBACK` are a later task.

## Runs

| Name | Files | Revision | Result | Seconds |
|---|---|---|---|---|
| rp23-tx1 | TRACE-X files 1-15 | `682092222a` | 315 passed | 352 |
| rp23-tx2 | TRACE-X files 16-29 | `682092222a` | 285 passed | 1651 |
| rp23-tx3 | TRACE-X files 30-43 | `682092222a` | 143 passed | 194 |
| rp23-cx1 | COMPAT-X files 1-9 | `682092222a` | 166 passed | 2471 |
| rp23-cx2 | COMPAT-X files 10-18 | `682092222a` | 129 passed, 2 failed (pins above) | 269 |
| rp23-cx3 | COMPAT-X files 19-27 | `682092222a` | 134 passed, 5 failed (pins above) | 2107 |
| rp23-replay | replay ledger files without the freshness gate, s5_42 register test, s5_27 closure tests | `682092222a` | 505 passed | 322 |
| rp23-red | the 7 tests that failed | `e849c8ca0e` | 7 passed | 74 |
| rp23-cxfinal | three part 1 files and COMPAT-X files 10-27 | `e849c8ca0e` | 361 passed | 3000 |

COMPAT-X parts 2 and 3 and the three part 1 files that read the reconciliation module pass on the pins. The
7 tests that were red pass. The other six part 1 files ran on `682092222a`, before the pins.

The row-head freshness gate was NOT run in RP23. It is left to RP24, which re-pins a further product
batch and runs the gate once over the rows of both re-pins.

## Not run

CI, Docker and live services. The tests that are the witnesses of the rows were not run by this re-pin.

## Publication condition

The row heads `0a7392800f` and `0486a92e06` and the earlier row heads named in `REPIN_22.md` must stay reachable
from `development` after publication: merge by merge commit, not squash.
