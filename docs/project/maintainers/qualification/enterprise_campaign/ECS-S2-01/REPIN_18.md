# ECS-S2-01 re-pin RP18 - the repair batches FIXE to FIXJ of ECS-S5-42

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner, classifier source or
allowlist changed. Branch `ecs-s2-01-rp18`, from `6ded693bc28e93a5d9865baa1af6e6ed0edbd1da`.

## Product change

Since the RP17 row head `7a842b01db769a8dc3bbdbb6932a17d426b51bda`: `00a005f899` (legal LLM selection, extras),
`c0974cee95` (tenant-bound document store worker, extras), `acfa19f27d` and `0ba068ebe0` (LKW host worker and startup
recovery stay inside the host tenant), `59c9700b83` and `be2022a332` (document store queue on DynamoDB, conditional
writes, tenant refusal at enqueue) and `fa1087beec4d9fc53c3cf33bf36ee1c9720795cf` (file watcher tenant refusal,
retention sweep tenant ids). This re-pin changes no product code.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp18_prod_delta.py`, thirty-four path-exact rows, one for
every path under `intergrax/`, `agents/` and `applications/` that differs from `7a842b01db`, row head
`fa1087beec4d9fc53c3cf33bf36ee1c9720795cf`. `_without_p27_rows_for` also drops RP18 rows (no assertion changed).

## COMPAT-X inventory re-pin

Measured with the unchanged scanner. No counter changes: raw candidates 7649, remainder 7648, exclusions 5510,
semantic surfaces 2139, legacy-projected surfaces 2042, `compat.shim` 534, remainder fingerprint
`c3197abb...6456`, nothing unclassified. No candidate is new or removed by count and no fixture was edited.
`checkpoint_resume_validation.py` did not change, so its pin in the persisted schema reconciliation stands.

## Register

`ECS-S5-42`: row FIXGH-G1 keeps only the repaired part; new OPEN_EC rows FIXJ-J1 (waits for the Operator) and
FIXJ-J3; the wrong sentence about the proof routes is corrected (J2); FIXF-NO-EXTRA stays open. This file is listed
under `read_no_row`.

## A wording to correct

`platform-proofs-vpi-dataset` is a dependency group (`[dependency-groups]`) of the root `pyproject.toml`, not an
optional extra. Wording that calls it an "optional extra" is wrong. `REPIN_17.md` carried that wording; ECS-S5-42-FIXK
corrected it there on 2026-12-30, changing no other statement of that record.

## Runs

Implementer runs, not a `witness=PASS` claim. Windows, `.venv` interpreter of the worktree, no xdist, every test run
through `python scripts/hooks/igx_bounded.py run --name <name> --limit <seconds> -- <venv python> -m pytest <files> -q`.

Revision `A` is `6ded693bc2` with the RP18 edits not yet committed; `B` is `7217e3fb8d`, the commit of those edits.
The product tree is the same in both.

| Name | Files | Revision | Result | Seconds |
|---|---|---|---|---|
| `rp18-statex` | `tests/qualification/state_x` | `A` | 747 passed, 6 skipped | 650 |
| `rp18-tracex1` | `tests/qualification/trace_x/test_*.py`, 1 to 15 of 43 in `ls` order | `A` | 315 passed | 319 |
| `rp18-tracex2` | the same, 16 to 29 | `A` | 285 passed | 1421 |
| `rp18-tracex3` | the same, 30 to 43 | `A` | 143 passed | 177 |
| `rp18-compat1` | `tests/qualification/compat_x/test_*.py`, 1 to 9 of 27 in `ls` order | `A` | 166 passed | 1995 |
| `rp18-compat2` | the same, 10 to 18 | `A` | 131 passed | 235 |
| `rp18-compat3` | the same, 19 to 27 | `A` | 139 passed | 1250 |
| `rp18-replay` | the six other replay ledger files and `enterprise_campaign/s5_32/test_ecs_s5_42_register.py` | `B` | 427 passed | 322 |
| `rp18-freshness` | `test_roadmap_replay_x_row_head_freshness.py`, limit 9000 | `B` | 16 passed | 3622 |

`build_cross_cutting_register.py --check` reports the register current. A first `rp18-statex` start with
`-p no:cacheprovider` collected nothing (`Unknown config option: cache_dir`) and was repeated without that option.

Skips in `state_x`: services such as Redis were not available. No TRACE-X pin moved.

Not rerun: the unit, application and architecture tests, including the test files the RP18 rows name as witnesses;
the runs of the repair batches and their independent checks are recorded under `ECS-S5-42`. The four architecture
tests and the other nodes that `REPIN_17.md` lists as not green were not run.

## Publication condition

The row heads must stay reachable from `development` after publication: merge by merge commit, not squash.
