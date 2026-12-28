# ECS-S2-01 re-pin RP17 - the two repair batches of ECS-S5-42 (FIXB and FIXC)

DRAFT: results marked `pending` are not in yet.

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner, classifier source or
allowlist changed. Branch `ecs-s2-01-rp17`, from `0af3d3b426`, with `ec-integration` at
`f0c15b6a1f9a334e126415c2bf7896d3067dbbb1` merged in.

## Product change

`4ce53fc64b01ad1cc05a0db0f2002e3d058ee256` (ECS-S5-42-FIXB) and `af3f1ae0d08dc9d59880bc7f724b561c1c697886`
(ECS-S5-42-FIXC). This re-pin changes no product code.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp17_prod_delta.py`, twenty path-exact rows, row head
`af3f1ae0d08dc9d59880bc7f724b561c1c697886`. Two of them are LKW test files last changed by `daa0ea37e8`, whose row
heads were stale after RP16. `_without_p27_rows_for` also drops RP17 rows (no assertion changed).

## COMPAT-X inventory re-pin

Measured with the unchanged scanner, first on the FIXB content and again after the merge. No counter changes (raw
candidates 7649, semantic surfaces 2139, legacy-projected surfaces 2042, exclusions 5510, `compat.shim` 534,
remainder fingerprint `c3197abb...6456`, nothing unclassified, validator returns no violation). Moved lines:

- five wire exclusion ids in `repin_pdc_x_p7_delta.json` (checkpoint store, store, two of the tool invoker,
  checkpoint resume validation);
- the line of `CANONICAL_TASK_CHECKPOINT_SCHEMA_VERSION` in `checkpoint_resume_validation.py`, 45 to 47.

The second batch moved no exclusion id.

## Leftovers of the first batch

The fake governance grant store of `test_agent_governance_grant_lifecycle_h1.py` takes the optional tenant of
`cancel` and `list_due`. The two SK-EXP usage generators write the manifest version instead of a fixed one.

## Runs

Implementer runs, not a `witness=PASS` claim. "Before merge" means on the FIXB content (`c6282fa340` or
`0a550d1503`); "after merge" means on `cb76007b1f` or later.

| Run | When | Result |
|---|---|---|
| `tests/qualification/state_x` | before merge | 747 passed, 6 skipped |
| `tests/qualification/state_x`, rerun (whole-tree raw parser inventory) | after merge | pending |
| TRACE-X, 43 files in three runs | before merge | 277, 237 and 229 passed |
| unit: long_running, nexus/tools, human grant lifecycle, cost providers, cost quota scope kind | before merge | 992 passed, 11 skipped |
| NPSC-5E files and the engine certification | before merge | 156 passed |
| 23 other qualification files naming a changed product file | before merge | 250 passed |
| `plug_03` gates, rerun (they load the changed skills factory) | after merge, `9aacedd6d1` | 14 passed |
| replay freshness file (limit 5400 s reached) | after merge | 15 of 16 passed, no failure; not a finished run |
| the 16th freshness test, run alone | after merge | 1 passed |
| other replay ledger files (six) | `03b4f6ff9b` | 408 passed |
| COMPAT-X, three groups | after merge, `9aacedd6d1` and `2c4f0e4361` (the commits between them change only this record) | 150, 159 and 127 passed |
| `tests/unit/skills` | `2c4f0e4361` | 416 passed |
| `tests/unit/runtime/architecture`, first 187 files | `5d6e699d20` | 928 passed (before the FIXD merge) |
| the same files again | `84c7be4cc2` | 928 passed |
| `tests/unit/runtime/architecture`, next 93 files | `6fbbc39ba2` | 1044 passed, 1 skipped |
| `tests/unit/runtime/architecture`, last 94 files, ten groups | `6fbbc39ba2`, `03b4f6ff9b` (record only between them) | 737 passed, 4 failed (below) |
| `applications/legal_application/tests` | product commit `af3f1ae0d0` | 44 passed, run by the independent check |

The legal application tests were not run here. The source is the independent check of the second batch, item
ECS-S5-42-FIXCV, `ECS-S5-42/INDEPENDENT_CHECK_FIXC.md`; that record is not part of this branch.

Before the freshness run, the gate's own functions were called directly on the committed state: no stale row and no
unrowed path beyond the known sets.

Not rerun after the merge: TRACE-X, NPSC-5E and certification, and the other qualification files, because none of
their files names a file changed by `af3f1ae0d0`; the unit group of the first batch, because the second batch changed
only a comment in `cost_quota.py` among the files it covers.

Deviations: the freshness file has a limit of 5400 s (3400 s stopped it after 13 of 16 tests, 5400 s after 15, so the last test was run alone); TRACE-X was split
into three runs after one run over 22 files reached its limit; runs waited for memory admission.

Skips: PostgreSQL, Redis, an execution budget binding and a baseline worktree were not available.

Not green: pending. Known red before this batch and not run here: three KR-31 nodes under `tests/qualification/pdc_x`
and two EBH-7 F10 nodes.

## The two `dg005` tests

`test_obs_dg005_distributed_topology_qualification.py` unpacks an archive of the repository under its pytest
basetemp. In this worktree both tests failed with `FileNotFoundError` on paths of 264 to 267 characters (long paths
are disabled on this machine). Rerun of the two nodes with `--basetemp=D:/Projekty/intergrax/.tmp/b5`:

- `test_dg005_process_isolated_topology_qualification` passed (its longest path becomes 257 characters).
- `test_dg005_empty_backend_sees_no_writer_evidence` still failed: `FileNotFoundError` on a path of 267 characters
  (`...dg005-empty0\seed\...\execution_records\synthetic_pass.post.json`). Cause not confirmed by a passing run.

The unpacked files named in the errors date from before the repair batches.

## Architecture tests that are not green

The whole second half in one or two runs reached the 3400 s limit; those timed-out runs count as no result.

- `test_npsc5f_final_head_matches_origin_development`: outside a CI candidate run it requires HEAD to equal
  `origin/development`, so it fails on any feature branch. Reasoning from the test code, not a baseline run.
- `test_unit_tests_collect_without_errors`: 19 collection errors, all under
  `tests/unit/platform_proofs/scenarios/verified_product_identification`; the tracebacks in the log report that
  `pyarrow` is not installed. This branch changes nothing under `platform_proofs`.
- the two `dg005` tests (next section).

## Publication condition

The row heads must stay reachable from `development` after publication: merge by merge commit, not squash.
