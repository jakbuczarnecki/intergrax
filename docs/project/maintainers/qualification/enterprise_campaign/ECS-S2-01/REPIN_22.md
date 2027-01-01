# ECS-S2-01 re-pin RP22 - the repairs FIXT, FIXU and DSQ

Made by the implementer, not an independent verification and not an acceptance.
No gate assertion, tolerance, known-pending set, window base, comparison logic, scanner, classifier source or
allowlist changed. Branch `ecs-s2-01-rp22`, from `64b4f5b1ecbf58854de4b8a97eebb026d22bad4e`.

## Product change

Since the RP21 row head `af2952782b308222b5a9986695c5335666c2b981`: `dacb889b34` (FIXT), `1ceb19322d` (FIXU) and
`0486a92e06` (DSQ). The later commits of the start revision change tests and documents only. This re-pin changes no
product file.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp22_prod_delta.py`, 17 path-exact rows, one for every path
under `intergrax/`, `agents/` and `applications/` that differs from `af2952782b`, row head
`0486a92e06665fb0d412fd66ad8cdf7e1f06dcc4`. `_without_p27_rows_for` also drops RP22 rows (no assertion changed).

## TRACE-X and COMPAT-X

All 43 TRACE-X files and all 27 COMPAT-X files, each in three parts; results in the runs table below. No pin changed.

## Register

Section `ECS-S5-42-RP22` of `ECS-S5-42/CROSS_CUTTING_REGISTER_RECORD.md`. Total 480 to 491; FIXED 181 to 186;
DISPOSITIONED 155 to 158; OPEN_EC 33 to 36; EXACT_BLOCKED 111 unchanged. `build_cross_cutting_register.py --check`
exits 0.

## Runs

| Name | Files | Revision | Result | Seconds |
|---|---|---|---|---|
| rp22-tx1 | TRACE-X files 1-15 | `6a2e386447` | 315 passed | 261 |
| rp22-tx2 | TRACE-X files 16-29 | `6a2e386447` | 285 passed | 1416 |
| rp22-tx3 | TRACE-X files 30-43 | `6a2e386447` | 143 passed | 88 |
| rp22-cx1 | COMPAT-X files 1-9 | `6a2e386447` | 166 passed | 2047 |
| rp22-cx2 | COMPAT-X files 10-18 | `6a2e386447` | 131 passed | 250 |
| rp22-cx3 | COMPAT-X files 19-27 | `6a2e386447` | 139 passed | 1306 |
| rp22-replay | replay ledger files without the freshness gate, s5_42 register test, s5_27 closure tests | `6a2e386447` | 504 passed | 323 |
| rp22-gate | row-head freshness gate | `30f47fcdb9` | 15 passed, 1 failed | 5637 |
| rp22-gate1 | the one failed test of the gate, rerun once | `30f47fcdb9` | 1 passed | 738 |

The failed test of `rp22-gate` was `test_real_ledger_without_the_rp6_rows_is_red_for_exactly_their_paths`
(line 306 of the test file):

```text
E       AssertionError: ['intergrax/integrations/contracts/document_parser.py']
E         Extra items in the left set:
E         'intergrax/integrations/contracts/document_parser.py'
```

That path has one ledger row, at head `725e71e123`, which is also its latest change; the test removes no row of it,
and a direct call of `head_covers` on the same revision returns `ancestor`. The gate reports a path as stale when its
git calls return a non-zero exit code, so a failed git call during the run is the likely cause; the log does not show
one, so this is an inference. No row, pinned count or test changed before the rerun. The other 15 tests were not
repeated.

## Publication condition

The row heads `af2952782b`, `878edcfddc` (J reuse citations) and `0486a92e06`, and the register input revision
`64b4f5b1ec`, must stay reachable from `development` after publication: merge by merge commit, not squash.
