# ECS-S5-31 part 1: replay 1 (DUP-X)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-31).
- Revision: `cee8531e6b5f5fafca20ce15b47c2d618cd861a4` (HEAD of `ecs-s5-31`, equals `origin/development`; contains PR 1726).
- Environment: original Windows, `uv run`, no xdist, about 15.9 GB free RAM, 2026-12-12T19:01:59Z to 19:03:28Z.

## Command and result

```text
python scripts/hooks/igx_bounded.py run --name ecs-s5-31-dupx --limit 1800 -- uv run pytest
  tests/qualification/dup_x/test_dup_x_mechanical_exit_gates.py
  tests/qualification/dup_x/test_dup_x_parent_closure_mechanical_gates.py
  tests/qualification/dup_x/test_dup_x_closed_world_integrity.py
  -q --durations=5 --junitxml=.tmp/session/ecs-s5-31/dupx_junit3.xml
```

Exit code **0**: 32 passed, 0 failed, 0 errors, 0 skipped; pytest 85.20 s (JUnit 86.07 s, wrapper 88.4 s).
Per file: mechanical_exit_gates 12, parent_closure_mechanical_gates 12, closed_world_integrity 8.

## Repeats and aborted attempts

1. Name `ecs-s5-31`: exit 4 in 9.3 s, 0 tests. Cause: my extra flag `-p no:cacheprovider` made pytest report an unknown
   `cache_dir` option. Harness error, no test result.
2. Same name again: refused by `igx_bounded` (name already ended with a different command), exit 4, 0 tests.
3. Name `ecs-s5-31-dupx`: the run above, the only run with a result.

No goal exists in this session (`igx_goal test-claim` answers "bad goal id"), so the run was not claimed or recorded
through the goal; this file is its record.

## Gate files changed since `a7d83925b3` (the qualified revision)

1. `tests/qualification/dup_x/test_dup_x_mechanical_exit_gates.py`, commit `c6504da3e` (2026-10-29). Two assertions were
   re-pointed to the recorded closed state: `"OD-DUPX-08" in reg and "OPEN" in reg` became `... "APPROVED" in reg`;
   `"READY FOR" in dossier and "NOT CLOSED" in dossier` (plus an `or` assertion) became
   `"CLOSED — INDEPENDENTLY ACCEPTED (SCOPED)" in dossier`. The strings exist at `DUP_X_PARENT_CERTIFICATION_DOSSIER.md`
   line 56 and `DUP_X_OPERATOR_DECISION_REGISTER.md` line 12. Assessment: **re-pointed, not removed, not strengthened**.
   The assertion count fell from 4 to 3 and both new checks are substring presence checks, so they are a weak control of
   independence. This is a reading of the diff; the gate was not changed.
2. `tests/unit/architecture/test_rw_own05_duplicate_mechanisms.py`, added in `83896a79c` (2026-11-17, 134 lines, 5 tests):
   a new guard, a strengthening, outside the `dup_x` directory. **Not run here.**

## What this replay does and does not show

It shows the three DUP-X gate files exit 0 at the revision above. It is not PT-Q05, not the DUP-X CLOSED counter (both
stay with AFS-W6-04) and not a requalification. Carried blocker B2 (962-path window) still applies to DUP-X.

## Open replays (not run, Work 4)

ROADMAP-REPLAY-X and PDC-X are open, to be replayed in ECS-S5-31-RR after ECS-S2-01-RP2 is merged; exact commands are in
`REQUALIFICATION_BINDINGS.md`.

## Binding test

`uv run pytest tests/qualification/enterprise_campaign/s5_31/test_ecs_s5_31_requalification_bindings.py -q`: 3 passed in
0.45 s; rerun after a line-length fix for the linter: 3 passed in 0.42 s (two runs).
