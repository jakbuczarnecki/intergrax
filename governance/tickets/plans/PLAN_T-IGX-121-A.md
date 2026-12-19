# PLAN T-IGX-121-A - ROADMAP-REPLAY-X production delta disposition after EC03

## Goal

The REPLAY-X mechanical gates are green on `development`: every production path changed since the DUP-X pin
`a7d83925b375b5f08eb0f175ced2c17fa026bba9` has an exact-path disposition backed by a passing witness (EC
requirements R10 and R12; decisions D-S5-1, D-S5-2, D-S5-3).

## Starting state (static measurement, 2026-12-04, a447ac0c0)

About 187 unscoped paths (180 `intergrax/`, 5 `applications/`, 2 `agents/`), including the 5 EC03 RED residuals.
Latest-commit ticket of the unscoped paths: T-IGX-051-G 158, 078-C 8, 093-D 6, 097-B 5, 093-A 4, 098-C 2,
076-A 2, 083-A 1, 043-A 1. The exact list is regenerated from the gate code on the frozen head.

## Steps

1. Freeze a head after the Enterprise Campaign production streams have merged.
2. Regenerate the unscoped list with the gate functions; store it as evidence under `.tmp/session/ec-s5/`.
3. Split into batches by originating ticket. A batch is marked annotation-only only if the AST of every path,
   with annotations removed, equals the AST of its previous qualified revision, or the difference is shown to be
   annotation-equivalent; otherwise it is a behavioural batch.
4. Run one witness command per batch on the frozen head. Only a passing witness produces accepted rows. A failing
   or missing witness leaves the paths unscoped and is reported with its owner.
5. Add the accepted rows with the frozen head as qualification head; add negative controls (unlisted path, wrong
   head, non-PASS witness are all rejected).
6. Refresh the closure counter statement in the ECAP audit report and the drift log only if they differ from the
   mechanical result.

## Rules

- Exact paths only: no prefix or wildcard scoping, no DUP-X re-pin, no classifier weakening.
- No production code change under this ticket. RED residuals are fixed by their owner tickets.
- The gates are reported green only when they pass.

## Write set

```text
tests/qualification/roadmap_replay_x/_ec_replay_prod_delta.py
tests/qualification/roadmap_replay_x/_prod_delta_disposition.py
tests/qualification/roadmap_replay_x/test_ec_replay_prod_delta_disposition.py
docs/project/maintainers/qualification/ROADMAP_REPLAY_X_ECAP_CURRENT_HEAD_AUDIT_REPORT.md
docs/project/maintainers/qualification/ROADMAP_REPLAY_X_PROD_QUAL_DRIFT_LOG.md
governance/tickets/plans/PLAN_T-IGX-121-A.md
governance/tickets/T-IGX-121-A.md
```

## Test contract

```text
uv run pytest tests/qualification/roadmap_replay_x/test_ec_replay_prod_delta_disposition.py tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q
```

Plus one witness command per batch, recorded in the ticket evidence.
