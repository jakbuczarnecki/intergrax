# T-IGX-121-A - ROADMAP-REPLAY-X production delta disposition after EC03 (EC R10, R12)

## Scope

Residual of T-IGX-098-B: disposition the production paths changed since the DUP-X pin so that the REPLAY-X
mechanical gates pass. Ticket id allocated by the Enterprise Campaign orchestrator. The ticket grants no write
authority before its plan is approved.

## Plan digest

Plan digest: c4f0b2d2d3d9dca12c20ac787c4920b31042f8e85a28cf28e84dff7dd3f5b8dc

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-121-A.md`](plans/PLAN_T-IGX-121-A.md).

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

## Out of scope

Production code changes; DUP-X re-pin; prefix or wildcard scoping; classifier changes.

## Approved

Not recorded. Awaiting signature of the plan digest above.

## Lifecycle state

draft
