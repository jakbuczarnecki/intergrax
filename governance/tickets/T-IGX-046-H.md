# T-IGX-046-H — PT-G01 G2-only: registry bypass maintenance gate AST (EC-02/P1)

## Scope

ARCH-FREEZE slice of PT-G01 (OD-EC02-P1): AST enforcement of DP-14 in `scripts/maintenance/check_agent_registry_bypass.py` (finding EQOA-A4-004). The rewrite is on `development` (`f364202f0`, `d80ed0875`) without a recorded approval; the remaining work is the non-UTF-8 fail-closed finding (plan sections 1 and 3). Target branch: `development`. Sensitivity: NONPRODUCT.

Write set (post-`plan_approved`):

```text
scripts/maintenance/check_agent_registry_bypass.py
tests/unit/maintenance/test_check_agent_registry_bypass_ast.py
governance/tickets/T-IGX-046-H.md
```

## Plan digest

Plan digest: 275341a9e41feab5f2363d92d59e454e88bf2b4935da90d38a1377e3fe69fbce

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-046-H.md`](plans/PLAN_T-IGX-046-H.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 6: one pytest command (AST tests plus WA-13/WA-17) behind the pytest lock, the two maintenance scripts, `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Product paths, `check_intergrax_no_applications_imports.py`, `.github/`, `pyproject.toml`, `uv.lock`, FRZ and roadmap, other PT-G01 gates.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
