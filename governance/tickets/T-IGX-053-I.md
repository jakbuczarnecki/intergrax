# T-IGX-053-I — ARCH-FREEZE W5 PT-S06 enforcement stage + ENT prefreeze link

## Owner

AF-CLOSE (D-2, 2026-11-26)

## Scope

WP-12 **PT-S06** (AR-52): boundary gates in CI (Part A, before G2: new `boundary-gates` workflow and contract test) and as required checks (Part B, after PT-S04, human settings). Predecessor edge to `T-IGX-052-A`. Needs `T-IGX-046-H`. Exact write set in plan section 4.

## Plan digest

Plan digest: b400ad91079604c65e738e45d21f9b38c828fe553afda183a6394d078a47e172

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-053-I.md`](plans/PLAN_T-IGX-053-I.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Approved

_(awaiting operator)_

## Test contract

Plan section 6: `uv run pytest tests/unit/governance/test_pt_s06_boundary_gates_workflow.py -p no:cacheprovider` behind the pytest lock; the four green boundary scripts; `igx_gov ticket`.

## Out of scope

Baseline promotion (**052-A**) before empty product diff assertion; product fixes; gate script changes; M3 pin.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
