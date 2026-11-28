# T-IGX-093-D — AHE ACC-01 complete ADAS LAB adaptive loop

## Scope

Batch **AHE-ACC-01-COMPLETE-LAB**: implement bounded ADAS runtime modules (static gate, search policy, strategies, experiment bridge, candidate evaluator, search controller), unit and integration qualification witnesses, and two historical adaptive event test fixture corrections on integration candidate starting at `e8fac6e593792fcedd7900c070703c34e6100c4e`, integration branch `integrate/ahe-w1-b01-cross-01`, PR **#815**, target `development`.

Canonical plan: [`plans/PLAN_T-IGX-093-D.md`](plans/PLAN_T-IGX-093-D.md).

Conditional on explicit **OD-AHE-08**, canonical roadmap authorization amendment, registered plan approval, authorized integration-branch publication, and architect-pinned adjacent regression commands. Implementation does not begin before those conditions hold.

## Plan digest

Plan digest: 2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c

## Test contract

**Preparation (this batch):**

- `uv run --no-sync python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-093-D.md`
- `uv run --no-sync python -m scripts.governance.igx_gov ticket`

**Implementation (after Operator approval, OD-AHE-08, roadmap amendment and integration authorization):**

- `uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/`
- `uv run --no-sync pytest -q tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py`
- Adjacent adaptive regression: `uv run --no-sync pytest -q tests/unit/runtime/adaptive/ --ignore=tests/unit/runtime/adaptive/agent_design_search/`
- Architect-selected experiment, evaluation and execution-budget test families
- `uv run --no-sync ruff check` on touched ADAS product and test paths
- `uv run --no-sync pyright intergrax/runtime/adaptive/agent_design_search/`
- `uv run --no-sync python -m compileall -q intergrax/runtime/adaptive/agent_design_search/`
- `uv run --no-sync python -m scripts.governance.igx_gov ticket`

## Out of scope

B01 contract, export, archive, manifest or impact-map changes; new execution engine or budget authority; production activation or promotion; merge to `development` without authorized integration procedure; W1 closure; bypass of branch protection, independent certification or mandatory CI; fabrication of `Approved:` or OD-AHE-08; full local Enterprise FAST.

## Lifecycle state

plan_pending