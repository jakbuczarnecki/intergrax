# PLAN T-IGX-107-A — Nexus test fixtures against current fail-closed contracts

## 0. Basis

- Batch W1-B01 of the AHE roadmap execution plan, Operator launch gate LG-01 (2026-12-04): each owning domain opens its own ticket and fixes its listed nodes of the failing 61-module inventory, without waiver or test weakening.
- Pin: `7f562afd304b8039213730eada63a9cb2611c857`.
- All causes are stale test fixtures. No product change.

## 1. Causes and fixes

| Nodes | Cause | Fix (test only) |
|-------|-------|-----------------|
| `test_wall_time_budget_aborts_before_next_planner_round` | Wall-time budget now requires the canonical execution deadline projection (`intergrax/runtime/nexus/budget/budget_ticks.py`) | Bind an expired `ExecutionDeadlineProjection` scope and reset it afterwards |
| `test_execute_scenario_task_reaches_graph_executor_with_execution_id` | `ScenarioRuntimeComposition.orchestration` no longer exists, and only orchestration capabilities route to the graph executor | Spy on `GraphExecutor.execute` at class level; request the orchestration capability `echo.pipeline`, mounted next to `echo.basic` |
| `test_p0c6_terminal_outcome_convergence.py` (6 nodes) | `NexusLoop._finish_task` requires `runtime_event_metric_scope` | Open a real metric scope on the loop event bus and close it |

All existing assertions stay unchanged. The scenario test changes its requested capability: `echo.basic` now routes to the agent engine directly, so it cannot prove that the execution id reaches the graph executor.

### Pre-existing lint and format debt

The pre-commit gate runs `ruff check` and `ruff format --check` on staged files. The findings below already exist at pin `7f562afd3`; they are fixed mechanically (`ruff check --fix`, `ruff format`) in files of this write set only, with no suppression, configuration or assertion change.

| File | `ruff check` findings at pin | Formatted at pin |
|------|------------------------------|------------------|
| `tests/integration/runtime/test_tool_loop_integration.py` | 5 (E501 1, F401 2, I001 1, UP017 1) | no |

## 2. Write set

- `tests/integration/runtime/test_tool_loop_integration.py`
- `tests/unit/runtime/nexus/test_handle_task_execution_identity.py`
- `tests/unit/runtime/execution/test_p0c6_terminal_outcome_convergence.py`
- `governance/tickets/T-IGX-107-A.md`
- `governance/tickets/plans/PLAN_T-IGX-107-A.md`

## 3. Test contract

- The three test files above in full, plus `tests/unit/runtime/nexus/budget/`.
- Ruff check and format clean on the touched test files; no pyright finding added compared with the pin.
- `uv run python -m scripts.governance.igx_gov ticket`.

## 4. Out of scope

Any change under `intergrax/`, `agents/` or `applications/`; skip, xfail, deselection or deletion of tests; pre-existing type findings, and lint or format debt outside the write set.
