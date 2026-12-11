# ECS-S1-15 Runtime-context governance regressions (V-RUN)

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md

Revision: `11896252cd69588ea0794862afa6acc838749939` (origin/development, ECS-S1-10 #1530). Worktree clean; no product files changed.

Each test ran as a separate real process (`uv run pytest <nodeid>`, no `-n`).

| # | Test | Owner | Command | Exit | Result |
|---|------|-------|---------|------|--------|
| 1 | tests/unit/runtime/governance/test_runtime_context_governance.py::test_runtime_context_requires_governance_in_production_mode | EC | `uv run pytest <nodeid>` | 0 | 1 passed |
| 2 | tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py::test_gov_x2_r3_03_uaep_propagates_request_tenant | EC | `uv run pytest <nodeid>` | 0 | 1 passed |
| 3 | tests/unit/agents/test_reference_harness_strict.py::test_strict_harness_builds_production_context_with_governance | ARCH-FREEZE (EC verifies) | `uv run pytest <nodeid>` | 0 | 1 passed |
| 4 | tests/unit/agents/test_reference_harness_strict.py::test_strict_harness_without_trace_db_raises_on_context_build | ARCH-FREEZE (EC verifies) | `uv run pytest <nodeid>` | 0 | 1 passed |

## Blockers

None.
