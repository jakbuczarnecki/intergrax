# T-IGX-232-A | AHE W5 aggregate limits, early stopping and resource economics (AHE-W5-01..05)

Mandate: governance/mandates/M-004.yaml
Implementer session: local_e36c3f26-f78c-49af-9ffd-0d5c84054d75

## Scope

- W5-01: hard aggregate execution, token, cost and time limits read through the consumed `AdasAggregateAccountingPort`; fail closed on missing, failing, unknown, stale or foreign-scope accounting. No own budget authority.
- W5-02: expected-value test for one further experiment inside the authorized budget.
- W5-03: deterministic early stop (safety, budget, accounting, objective reached, invalid candidates, insufficient expected improvement).
- W5-04: advisory model/tool recommendation within admitted capabilities.
- W5-05: cost per verified successful task.
- Opt-in hooks in `search_policy.py` and `search_controller.py`; without them W1 behaviour is unchanged. No multi-candidate search, composition or model-provider calls.

## Test contract

Positive and negative unit tests per capability and per hook; adjacent regression of adaptive runtime, execution budget, ExperimentSession and Evaluation families.

## Residual gaps (owner side, not closed here)

- No durable canonical aggregate accounting across a search exists; the port is consumed and has no production implementation.
- The execution budget ledger has no monetary dimension: the cost cap acts at admission, so one execution can overshoot it and the next admission is refused.
- The port is read-only: no atomic reservation across concurrent searches of one scope.
- Wall time is passed in the admitted `RunBudget`; enforcement stays with the Execution owner.
- No further-experiment loop exists (W2 gated); W5 is not accepted or qualified by this ticket and no ADAS obligation is closed.

## Write set

- `governance/tickets/T-IGX-232-A.md`
- `intergrax/runtime/adaptive/agent_design_search/experiment_budget.py`
- `intergrax/runtime/adaptive/agent_design_search/adaptive_stopping.py`
- `intergrax/runtime/adaptive/agent_design_search/resource_economics.py`
- `intergrax/runtime/adaptive/agent_design_search/search_policy.py`
- `intergrax/runtime/adaptive/agent_design_search/search_controller.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_w5_experiment_budget.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_w5_stopping_and_economics.py`

## Lifecycle state

quality_gate

## Checkpoint

- Adaptive (unit + integration), execution and Nexus budget, budget architecture gates, experiments: 809 passed, 3 failed; the 3 fail identically with the hooks reverted to base:
  `test_nexus_loop_emits_adaptive_outcome_signal_on_completion`, `test_child_execution_runner_does_not_inspect_run_budget_fields_directly`, `test_llm_adapter_usage_log_delegates_to_consumption`.
- `tests/unit/eval`, `tests/integration/eval`: 9 passed. Ruff check and format: clean.
- Tenant isolation: a guard bound to another tenant, workspace or accepted scope refuses without reading accounting.

## Review

Pending: independent review by the orchestrator session.

Review: PASS @ f0464615d8d3c79f7add92281ba5b0119c8c457a
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
Reviewed PR: #1064 merged as 58b676dedaf5e2d52247d6d0d4f80926e9aeb2b8
