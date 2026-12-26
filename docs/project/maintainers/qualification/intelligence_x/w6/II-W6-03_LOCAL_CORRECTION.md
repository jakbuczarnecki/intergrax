# II-W6-03 Local work correction (phase A)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (block `IIS-W6-03`).

Status: implementation candidate. Tests are written, not run. No qualification, no acceptance claim.

## Behaviour in code

- A local retry repeats the same agent inside the same child execution (`RetryEngine.execute_with_retry`, `runtime/nexus/retry/retry_engine.py`). Task, Run, Attempt and Execution ids are not minted again. The `RetryRecord` (attempt, agent, reason) is the local retry metadata.
- Before each local retry `RetryEngine.decide` asks `select_execution_recovery` (IIS-W6-02). Only `RecoveryStrategy.RETRY` repeats the step. An identical failure (summary, errors, validation errors), a cancelled task, an exhausted budget or an open external effect stops it.
- The open-effect rule is the IIS-W4-06 one (`GraphExecutor._effect_unsettled`): a reported tool not declared free of side effects, or an uncertain compensation job. Such a step is not run again. Nothing here reconciles it; reconciliation stays with its owner.
- The engine never chooses another agent. An exchange is made only by `GraphExecutor._substitute_role` after the child ended, with its bounds. It is now also listed in the node's retry records (`reason="role_replacement"`). It is a role exchange in a new child execution, not a local retry.
- Only the failed node is corrected. Independent nodes are not run again, and the output of a failed step is not published as an artifact.
- No change in `runtime/execution/retry/service.py`: the existing entry point was sufficient.

## Policy reading

- A resilience policy answering `retry_alternate` gives no in-step retry; only `retry` does.
- `retry_alternate_agent=False` still disables the in-step retry, as before.
- `max_retries=0` now also forbids the role exchange of a failed node (a change to the IIS-W4-06 behaviour; an unavailable agent is still replaced before it runs).

## Conflicts and limits

- `tests/integration/runtime/test_graph_executor_handoff_retry.py::test_graph_executor_retries_with_alternate_agent` expects an immediate exchange although its validation fails `agent_a` only once. With this change `agent_a` is retried and succeeds, so the expectation no longer holds. Found by reading; the file is outside the write scope and was not edited.
- `tests/acceptance/agent_os/test_agent_os_scenarios.py::test_acceptance_06_retry_flow` should still recover through the role exchange. Read only, not run.
- `graph_trace_callbacks` prints `-> None` for a same-agent retry (file outside the write scope).
- `RetryEngine._find_alternate_agent` and `RetryDecision.alternate_agent_id` are no longer used by the retry loop; posture tests still call the method, so it stays.
- Changed operations are admitted by the existing per-call governance path; this item adds no admission of its own.

## Checks run

`ruff check`, `ruff format --check` and `py_compile` on the changed Python files. No tests.
