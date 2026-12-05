# PLAN T-IGX-135-A - AHE W1 audit remediation (ADAS product and tests)

## Scope

Remediate AHE W1 independent audit findings AUD-01..AUD-08 and AUD-10. Write set:
`intergrax/runtime/adaptive/agent_design_search/`, `tests/unit/runtime/adaptive/agent_design_search/`,
`tests/integration/runtime/adaptive/agent_design_search/`, this plan and the ticket.

Design decisions:

- AUD-01: the controller checks `policy.cancelled` after each arm, on static-gate rejection and before sealing;
  the run ends `cancelled` with no SELECT and no sealed bundle; accounting and execution refs are kept.
- AUD-02: the static gate rejects a dispatched baseline merge strategy whose configuration digest differs from the
  validated baseline digest (rule id `baseline_dispatch_mismatch`, visible in the run result, zero dispatch).
- AUD-03: `AgentDesignSearchPolicy.reconcile_execution` registers the execution as a shared participant of the
  root budget pool before consuming.
- AUD-04: `AgentCandidateEvaluator` is built from an `EvalDataset`, an `EvaluatorRegistry` and pinned revisions;
  each arm runs `execute_eval_run`, both runs go to `compare_eval_runs`. Dataset id or digest mismatch with the
  objective is rejected before dispatch (rule id `eval_dataset_mismatch`). Unmeasured values are None. Eval run,
  evaluation and comparison references are real identities and the sealed bundle embeds both runs. The lab
  marker dataset and evaluator live in tests.
- AUD-05: strategy, evaluation and sealing failures end `failed` / ABSTAIN with the exception type name only;
  `CancelledError` propagates.
- AUD-06: selection requires `delta > 0` and `delta >= min_utility_delta`.
- AUD-07: the controller requires an `AdasAdmissionContext(tenant_id, workspace_id)`; it is the authoritative
  scope. Deferral: `ProfileVersionRecord` (outside ADAS) has no workspace, so baseline records stay tenant-scoped.
- AUD-08: type narrowing in tests; pyright passes on the write set.
- AUD-10: the sealed bundle carries `objective_digest` and `dataset_content_digest`; a named witness covers
  "missing mandatory evaluation evidence prevents selection".

Recorded limitation: canonical `EvalScenarioTelemetry` defaults cost, latency and tokens to zero; ADAS does not copy
them into its own evaluation result, and the utility formula receives no cost, latency or HITL penalty.

Implementation variances (fail-closed, recorded during GREEN):

- AUD-01: a cancellation raised during a successful baseline arm is honoured at the next static-gate rejection,
  candidate admission or proposal failure, so the generated candidate id stays in the evidence; no candidate arm is
  dispatched after it.
- AUD-02 and AUD-07: the run detail names the rule id for `scope_mismatch` and `baseline_dispatch_mismatch`; other
  baseline rejection details are unchanged.
- AUD-03 witness: `InMemoryExecutionBudgetLedger` is passed unadapted; the test states its type with `cast` because
  its decision and grant types are declared outside the contracts port (outside the write set).

## Test contract

RED witnesses are committed before the fixes. GREEN:

```powershell
uv run pytest tests/unit/runtime/adaptive/agent_design_search tests/integration/runtime/adaptive/agent_design_search
```

Pyright and ruff pass on the write set; `uv run python -m scripts.governance.igx_gov ticket` passes.

## Out of scope

AUD-09, AUD-11, AUD-12, AUD-13, W1 closure or acceptance, governance or SDD mechanism changes, history rewrite,
code outside the write set.
