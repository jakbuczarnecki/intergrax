# PLAN T-IGX-135-A - AHE W1 audit remediation (ADAS product and tests)

## Scope

Remediate AHE W1 independent audit findings AUD-01..AUD-08 and AUD-10. Write set:
`intergrax/runtime/adaptive/agent_design_search/`, `tests/unit/runtime/adaptive/agent_design_search/`,
`tests/integration/runtime/adaptive/agent_design_search/`, `intergrax/contracts/evaluation_contracts.py`
(minimal telemetry change), this plan and the ticket.

Design decisions:

- AUD-01: the controller checks `policy.cancelled` after each arm, on static-gate rejection and before sealing;
  a cancellation during a successful baseline arm ends the run before proposal and before any snapshot. The run ends
  `cancelled` with no SELECT and no sealed bundle; accounting and execution refs are kept. An accounting failure
  takes precedence.
- AUD-02: the static gate rejects a dispatched baseline merge strategy whose configuration digest differs from the
  validated baseline digest (rule id `baseline_dispatch_mismatch`, visible in the run result, zero dispatch).
- AUD-03: `AgentDesignSearchPolicy.reconcile_execution` registers the execution as a shared participant of the
  root budget pool before consuming.
- AUD-04: `AgentCandidateEvaluator` is built from an `EvalDataset`, an `EvaluatorRegistry` and pinned revisions;
  each arm runs `execute_eval_run`, both runs go to `compare_eval_runs`. Dataset id or digest mismatch with the
  objective is rejected before dispatch (rule id `eval_dataset_mismatch`). Eval run, evaluation and comparison
  references are real identities. The lab marker dataset and evaluator live in tests.
- AUD-04 telemetry: cost, latency and tokens of `EvalSubjectOutput` and `EvalScenarioTelemetry` are optional (the
  zero default is kept for other consumers); `EvalRunMetrics.total_cost` is optional and every aggregate over an
  unknown value is unknown. ADAS records them as None, never as measured zero.
- AUD-04 mandatory evidence for a passed verdict: quality, utility, golden, negative and adversarial pass rates,
  total tokens, execution, evaluation, baseline execution, eval run and comparison references. An uncovered category,
  an unobserved scenario or unmeasured tokens block selection. Normalized cost and latency are not measured per arm,
  are recorded as None, are not mandatory and add no utility penalty.
- AUD-04 sealed binding: a sealed bundle carrying any evaluation result embeds objective digest, dataset digest,
  the evaluation dataset, both eval runs and both results. A retention without any evaluated candidate binds the
  baseline result and run only, with the comparison of the baseline run with itself. The validator checks dataset
  digest and scenario coverage, recomputes the references and derives verdict, rates, utility and failure reasons
  from the embedded runs with the same function the evaluator uses.
- AUD-05: strategy, snapshot append, static-gate stage, evaluation and sealing failures end `failed` / ABSTAIN with
  the exception type name only; `CancelledError` propagates.
- AUD-06: selection requires `delta > 0` and `delta >= min_utility_delta`.
- AUD-07: the controller requires an `AdasAdmissionContext(tenant_id, workspace_id)`; it is the authoritative
  scope. Deferral: `ProfileVersionRecord` (outside ADAS) has no workspace, so baseline records stay tenant-scoped.
- AUD-08: type narrowing in tests; pyright passes on the write set.
- AUD-10: the sealed bundle carries `objective_digest` and `dataset_content_digest`; a named witness covers
  "missing mandatory evaluation evidence prevents selection".

## Scenario binding decision

Architecture `docs/project/architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`:

- 5.25: at most one proposed candidate and at most two root task executions, with explicit bounded child work inside
  each root execution; `AggregateResourceLimits` requires exactly two root executions.
- 5.27: isolated experiment state and equivalent task inputs; do not repeat task execution merely to construct
  `EvalRun`; bind each captured outcome to its exact scenario and execution identity; missing mandatory evidence
  cannot accept a candidate.
- 5.29: execute baseline once, execute candidate once.

Executing every distinct scenario input as its own admitted execution contradicts 5.25, 5.29 and the two-root
contract. Decision: W1 binds exactly one task input. Every scenario input payload must equal
`{"task_input": <dispatched task input>}`; otherwise the run fails with zero dispatch (rule id
`eval_scenario_input_unbound`). The scenarios then differ only in their expectations over that one bound outcome.

Not delivered: per-scenario execution of distinct inputs. It needs either an amendment of 5.25 / 5.29 and the W1
resource contract, or per-scenario child work inside one root execution per arm (new port contract and harness
support).

## Residuals

- The objective is not persisted in the bundle, so `objective_digest` cannot be re-verified from the bundle.
- `total_tokens` is not derivable from the embedded runs; it is bounded only by the aggregate cost report check.
- Output texts are not embedded, so rule outcomes cannot be recomputed from output digests.

## Implementation variances (recorded during GREEN)

- AUD-02 and AUD-07: the run detail names the rule id for `scope_mismatch` and `baseline_dispatch_mismatch`; other
  baseline rejection details are unchanged.
- AUD-03 witness: `InMemoryExecutionBudgetLedger` is passed unadapted; the test states its type with `cast` because
  its decision and grant types are declared outside the contracts port (outside the write set).
- Tests follow the tightened contracts: after a cancelled baseline no candidate id is generated; evaluator selection
  tests measure candidate tokens and a witness covers unmeasured tokens ending in ABSTAIN; the lab dataset covers
  negative and adversarial scenarios and one bound task input; archive and contract fixtures with hand-written
  evaluation values now use real eval runs, so expected failure reasons are the real rule reasons.

## Test contract

RED witnesses are committed before the fixes. GREEN:

```powershell
uv run pytest tests/unit/runtime/adaptive/agent_design_search tests/integration/runtime/adaptive/agent_design_search
```

Consumers of the changed evaluation contract:

```powershell
uv run pytest tests/qualification/pdc_x/d5 tests/qualification/pdc_x/d5_repair tests/qualification/pdc_x/xd/test_xd_08_evaluation.py tests/unit/runtime/token_optimization/proofs tests/unit/runtime/self_healing/test_strategy_quality_evaluation_r5_2.py tests/unit/architecture/test_rw_gates_eval_digest_denied.py
```

Pyright and ruff pass on the changed files; `uv run python -m scripts.governance.igx_gov ticket` passes once the
approval is recorded.

## Out of scope

AUD-09, AUD-11, AUD-12, AUD-13, W1 closure or acceptance, per-scenario execution of distinct inputs, governance or
SDD mechanism changes, history rewrite, code outside the write set.
