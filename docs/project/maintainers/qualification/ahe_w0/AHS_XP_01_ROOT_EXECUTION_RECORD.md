# AHS-XP-01: Execution-owned root execution composition (delivery and red-test disposition)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-XP-01; contracts C-XP, C-PROD; evidence V-XP, V-PROD).

Owner acceptance of the dependency (row 1): `AHS_W0_02_DECISION_RECORD.md`. The conditional acceptance of the port, bound to the merge commit of PR #1882, is recorded in the section "Owner acceptance" below. The per-scenario root execution design is covered by [`AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md`](../ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md) (remaining item 3).

## Delivered

| Item | Path | Owner |
|---|---|---|
| Root execution port (`CanonicalRootExecutionPort`, identity, admission, sandbox requirement, per-run budget) | `intergrax/runtime/task/root_execution_port.py` | Execution |
| ADAS adapter and production bridge (`CanonicalAdasRootExecutionAdapter`, `build_production_experiment_bridge`) | `intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py` | ADAS (consumer) |
| Witness tests | `tests/unit/runtime/task/test_root_execution_port.py`, `tests/integration/runtime/adaptive/agent_design_search/test_default_production_composition.py` | both |

- The port runs through `UnifiedTaskRunner.run_task`; no second engine. The runner is built per run from the admitted `RunBudget` (`runner_factory`).
- Identity binding: `run_id = "run_" + sha256(configuration_digest ":" nonce)[:32]`. `RootExecutionIdentity.binding_holds()` recomputes it. The digest is also written to task metadata, but the binding does not depend on metadata.
- Refused admission: no dispatch, no execution reference, nothing to reconcile. Sandbox failure (`RootExecutionSandboxError`, or a completed run without sandbox evidence) and any runner exception: arm failed, references `task:` and `run:` kept, only the exception type recorded.
- ADAS production path: `AgentDesignSearchController` and `W2DesignSearchController` take `production_execution=AdasProductionExecution(port, agent_id, user_id)` (the default path, built into the adapter bridge by `resolve_experiment_bridge`). `experiment_bridge=` stays as the test seam; passing neither fails closed (`ValueError`), passing both is refused. `AdasProductionExecution` and the adapter refuse any port that the owner-side registry does not hold as a production port (not a class check).

## Acceptance clause to test

| Clause | Test |
|---|---|
| Baseline and candidate arm run through the Execution-owned port on the canonical runner; fails if a test-owned port is substituted | `test_default_production_composition.py::test_baseline_and_candidate_run_end_to_end_with_their_configuration_applied`, `test_adapter_refuses_a_test_owned_port` |
| Configuration digest is part of the execution identity and differs between differing configurations | `test_configuration_digest_is_part_of_identity_and_differs_between_arms` |
| Refused admission or sandbox failure ends the arm failed with truthful references | `test_refused_admission_fails_the_arm_without_dispatch`, `test_sandbox_failure_ends_the_arm_failed_with_references`, `test_missing_sandbox_evidence_fails_closed_and_failed_state_is_not_success`, `test_adapter_failure_outcome_keeps_stage_and_dispatch_truth_through_the_bridge` |
| ADAS search on the seam port (not the production path) runs baseline and candidate as canonical task executions; owner refusal fails closed with no execution; no path or a test-owned port is refused | `tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py` (3 tests) |
| Execution port carries no ADAS dependency (X-4, tier rule) | `test_execution_port_module_does_not_import_adas` |

## Execution red tests: state and disposition

| Test | Before | Now | Change |
|---|---|---|---|
| `tests/integration/runtime/test_tool_loop_integration.py` (orphan basis) | W1Q failure | green (no change needed) | none; closed by evidence |
| `test_ue_8b1_budget_architecture_gate.py::test_child_execution_runner_does_not_inspect_run_budget_fields_directly` | red: `child.py:208` read `RunBudget.max_wall_time_seconds` | green | the field read moved into `deadline_authority/projection.py::narrow_child_deadline_for_budget`; `child.py` calls it. Behaviour unchanged. |
| `test_ue_8b2_budget_consumption_gate.py::test_llm_adapter_usage_log_delegates_to_consumption` | red: test read the Protocol file `llm_adapters/contracts/llm_adapter.py` | green | the delegation (`consume_llm_call`, `consume_llm_token_usage`) lives in `llm_adapters/base/usage_log.py` since the adapter-contract split (`83ef4ed32`); the test now reads that file. No product code changed. |
| `tests/unit/scripts/test_check_budget_enforcement.py::test_check_budget_enforcement_passes` | red: test ran `scripts/check_budget_enforcement.py` | green | the script exists at `scripts/maintenance/check_budget_enforcement.py` (`scripts/ci/script_paths.py`); the test path now points there. No script or policy change. |

All four are green or closed. No reserved decision was needed. The Execution owner still confirms these repairs together with the port.

## Remaining for owner acceptance

1. Execution owner accepts the port at an exact SHA (the merge commit of this change). Recorded in [Owner acceptance](#owner-acceptance) below.
2. Execution owner confirms the repairs of the red tests (table above).
3. Scenario fan-out: the port runs one task input per root (its `dispatches_scenarios` is `False`). The ADAS root execution adapter has `dispatches_scenarios = True` and runs one root per scenario.
   - Delivered by AHS-W7-02: one separate Execution-owned root execution per scenario, sequentially and with no child work; each has its own identity, its share of the arm token grant and its own settlement, and the arm fails when any scenario fails. The port itself is unchanged. W1 refuses such a port for scenario inputs. The design is accepted (LAB) under the Operator's delegation, on a condition and not in force until it is met: see [`AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md`](../ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md).
4. `execution_id` on the outcome is derived from the bound `run_id`; the runner's internally minted root execution id is not exposed by `UnifiedTaskRunner`. Exposing it is an Execution-side change.
5. Sandbox provisioning itself stays with the host composition (`TaskIsolationOptions.sandbox`); the port requires evidence of it and fails closed without.

## Review findings fixed

1. **Configuration binding (HIGH).** `merge_strategy` and `max_parallel_nodes` now reach the canonical execution: the runner factory is called as `factory(budget, configuration)`, the task carries the configuration under `root_execution.configuration`, and the runner attests what it applied through `applied_configuration`. A run succeeds only when the attested configuration equals the requested one (else `execution:configuration_not_applied`); the ADAS outcome reports the attested values, not the request. A factory declares the fields it can apply in `supported_configuration_fields`; any other field is refused before dispatch (`admission:configuration_unsupported:<field>`). An unset `max_parallel_nodes` is omitted from the configuration. The Execution-owned production factory is `NexusRootRunnerFactory` (see below).
2. **Production guard (MEDIUM).** The `isinstance` check is replaced by an owner-side registry: `register_production_runner_factory` marks a factory and `create_production_root_execution_port` is the only constructor that mints a port `is_production_root_execution_port` accepts. A directly built or subclassed port is refused by the adapter and `AdasProductionExecution`.
3. **`execution_id` (LOW).** `TaskResult` and `UnifiedTaskRunner` do not expose the runner's execution id, so it stays derived from the bound `run_id` (`execution_id_for_run`, sha256 of `root-execution:<run_id>`); this is the documented derivation. Adopting the runner id needs an Execution-side change.

### Production composition (no longer refuses every configuration)

`intergrax/runtime/execution/root_execution_production_composition.py`: `build_production_root_execution_port(registry)` registers `NexusRootRunnerFactory` with `register_production_runner_factory` and mints the port with `create_production_root_execution_port`. Per run the factory builds one `NexusLoop` through the owner's single `materialize_host_orchestration_backend` (no second `NexusLoop(...)` construction site; the module is a listed caller in the DUP-X B4 materialization allowlist) under `HarnessRootTaskExecutionPort` and `UnifiedTaskRunner`, with the admitted `RunBudget` and a governance identity derived from the admitted task (tenant, workspace, principal; missing parts fail closed).

| Field | Engine parameter | Applied by |
|---|---|---|
| `merge_strategy` | `NexusLoop(merge_strategy=...)` | `FinalResponseComposer` |
| `max_parallel_nodes` | `NexusLoop(max_parallel_nodes=...)` | `GraphExecutor` parallelism limit |

`supported_configuration_fields` lists exactly these two. The runner's `applied_configuration` is read back from the built engine (composer strategy, graph executor limit), not copied from the request. Any other field is refused before dispatch. Test: `tests/integration/runtime/adaptive/agent_design_search/test_default_production_composition.py` (baseline and candidate end to end through the registered factory, applied fields observable, unsupported field refused).


## Independent re-verification findings fixed (AHS-XP-01 follow-up)

1. **Closed production registration (MEDIUM).** `register_production_runner_factory` now refuses every caller except the Execution-owned production composition (`PRODUCTION_REGISTRATION_OWNER_MODULE`, checked against the caller's module); a foreign registration raises `PermissionError`, and `create_production_root_execution_port` still refuses an unregistered factory (`TypeError`). Tests no longer register factories: the explicit test seam is `tests/unit/runtime/adaptive/agent_design_search/root_port_seam.py`, which builds a plain `CanonicalRootExecutionPort` that never counts as production (`is_production_root_execution_port` stays False) and widens only the adapter guard, only for ports it built. Negative test: `test_foreign_factory_registration_is_refused_and_never_yields_a_production_port`.
2. **Type check (LOW).** The `assert isinstance(loop, NexusLoop)` in `NexusRootRunnerFactory` is a real `TypeError` raise, so it holds under `python -O`.
3. **Public attestation reads (LOW).** The attestation no longer reads private engine attributes. Small read-only accessors were added, behavior unchanged: `NexusLoop.final_response_merge_strategy`, `FinalResponseComposer.merge_strategy`, `GraphExecutor.max_parallel_nodes`. `test_the_engine_is_built_with_the_requested_fields` fails if the attestation drifts from these accessors.

## Owner acceptance

- The Operator, as Execution owner, gave conditional acceptance on 2026-12-13 for the case where independent verification confirms all criteria.
- Independent re-review of PR #1882 at 5fc0556070c84ddc68578c2a5c704c5a963ae354: all criteria met, no blocking defects, three LOW findings fixed in the follow-up commit.
- The acceptance is bound to the merge commit of PR #1882.
- `production_mode=False` stays the default of the lab composition.
- The caller check reads the frame module and is not a security boundary.
