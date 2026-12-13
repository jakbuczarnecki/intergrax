# AHS-XP-01: Execution-owned root execution composition (delivery and red-test disposition)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-XP-01; contracts C-XP, C-PROD; evidence V-XP, V-PROD).

Owner acceptance of the dependency (row 1): `AHS_W0_02_DECISION_RECORD.md`. Acceptance of the port at an exact SHA is **not** recorded here; it is the open owner step (below).

## Delivered

| Item | Path | Owner |
|---|---|---|
| Root execution port (`CanonicalRootExecutionPort`, identity, admission, sandbox requirement, per-run budget) | `intergrax/runtime/task/root_execution_port.py` | Execution |
| ADAS adapter and production bridge (`CanonicalAdasRootExecutionAdapter`, `build_production_experiment_bridge`) | `intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py` | ADAS (consumer) |
| Witness tests | `tests/unit/runtime/task/test_root_execution_port.py` | both |

- The port runs through `UnifiedTaskRunner.run_task`; no second engine. The runner is built per run from the admitted `RunBudget` (`runner_factory`).
- Identity binding: `run_id = "run_" + sha256(configuration_digest ":" nonce)[:32]`. `RootExecutionIdentity.binding_holds()` recomputes it. The digest is also written to task metadata, but the binding does not depend on metadata.
- Refused admission: no dispatch, no execution reference, nothing to reconcile. Sandbox failure (`RootExecutionSandboxError`, or a completed run without sandbox evidence) and any runner exception: arm failed, references `task:` and `run:` kept, only the exception type recorded.
- The ADAS package is untouched except for the one new adapter file; `experiment_bridge.py` and the controllers are unchanged. The adapter refuses any port that is not the Execution-owned class.

## Acceptance clause to test

| Clause | Test |
|---|---|
| Baseline and candidate arm run through the Execution-owned port on the canonical runner; fails if a test-owned port is substituted | `test_baseline_and_candidate_run_through_canonical_runner_and_port`, `test_adapter_refuses_a_test_owned_port` |
| Configuration digest is part of the execution identity and differs between differing configurations | `test_configuration_digest_is_part_of_identity_and_differs_between_arms` |
| Refused admission or sandbox failure ends the arm failed with truthful references | `test_refused_admission_fails_the_arm_without_dispatch`, `test_sandbox_failure_ends_the_arm_failed_with_references`, `test_missing_sandbox_evidence_fails_closed_and_failed_state_is_not_success`, `test_adapter_failure_outcome_keeps_stage_and_dispatch_truth_through_the_bridge` |
| Execution port carries no ADAS dependency (X-4, tier rule) | `test_execution_port_module_does_not_import_adas` |

## Execution red tests: observed state and proposed disposition

Run at the head of this change (branch base `4a71a3c88`):

| Test | Observed | Proposed disposition (for the Execution owner) |
|---|---|---|
| `tests/integration/runtime/test_tool_loop_integration.py` (orphan basis) | passes (whole file) | Closed by evidence; the W1Q failure no longer reproduces. |
| `tests/unit/runtime/architecture/test_ue_8b1_budget_architecture_gate.py::test_child_execution_runner_does_not_inspect_run_budget_fields_directly` | fails: `intergrax/runtime/execution/child.py:208` reads `RunBudget.max_wall_time_seconds` | Open; Execution-owned repair in `execution/child.py`, outside this diff. |
| `tests/unit/runtime/architecture/test_ue_8b2_budget_consumption_gate.py::test_llm_adapter_usage_log_delegates_to_consumption` | fails: LLM adapter source lacks `consume_llm_call` | Open; Execution-owned repair in the LLM adapter, outside this diff. |
| `tests/unit/scripts/test_check_budget_enforcement.py::test_check_budget_enforcement_passes` | fails: `scripts/check_budget_enforcement.py` does not exist | Open; script owned by Execution. |

None of the three open failures is reachable from this diff (they read `child.py`, an LLM adapter and a missing script). They were not repaired here: the sibling task AHS-XP-02 edits `intergrax/runtime/execution/`. The dispositions above are proposals; the acceptance clause "green or carry an owner disposition" is met for them only when the Execution owner records the disposition.

## Remaining for owner acceptance

1. Execution owner accepts the port at an exact SHA (the merge commit of this change).
2. Execution owner records the disposition of the three open red tests (repair task or accepted deferral).
3. Scenario fan-out: the port runs one task input per root; `dispatches_scenarios` is `False`, so datasets with distinct scenario inputs are refused by the existing controller guard until a child-work design is accepted.
4. `execution_id` on the outcome is derived from the bound `run_id`; the runner's internally minted root execution id is not exposed by `UnifiedTaskRunner`. Exposing it is an Execution-side change.
5. Sandbox provisioning itself stays with the host composition (`TaskIsolationOptions.sandbox`); the port requires evidence of it and fails closed without.
