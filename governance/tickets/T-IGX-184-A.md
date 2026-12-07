# T-IGX-184-A | governed strict GCA: durable replay stores and post-run governance (EC-05..07)

Mandate: governance/mandates/M-003.yaml
Implementer session: 4497df20-c685-4dfd-a217-f833b8de25e6

## Scope

EC-06 / EC-07 (ENTERPRISE_CAMPAIGN_ROADMAP section 6). Delivered so far: on-disk, tenant-bound, fail-closed
SQLite `RunRecordStore` and `ReplayArtifactStore` with STATE-X classification.

## Test contract

- `uv run pytest tests/unit/runtime/replay/test_sqlite_replay_store.py tests/qualification/state_x/test_state_x_final_r1_closed_world.py`
- `uv run pytest tests/unit/runtime/governance/test_post_run_governance_binding.py`
- `uv run pytest tests/unit/runtime/replay/test_execution_policy_block.py`
- `uv run pytest tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`

## Write set

- `intergrax/runtime/replay/sqlite_replay_store.py`
- `tests/unit/runtime/replay/test_sqlite_replay_store.py`
- `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py`
- `governance/tickets/T-IGX-184-A.md`
- `intergrax/runtime/governance/post_run_governance_binding.py`
- `intergrax/runtime/nexus/nexus_loop.py`
- `intergrax/runtime/nexus/uaep/uaep_executor.py`
- `tests/unit/runtime/governance/test_post_run_governance_binding.py`
- `intergrax/runtime/replay/policy.py`
- `intergrax/runtime/replay/policy_config.py`
- `tests/unit/runtime/replay/test_execution_policy_block.py`
- `applications/governed_contractor_application/host/strict_post_run_governance_composition.py`
- `applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py`
- `intergrax/runtime/execution/host_orchestration_loop_init_spec.py`
- `intergrax/runtime/execution/environment_orchestration_materialization.py`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`

## Lifecycle state

in_progress

## Checkpoint

Done: fail-closed `PostRunGovernanceBinding` in the Nexus loop and UAEP path (EC-06); opt-in
`ExecutionPolicyConfig.block_on_breach` (default off, no default thresholds).
Open: (1) strict GCA host composition (EC-05/07); (3) authenticated STRICT `external_contractor.adapt`,
smoke 3/3, end-to-end `handle_task` coverage; (4) check whether a BLOCKED result still carries answer text.
Note: step-based thresholds are rejected by the binding; verify that `fail_on_answer_change` can actually
breach on the strict path before claiming the thresholds row.
Pre-existing, not caused here: `test_uaep_agent_decision_deny_blocks_subsequent_protected_step` fails with
`EvalScenarioStepSignatureError` also with `origin/development` sources.

## Review
