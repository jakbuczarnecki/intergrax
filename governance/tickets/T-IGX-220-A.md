# T-IGX-220-A | governed strict GCA: durable replay stores and post-run governance (EC-05..07)

Mandate: governance/mandates/M-003.yaml
Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c

## Scope

EC-06 / EC-07 (ENTERPRISE_CAMPAIGN_ROADMAP section 6). Delivered so far: on-disk, tenant-bound, fail-closed
SQLite `RunRecordStore` and `ReplayArtifactStore` with STATE-X classification.

## Test contract

- `uv run pytest tests/unit/runtime/replay/test_sqlite_replay_store.py tests/qualification/state_x/test_state_x_final_r1_closed_world.py`
- `uv run pytest tests/unit/runtime/governance/test_post_run_governance_binding.py`
- `uv run pytest tests/unit/runtime/replay/test_execution_policy_block.py`
- `uv run pytest tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`
- `uv run pytest applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py`

## Write set

- `intergrax/runtime/replay/sqlite_replay_store.py`
- `tests/unit/runtime/replay/test_sqlite_replay_store.py`
- `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py`
- `governance/tickets/T-IGX-220-A.md`
- `intergrax/applications/_shared/environment_wiring.py` (tenant id for RAG LLM adapter)
- `intergrax/runtime/governance/post_run_governance_binding.py`
- `intergrax/runtime/nexus/nexus_loop.py`
- `intergrax/runtime/execution/host_task.py` (direct agent terminal point, the real strict HTTP path)
- `intergrax/runtime/execution/nexus_host_execution.py`
- `intergrax/runtime/nexus/agents/acp_uaep_shim.py` (close replaced invoker: smoke exit hang)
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
- `applications/governed_contractor_application/host/factory.py`
- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py` (hands the governance service to the strict runtime context)
- `applications/governed_contractor_application/host/settings.py`
- `applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py`
- `tests/qualification/prod_q/_prod_q_strict_external_work_provider_qualification_config.py`
- `tests/qualification/prod_q/_prod_q_strict_http_invocation_identity_support.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim10_asgi_runtime_identity_continuity_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim13_strict_process_restart_recovery_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim14_stale_physical_unit_fail_closed_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim8_cross_tenant_integrated_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p3_a_cross_tenant_strict.py`
- `tests/unit/applications/governed_contractor/test_prod_q_r1_r5_strict_gca_startup.py`
- `tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py`
- `applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py`
- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`

## Lifecycle state

in_progress

## Checkpoint

Done: fail-closed `PostRunGovernanceBinding` in the Nexus loop and UAEP path (EC-06); opt-in
`ExecutionPolicyConfig.block_on_breach` (default off, no default thresholds).
Done: strict serving GCA with sanctioned external work composes the binding from explicit settings and
hands it to the host loop (EC-05/07 wiring); other hosts are unchanged.
Done: the strict HTTP run is served by `TaskBoundAgenticDelegate` (not `NexusLoop._finalize`); post-run
governance is applied there once per run (3 runs, 3 durable records); BLOCK fails the run and blanks the
answer (unit proof). Exit hang fixed (replaced tool invoker is now closed).
Delivered: the fail-closed post-run governance wiring.
NOT met: the end-to-end threshold BLOCK criterion. No existing rule can breach on this path (step rules are
rejected because replay steps are not persisted, `fail_on_answer_change` is never set by the history
evaluator, history ratios feed no reachable rule). Deferred to a follow-up package that persists replay
steps; the thresholds acceptance row is not claimed.
Pre-existing, not caused here: `test_uaep_agent_decision_deny_blocks_subsequent_protected_step` fails with
`EvalScenarioStepSignatureError` also with `origin/development` sources.

## Review
