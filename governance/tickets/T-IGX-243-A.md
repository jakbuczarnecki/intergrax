# T-IGX-243-A | make the strict post-run max_steps rule able to block end to end (EC-06)

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: igx/t242-delegate-run-record 02c0ed7bb (stacked on T-IGX-242-A)

## Scope

Executed UAEP steps are collected per run, written to the run trace before evaluation (direct and Nexus loop paths), and mapped to replay steps. The binding accepts `max_steps`; the other step rules stay rejected. A run with `max_steps` configured and no recorded step is refused, because the rule cannot be judged. The blocking action raises a typed `RuntimeError` so a real BLOCK is reported as blocked, not as a broken evaluation. Review fix: a resumed run is refused under `max_steps` (earlier invocations' steps are not carried across checkpoints), and the resumed step is counted.

## Test contract

- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`
- `tests/unit/runtime/governance/test_post_run_governance_binding.py`
- `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`
- `applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py`
- `tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py`

## Write set

- `docs/project/architecture/GOVERNED_EXECUTION.md`

- `governance/tickets/T-IGX-243-A.md`
- `intergrax/contracts/executed_step_collector.py`
- `intergrax/runtime/execution/host_task.py`
- `intergrax/runtime/governance/policy_actions.py`
- `intergrax/runtime/governance/post_run_governance_binding.py`
- `intergrax/runtime/nexus/nexus_loop.py`
- `intergrax/runtime/nexus/orchestration/long_running_bridge.py`
- `intergrax/runtime/nexus/uaep/uaep_executor.py`
- `intergrax/runtime/replay/trace_replay_bridge.py`
- `intergrax/runtime/task/task_trace.py`
- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`
- `tests/unit/runtime/governance/test_post_run_governance_binding.py`
- `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`
- `applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py`

## Out of scope

- New policy rules or semantics; token and tool-call rules.

## Lifecycle state

quality_gate

## Review

Independent review pending.
