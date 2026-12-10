# ECS-S1-09 evidence: post-run governance binding on the host-built loop

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S1-09. Evidence class: V-PROD. Base revision: `1e7aa7a1d` (origin/development).

## Finding (I-9 Existing Code First)

The existing product code already satisfies every acceptance clause. No product file was changed, so there is no red-first fix and no red/green record: no clause failed once it was tested on the real path. The gap was test evidence (G-EVD): ordering, failed save, failed evaluation, dual authority at composition and the unbound default were covered only at unit level (or not at all) and not on the real strict loop.

Existing owners used (no parallel mechanism):

- `intergrax/runtime/governance/post_run_governance_binding.py` `PostRunGovernanceBinding.failure_reason`: trace write, then `run_record_store.save`, then `invoke_post_run_governance` (evaluate); any exception, a missing verdict or a BLOCK returns a failure reason (fail closed).
- `intergrax/runtime/nexus/nexus_loop.py` `NexusLoop._apply_post_run_governance` and `_finish_task`: the verdict is applied (task state set to FAILED, answer withheld) before `_commit_durable_terminal_authority` and `_publish_terminal_runtime_event`. The constructor raises `ValueError("configure governance_service or post_run_governance, not both")`.
- `applications/governed_contractor_application/host/strict_post_run_governance_composition.py` `compose_strict_post_run_governance_binding` (the binding the strict host passes to the loop; `factory.py` hands the same service to the agent runtime and only the binding to the loop spec, so the host has one authority).

## Clause to test map

New tests are in `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py`. They run the real strict composition (real SQLite run record, trace and metrics stores, real governance service) behind `UnifiedTaskRunner` and `NexusLoop`. Spies only wrap the real store and service to record call order and to inject a failure.

| Acceptance clause | Test |
|---|---|
| save before evaluate, both before the terminal state | `test_save_precedes_evaluate_and_both_precede_the_terminal_state` (call order is exactly `save, evaluate, terminal:<state>` for ALLOW and for BLOCK) |
| failed save ends in terminal failure | `test_failed_save_or_failed_evaluation_ends_in_terminal_failure[save]` (reason `run record save failed: RuntimeError`, `evaluate` never called, only `terminal:failed` published, answer empty) |
| failed evaluation ends in terminal failure | `test_failed_save_or_failed_evaluation_ends_in_terminal_failure[evaluate]` (reason `evaluation failed: RuntimeError`, record already saved, only `terminal:failed` published) |
| BLOCK ends in terminal failure | existing `test_max_steps_judges_the_steps_the_loop_persisted[1-True]`, `test_blocked_uaep_run_ends_in_failure_without_terminal_success_event` (no success event); ordering for BLOCK in the order test above |
| ALLOW completes | existing `test_max_steps_judges_the_steps_the_loop_persisted[2-False]` (COMPLETED, record status `completed`); order test publishes `terminal:completed` after `save, evaluate` |
| dual authority rejected at composition | `test_two_governance_authorities_are_rejected_at_composition` (`governance_service` plus the strict binding raises `ValueError` "not both"); unit counterpart `tests/unit/runtime/governance/test_post_run_governance_binding.py::test_two_authorities_are_rejected` |
| unbound default unchanged (regression) | `test_unbound_default_is_unchanged` (loop without binding: `post_run_governance is None`, run COMPLETED with an answer, only `terminal:completed`, no run record or metrics database created) |

Related existing tests re-run as regression: `tests/unit/runtime/governance/test_post_run_governance_binding.py` (21), `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py` (11, incl. the unbound direct-agent default).

## Red/green

None. No clause failed, so no product fix was needed; the new tests were green on first run against unchanged product code. (Negative cases are strict: each asserts the exact call sequence, so a reordering, a swallowed save error or a success event on failure would fail them.)

## Run results

One pytest invocation per file, no `-n`, from the worktree root:

| Command | Exit | Result |
|---|---|---|
| `uv run pytest tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py -q` | 0 | 11 passed |
| `uv run pytest tests/unit/runtime/governance/test_post_run_governance_binding.py -q` | 0 | 21 passed |
| `uv run pytest tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py -q` | 0 | 11 passed |
| `uv run ruff check <nexus_loop test file>` | 0 | all checks passed |
| `uv run ruff format --check <nexus_loop test file>` | 0 | already formatted |

## Product files touched

None. Test file changed: `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py` (existing `_strict_loop` helper gained an optional `transform` argument; existing tests unchanged).
