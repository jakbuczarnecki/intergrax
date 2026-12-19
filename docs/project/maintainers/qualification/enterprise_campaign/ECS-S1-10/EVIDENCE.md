# ECS-S1-10 evidence: post-run governance on the UAEP path

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S1-10. Evidence class: V-PROD. Base revision: `0e02bf67d` (origin/development, includes ECS-S1-09).

## Finding (I-9 Existing Code First)

The existing product code already satisfies all three acceptance clauses on the UAEP path. No product file was changed, so there is no red-first fix and no red/green record: no clause failed once it was tested on the real path. The gap was test evidence (G-EVD): the UAEP-specific ordering and BLOCK behaviour were not proven with the UAEP executor observed, and the request-tenant case had only a positive unit test.

How post-run governance is armed on the UAEP path (existing owners, no parallel mechanism):

- `NexusLoop` builds the `UAEPExecutor` (`nexus_loop.py`) and runs every UAEP agent through it. With the strict binding armed (`post_run_governance=`), the loop passes the executor no `governance_service` (the two authorities are mutually exclusive), so the executor performs no evaluation of its own.
- `NexusLoop._finish_task` calls `_apply_post_run_governance`, which calls `PostRunGovernanceBinding.failure_reason`: trace write, then `run_record_store.save`, then `invoke_post_run_governance` (evaluate). Failed save, failed evaluation, a missing verdict and BLOCK each return a failure reason; the task state is set to FAILED and the answer withheld before `_commit_durable_terminal_authority` and the terminal event.
- Tenant: `UAEPExecutor.execute` uses `canonical_runtime_request_tenant_id(request)` (typed `RuntimeRequest.tenant_id`; a differing `metadata["tenant_id"]` raises). On the loop path the tenant is `task.tenant_id`, and `SQLiteRunRecordStore` is bound to one tenant and raises `ReplayStoreTenantMismatchError` on any other.

## Clause to test map

New tests: `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_uaep_path.py` (real strict composition with real SQLite stores and governance service behind `UnifiedTaskRunner` and `NexusLoop`; `UAEPExecutor.execute` is spied so a run that bypassed UAEP would fail; spies otherwise only record order and tenants).

| Acceptance clause | Test |
|---|---|
| UAEP runs show save-before-evaluate ordering | `test_uaep_run_saves_then_evaluates_then_reaches_the_terminal_state` (call order exactly `uaep, save, evaluate, terminal:<state>`, ALLOW and BLOCK; a single evaluation) |
| BLOCK fails the run | `test_uaep_block_fails_the_run_and_withholds_the_answer` (state FAILED, empty answer, reason `blocked: ['Too many steps']`); ordering with `terminal:failed` in the test above; HTTP: `test_max_steps_rule_blocks_authenticated_strict_run[0-failed]` in `test_prod_q_ec06_strict_post_run_governance_http_smoke.py` |
| Request tenant is the tenant evaluated (named test) | `test_gov_x2_r3_03_uaep_post_run_governance_evaluates_the_request_tenant` (UAEP request tenant `t1`; the strict authority evaluates exactly `(t1, run_id, agent_id)`); existing `tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py::test_gov_x2_r3_03_uaep_propagates_request_tenant` (executor with a service) |
| Negative: differing tenant | `test_uaep_run_of_another_tenant_is_never_evaluated_as_the_bound_tenant` (request tenant `t2` against a `t1` binding: refused with `run record save failed: ReplayStoreTenantMismatchError`, `evaluate` never called, nothing recorded under `t1`); `test_uaep_executor_service_receives_exactly_the_request_tenant[tenant_B|tenant_C]`; `test_uaep_executor_rejects_a_metadata_tenant_that_differs_from_the_request` (no evaluation) |

The failed-save and failed-evaluation terminal failures on the same loop and executor are covered by the ECS-S1-09 file (its agent runs through UAEP); this task did not duplicate them.

## Red/green

None. All new tests were green on first run against unchanged product code, so there was nothing to fix red-first. The ordering assertion is an exact sequence and the tenant assertions compare exact values, so a reordering, a bypass of UAEP, or a substituted tenant would fail them.

## Run results

One pytest per file, no `-n`, from the worktree root:

| Command | Exit | Result |
|---|---|---|
| `uv run pytest tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_uaep_path.py -q` | 0 | 8 passed |
| `uv run pytest tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py -q` (S1-09 regression) | 0 | 11 passed |
| `uv run pytest tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py -q` | 0 | 8 passed |
| `uv run pytest tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py -q` | 0 | 3 passed |
| `uv run ruff check` / `ruff format` on the new test file | 0 | clean |

## Product files touched

None. Added: `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_uaep_path.py`, this record.
