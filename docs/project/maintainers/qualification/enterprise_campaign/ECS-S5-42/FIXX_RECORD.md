# ECS-S5-42-FIXX: repairs of the ECS-X-AUD-C findings

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.
Input: `../PUBLICATION/INDEPENDENT_AUDIT_C.md`. Base: `d008cb682d`, branch `ecs-s5-42-fixx`.

All four findings (F1 to F4) were confirmed in the code. None was dropped.

## 1. What changed, with red and green evidence

Red runs were made on the unchanged product code with the new tests in place.

### F1. Marker for `bind_run`

`DECLARATIVE_RUN_BINDING_VERSION = "2.0.0"` in `intergrax/agents/persistence/declarative_run_binding.py`. It is the
version of the `bind_run` call shape. No signature inspection was added: an old implementation still passes
`isinstance` and fails at its first run. Red: 1 failed (marker absent). Green: passed.

### F2. Cancel and deadline before submit release the key

`intergrax/runtime/nexus/tools/invoker.py`. The boundary now records that a call ended by cancellation or deadline
before an attempt (`interrupted`). A returned failure releases the claim when `(failed_on_error or interrupted)` and
`releases_claim()` are both true. `releases_claim()` is unchanged: it is false once anything was admitted or
submitted, and the store refuses to abandon a claim with a durable admission.

Marked paths: the cancel check at the head of an attempt, admission denial (cancelled or expired protected work),
expired parent deadline before a retry or before backoff, cancellation during backoff, and the physical attempt
parent deadline exception.

Tests in `tests/unit/runtime/nexus/tools/test_ecs_s5_42_tsg_claim_release.py`, memory and sqlite stores:
released and the same key runs (cancel, deadline, admission cancel, admission deadline; direct and boundary);
not released after a submitted attempt (cancel, deadline, backoff cancel).

Red (`-k "before_submit or after_a_submitted or deliberate"`): 16 failed, 10 passed. Green (whole file): 72 passed.

The existing test `test_deliberate_refusal_before_an_attempt_stays_completed` pinned the old behaviour for the
cases `cancel`, `deadline` and `admission_denial`. Those three cases were removed from it and are covered by the new
release test. `start_suppressed` and `concurrency_refusal` stay.

### F3. LLM hook subject

`intergrax/runtime/hooks/llm_hooks.py` passes the tenant also as `resource_tenant_id`. New test
`tests/unit/runtime/hooks/test_llm_hooks_tenant_scope.py`: a tenant call passes the defense plugin (red: 1 failed,
green: passed); a foreign resource is still denied (passed before and after). The producer inventory text in
`tests/qualification/control_planes/ctrl_x/test_ctrl_x_r3_r2_tenant_scope_fail_closed.py` was updated to match.

### F4. Legal build document

Both sentences in `applications/legal_application/docs/BUILD_AND_DEPLOY.md` now list the extras of
`applications/legal_application/pyproject.toml`. The words "the default chat provider" were removed, because the
same document says no provider is chosen by default. Documentation only, no test added.

### Version markers (audit section 5)

- `QuotaGovernanceReport.schema_version` and `TenantFairnessQuotaPlan.schema_version` are `2.0.0`. A repository
  search found no reader, fixture or test that pins `1.0.0` for these two models. Readers:
  `intergrax/applications/_shared/tenant_quota_wiring.py` (holds the plan, does not check the version) and the two
  modules themselves. `CostForecastSpendOutput.schema_version` is another model and was not changed.
- `MIDDLEWARE_EXECUTION_SUBJECT_FACET_VERSION = "2.0.0"` in `intergrax/contracts/middleware_hook_semantics.py`.
- The `AgentRunRequest` docstring says the carried identity is runtime-only and lost on serialization. The
  `agent_run.v1` wire form is unchanged.

Red: facet and both quota tests failed (3 failed). Green: passed
(`tests/unit/contracts/test_ecs_s5_42_fixx_contract_versions.py`).

### Governance audit read side

`intergrax/runtime/agent_governance/audit_read.py` raises `GovernanceAuditReadIntegrityError` when the sink reports
`dropped_event_count > 0`. The sink is typed by the new contract `GovernanceAuditEventSource`
(`intergrax/contracts/governance_audit_read.py`). New test
`tests/unit/runtime/agent_governance/test_audit_read_dropped_events.py` (red: 1 failed).

Who reads it: `InMemoryGovernanceAuditReadAdapter` is constructed only in tests (`tests/qualification/inspect_01`).
No shipped host wires it, so no shipped host becomes unusable; for that reason the decided raise was kept.

`build_declarative_invoker_for_application_host` accepts an optional `audit_sink` and passes it to the governance
boundary. The default is unchanged. New test
`test_supplied_audit_sink_receives_the_governance_decisions` (red: `TypeError`, unknown argument; the three other
tests of that file failed in the red run only because their shared helper passes the new argument).

### Skill registry

`intergrax/skills/registry/factory.py` restores the snapshot on `BaseException` and re-raises. Test
`test_interrupted_bundle_leaves_the_registry_as_before` for `KeyboardInterrupt` and `CancelledError` (red: 2
failed, green: passed).

The red run of the five files for the items above except F2: 12 failed, 5 passed. Green: 17 passed.

## 2. Checks

- Targeted dependent tests (116 files outside `tests/unit/runtime/nexus/tools`, plus that folder): 2020 passed,
  2 failed, 3 skipped. The two failures are
  `test_tool_life_x_batch_a_deadline_hierarchy.py::test_queue_wait_bounded_by_remaining_parent_budget` and
  `test_tool_life_x_batch_b_retry_idempotency_unknown_outcome.py::test_batch_b_parent_deadline_blocks_inter_attempt_retry`.
  Both use wall-clock budgets of 150 ms and 60 ms; in the second one the budget ran out before the first attempt.
  Rerun of the two files alone: 22 passed. They were not compared with a baseline run.
- After the last lint and typing edits, the five files of the items other than F2: 17 passed.
- `ruff check` and `ruff format --check` on the changed Python files: clean. Lint also removed two unused imports in
  files already touched (`audit_read.py`, `llm_hooks.py`).
- `pyright` on the changed files: 23 errors before the fix of one new test annotation, 22 of them on lines this
  change did not add; the one on a new line was fixed.

## 3. Behaviour changes an integrator must know

- A tool call cancelled or past its deadline before anything was submitted no longer completes its idempotency key.
  A retry with the same key runs; it does not replay `task_cancelled`. The sentence "Cancel and deadline before
  submit still complete the key" in migration text M6 of the audit is no longer true; `PUBLICATION/` was not edited.
- A host that wires the in-memory audit read: after the sink drops its first event, every read of that sink is
  refused, for all tenants and executions. Through `GovernanceAuditInspectionAdapter` this is a
  `SOURCE_INTEGRITY` error, which the inspection federation re-raises, so the whole inspection call fails. A host
  that needs reads under load needs a sink that does not drop.
- `schema_version` of the two quota models is `2.0.0`. A reader that compares it with `1.0.0` must be updated.
- A tenant LLM call is no longer blocked by the tenant scope rule of a defense plugin.

## 4. Limits that remain

- The claim is kept (not released) in these cases, on purpose:
  - a suppressed external operation start: a non-active operation intent can come from an earlier attempt of the
    same step that is still in doubt, so "nothing was submitted" is not proven;
  - a refused authorization;
  - an `asyncio.CancelledError` or `KeyboardInterrupt` that propagates out of the invoker: the claim stays started
    and lapses by its lease. Only cooperative cancellation is released.
- A sanctioned physical redrive is unchanged and stays uncertain.
- The invoker does not check the signature of `bind_run` (F1).
- No shipped host passes an audit sink; the declarative boundary default stays in memory.

## 5. Not run

Full suite, gate profiles beyond the targeted files, CI, Docker-dependent tests, and live providers.
