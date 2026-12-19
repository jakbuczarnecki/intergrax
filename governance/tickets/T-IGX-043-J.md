# T-IGX-043-J — ARCH-FREEZE remediation PT-WF (W-F harness and evaluation wave)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Previous implementer sessions: local_3271e255-3e28-4a68-bff2-fc03f72acb0e, local_a3ac3355-af27-5728-914f-7d3a3eeb1f3e
History: preserve

Handover (2026-12-06): a new implementer sub-agent session (worktree `agent-a0af659e01ef11680`; the id above is the name-based UUID of that sub-agent, because a sub-agent has no host session id of its own) executes plan amendment A2 (section 12) for `FRZ-BND-06`. `History: preserve` keeps the red-first R2 and G2 SHAs in the merge.

## Write set

- `tests/unit/applications/test_wf_tenant_evaluation_fail_closed.py` (planned-test reconciliation)

RW gate tests (2026-12-07, results below):

- `tests/unit/architecture/test_rw_gates_contract_census.py`
- `tests/unit/architecture/rw_gates_contract_census_unratified.txt`
- `tests/unit/architecture/test_rw_gates_plugin_contracts.py`
- `tests/unit/architecture/test_rw_gates_production_only_bypass.py`
- `intergrax/tools/registry/factory.py`
- `intergrax/applications/_shared/context_wiring.py`
- `tests/unit/applications/test_context_plugin_wiring.py`

Amendment A2 (plan section 12.6; the 11.5 queue adapter items are already on `development`):

- `tests/unit/architecture/test_rw_gates_transport_semantics.py`
- `tests/unit/runtime/events/test_transport_read.py`
- `intergrax/runtime/events/transport_read.py`
- `intergrax/runtime/events/tool_event_summary.py`
- `intergrax/debug/router.py`
- `applications/local_workspace_application/serving/runtime_event_metadata.py`
- `applications/local_workspace_application/tests/test_runtime_event_metadata.py`
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/` (only the two new FRZ-BND-06 prefix and pin red-first logs of section 12.5)
- `governance/tickets/T-IGX-043-J.md`
- `governance/tickets/plans/PLAN_T-IGX-043-J.md`

Ledger settlement records, owned by `T-IGX-073-E` (its own `Ref:` trailer; precedent commits `28237aa38`, `d250e49cb`, `b2358bc0e`, `7e322a808`):

- `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`
- `docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json`
- `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`
- `docs/project/maintainers/qualification/arch_freeze_program/SOURCES.sha256`
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_GA2R_RESULT.json`
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_GA2R_RESULT.md`
- `tests/unit/governance/test_build_rw_plan.py`
- `governance/tickets/T-IGX-073-E.md`

## Review

Independent review of PR #992 (head `57327b53bb76475f17057418e80c007deaa06d07`): PASS. Checked against plan amendment A2 (sections 12.2 rules 1 to 3, 12.4 grammar item 5, 12.5, 12.6 and 12.9), nodes NT-BND-06-1/2/3, the tier boundaries and the settlement precedent commits `b2358bc0e`, `7e322a808`, `28237aa38`, `d250e49cb`. R2 `020c88d86` changes only the gate test file (blob `18919b8d` identical at R2, G2 and head) and fails at prefix with 1 failed / 61 passed, naming only `intergrax/debug/router.py` and `applications/local_workspace_application/serving/runtime_event_metadata.py`; at head the gate passes. `verify_rw_plan_phase_check3.py --pre-g2` exits 0 at head. The section 12.7 test set fails at head only in `test_debug_api_trace_with_runtime`, `test_post_run_reaches_task_executor` and `test_every_pdc_touched_product_module_maps_to_at_least_one_check`, all three also failing at base `f708701c6`. Ruff is clean on the changed Python files.

Earlier context: independent review of the PR (reviewer session must differ from every implementer session above). Amendment A2 was reviewed CHANGES_REQUIRED before M-002 (PR #927 body); no findings text was found in `gh pr view 927 --comments`, the decision register row E-8(a), `PLAN_T-IGX-152-B.md` or the records they link, so plan section 12 is executed as written, with the execution notes of section 12.9.

Recorded after merge: PR #992 was merged by the Operator (34a8ac0f0) before review-record could run; review-record refuses non-OPEN PRs. The Operator approved recording it in this ticket-only PR (2026-12-06, relayed by the ARCH-FREEZE orchestrator session; English rendering of the Operator words: "I merged #994, (a) I allow it, continue.").

Non-blocking notes:

- The G2 commit message says the application test repairs fix six failures present at the base; at `f708701c6` five tests in `test_runtime_event_metadata.py` fail.
- Those repairs (terminal TaskResult exposure, tenant ids on tenant-scope events) go beyond the plan wording that the test imports the moved functions from the runtime module, but stay inside the section 12.6 write set.

Review: PASS @ 57327b53bb76475f17057418e80c007deaa06d07
Reviewer session: local_fca1db98-aa96-41cb-bffa-b9ac34a9b886

Review: PASS @ aca4c67447601bcd675030eead3fbfe60a613629
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97

Review: PASS @ 1139a04d44b62c48e6ca3a3f4b344f423651d166
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb

Review: PASS @ aeba9791ea3f725e5baeaf758a4d2cd1386dd677
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb

## Scope

Delivery ticket for master-plan node **PT-WF** (WP-12 W3, AR-44): tenant **G-09** fail-closed on harness evaluation wiring (**EX-L-09**), owner-repair batch for FRZ rows in WP-4 section C (OWN/CTR/DOC-05/DEBT/PLG/PRD/SEC-04/TEN families), and Campaign-B-conditional fixes **E2–E4** when B-1 confirms.

Primary write set (from `WP12_TICKETS_DRAFT.md` row PT-WF): `intergrax/applications/_shared/harness_host_runtime.py`, `evaluation_wiring.py`, `intergrax/runtime/execution/runtime.py`, `intergrax/compat/langchain/documents.py`, `intergrax/experiments/workflow.py`, `intergrax/experiments/store.py`, `intergrax/debug/router.py`, plus negative tests and regression nodes defined in the plan.

**Serialization:** overlaps `harness_host_runtime.py` with **PT-FC1** and **T-IGX-051-A (TENANT)** — do not edit that file in parallel with TENANT; coordinate merge order on `development`.

**Train reference:** implementation may mirror `arch-freeze/rw-train` when PT-WF commits land on train; do not merge `rw-train` into `development` without operator mandate.

This scaffold records scope only. No PASS, FRZ promotion, or independent-verification claim.

## Plan digest

Plan digest: cd6f4d97c329553b6272d750483be0f2733c1749233cc8bc9195c71ec506e438

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-043-J.md`](plans/PLAN_T-IGX-043-J.md).

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 2c88a607ada7fece72556d8444d48bdf91625bd1f5bca9aac19ccd34d8a66def

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-043-J, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Legacy approval record (historical, superseded by mandate M-002)

Migrated to mandate `governance/mandates/M-002.yaml` (T-IGX-178-A migration rule, `governance/mandates/README.md`). The last legacy approval was an operator-delegate signature @ 2026-12-05T08:41:18+01:00 (delegate session `local_ddcf54c3-0c4e-4547-8126-cd958d716ebf`, standing delegation record at `73e60377e`); it is historical, not an authorization. The `Plan digest:` line above is a historical record of that approval; under M-002 the plan text at the PR head governs.

Superseded approval (historical; ticket `Plan digest:` line before this signature was `a090ddd27cdb89434f49bb9f1b8bde8220a2ea14cfb45bc10dc8256ceaab4254`): operator-delegate @ 2026-12-04T19:27:29+01:00 | Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556 | Delegate session: local_2ab6fe88-c831-4fa5-a4fc-5fb2cd0d84b7

Superseded approval (historical; ticket `Plan digest:` line before this signature was `3f0265cdddf89229ec4921274e4cce4356574aba9b54cb887a5faf2bf786277d`): operator @ 2026-11-21T12:00:00+01:00 | Approval source: OD-AF-AUTO-03 (autonomy session 2026-11-21); digest verified against canonical plan file.

## Test contract

Defined in the plan (red-first negative tests, regression node list, `uv run python -m scripts.governance.igx_gov ticket` before push). Harness qualification re-run: plan §8.1 — **12 passed** on `test_harness_evaluation_wiring.py` (2026-11-21, `af-dev-pt-wf` @ `bab8114d8`).

## Implementation record (fala B2)

| Step | Evidence |
|------|----------|
| G-09 harness noop | plan §8.1 — **12 passed**; no E2–E4 product paths touched |
| G-09 fala 5 close | plan §8.1 re-run @ `e61e5136a` — **12 passed** (development tor; E2–E4 untouched) |
| E2–E4 | **BLOCKED** on Campaign B-1 (continuation cross-ref plan §8.2) |
| wf-exec doc slice @ `e69e1ff58` | plan §9 — provisional `NT-WF-NEG-E2/3/4-01` anchors in `WF_E2_E4_STATUS.md`; **no** E2–E4 product diff; harness 12 **not** re-run |


## P-R0-6 checkpoint (part 1 closed; part 2 open)

| Slice | Status | Evidence |
|-------|--------|----------|
| **PT-WF F01–F04** (part 1) | **Published** on development @ 2c6d7af1a | Same four paths as candidate 216570370: intergrax/debug/router.py, intergrax/experiments/workflow.py, 	ests/unit/debug/test_wf_debug_tenant_authority.py, 	ests/unit/experiments/test_experiment_workflow.py — not a PASS or FRZ promotion |
| **Part 2** (E2 + owner-repair batch) | **OPEN** | MEP §F E2–E4 and WP-4 owner batch per plan §3; tracks WF_E2_E4_STATUS.md; Campaign B-1 still gates product E2 |

## Out of scope

TENANT **T-IGX-051-A**, FC-1/FC-3 file overlap without declared merge order, `scripts/` and `.github/` unless a later plan amendment names them, FRZ promotion, FCS, merge to `arch-freeze/rw-train`, `ARCH_FREEZE_CLOSED`.

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-1 T-IGX-043-J. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `2c88a607ada7fece72556d8444d48bdf91625bd1f5bca9aac19ccd34d8a66def`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Lifecycle state

in_progress

part 1 (F01–F04) published @ `2c6d7af1a`; part 2 (E2 + owner batch) open; no ticket closure

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

| FRZ row of the RW CODE_FIX inventory | Negative test ids in the RW plan |
|---|---|
| FRZ-BND-06 | NT-BND-06-1 |
| FRZ-OWN-02 | NT-OWN-02-P, NT-OWN-02-1 |
| FRZ-PLG-01 | NT-PLG-01-P, NT-PLG-01-1 |
| FRZ-PLG-02 | NT-PLG-02-P, NT-PLG-02-1, NT-PLG-02-2 |
| FRZ-PLG-06 | NT-PLG-06-P, NT-PLG-06-1 |
| FRZ-PLG-07 | NT-PLG-07-P, NT-PLG-07-1 |
| FRZ-PRD-08 | NT-PRD-08-P, NT-PRD-08-1, NT-PRD-08-2 |
| FRZ-TEN-01 | NT-TEN-01-1, NT-TEN-01-2, NT-WF-A01 |

Planned test files still outside the extracted write set: `tests/unit/applications/test_wf_tenant_evaluation_fail_closed.py`, `tests/unit/architecture/test_rw_gates_contract_census.py`, `tests/unit/architecture/test_rw_gates_plugin_contracts.py`, `tests/unit/architecture/test_rw_gates_production_only_bypass.py`. **AF-W2-CLOSURE-03:** `tests/unit/architecture/test_rw_gates_transport_semantics.py` (NT-BND-06-1) is now declared in `PLAN_T-IGX-043-J.md` §3.1 and the RW plan write set.

FIND-AF2 mapping that names this ticket: FIND-AF2-09.

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

## AF-W3-BATCH-15-19 — residual settlement and additive corrections (2026-11-28)

Actual executor: Codex under the Operator's batch-only commit/push exception. Write set: this checkpoint only. Lifecycle remains **in_progress**; no queue/Nexus product or test edit, plan/digest/approval edit, OP-B settlement, RB2 or independent PASS.

### R3 — exact preceding queue failures

The 14 node IDs were recovered from the preceding `ptwf_queue.log`, not guessed. At execution/end SHA `69815bdcf6382b9a1111125b19cbf9534a95dcda`, **1 passed, 13 failed**. The other 75 green queue nodes were not replayed. Mixed residual log `.tmp/session/codex/af-w3-15-19/residuals/pytest.log`, SHA256 `0e8517c4c26f231d3e516b21058b957d7736b30cfcf25ea5bd171439096ab9dd`, exit **1**.

| Exact node | Expected / target | Actual / exception |
|---|---|---|
| `tests/unit/integrations/providers/message_bus/test_celery.py::test_create_celery_message_bus_uses_injected_app` | isinstance(bus, CeleryTaskQueue) is True | AssertionError: False; got CeleryMessageBusIntegration |
| `tests/unit/integrations/providers/message_bus/test_celery.py::test_register_and_resolve_via_profile` | isinstance(bus, CeleryTaskQueue) is True | AssertionError: False; got CeleryMessageBusIntegration |
| `tests/unit/integrations/providers/message_bus/test_celery.py::test_register_default_integrations_includes_celery` | isinstance(bus, CeleryTaskQueue) is True | AssertionError: False; got CeleryMessageBusIntegration |
| `tests/unit/integrations/providers/message_bus/test_kafka.py::test_create_kafka_message_bus_requires_kv_store` | ValueError matching kv_store | Failed: DID NOT RAISE <class 'ValueError'> |
| `tests/unit/integrations/providers/message_bus/test_rabbitmq.py::test_create_rabbitmq_message_bus_requires_kv_store` | ValueError matching kv_store | Failed: DID NOT RAISE <class 'ValueError'> |
| `tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py::test_concurrent_claim_runs_handler_once` | one successful claim / one handler call | PASSED; preceding failure not reproduced; no product fix |
| `tests/unit/queueing/test_celery_task_queue_purge.py::test_celery_purge_completed_uses_task_index` | SUCCEEDED row; purged == 1; empty index | TypeError: MemoryKV.get() takes 1 positional argument but 3 were given |
| `tests/unit/queueing/worker/test_dispatcher_handler_retry.py::test_dispatcher_retries_on_retryable_handler_error` | registration succeeds; reach retry/hook assertions | TypeError: register_dispatcher_task() missing 2 required keyword-only arguments: 'attempt_lifecycle' and 'execution_terminal' |
| `tests/unit/queueing/worker/test_dispatcher_identity_retry.py::test_celery_dispatcher_bootstrap_receives_celery_transport_ref` | registration succeeds; reach retry/hook assertions | TypeError: register_dispatcher_task() missing 2 required keyword-only arguments: 'attempt_lifecycle' and 'execution_terminal' |
| `tests/unit/queueing/worker/test_dispatcher_rate_limit.py::test_rate_limited_triggers_retry` | registration succeeds; reach retry/hook assertions | TypeError: register_dispatcher_task() missing 2 required keyword-only arguments: 'attempt_lifecycle' and 'execution_terminal' |
| `tests/unit/queueing/worker/test_dispatcher_rate_limit.py::test_rate_limited_retry_applies_jitter` | registration succeeds; reach retry/hook assertions | TypeError: register_dispatcher_task() missing 2 required keyword-only arguments: 'attempt_lifecycle' and 'execution_terminal' |
| `tests/unit/queueing/worker/test_dispatcher_rate_limit.py::test_rate_limit_event_hook_is_emitted` | registration succeeds; reach retry/hook assertions | TypeError: register_dispatcher_task() missing 2 required keyword-only arguments: 'attempt_lifecycle' and 'execution_terminal' |
| `tests/unit/queueing/worker/test_dispatcher_retry.py::test_dispatcher_retries_on_lock_conflict` | registration succeeds; reach retry/hook assertions | TypeError: register_dispatcher_task() missing 2 required keyword-only arguments: 'attempt_lifecycle' and 'execution_terminal' |
| `tests/unit/queueing/worker/test_dispatcher_retry_hook.py::test_dispatcher_calls_retry_hook` | registration succeeds; reach retry/hook assertions | TypeError: register_dispatcher_task() missing 2 required keyword-only arguments: 'attempt_lifecycle' and 'execution_terminal' |

All remaining rows are **UNRESOLVED**: the same node was red in the preceding log, but no isolated pre-batch baseline replay is claimed. Canonical regression/settlement carrier: T-IGX-043-J. The dispatcher's existing implementation Ref is T-IGX-076-A (`980f68df427f8d615e9af5cd34d6aeab0b1e882b`); the provider factory cutover is INT2E (`7aa9cfa18b271fff20a31d320e8a2cd06f3ea43d`). No new fixer scope or owner obligation is assigned. Effect for every remaining row: clean PT-WF regression blocked; independent authorized batch qualification may continue.

### R4 — actual prior app execution and set reconciliation

Correction to NOT_EXECUTED: the completed prior `ptwf_app_other.log` records **793 passed, 16 failed, 6 skipped, 1 xfailed**, exit 1; SHA256 `b0a27485f52e8dff127e15ff55a6fdf0aec26cde4b2b71021411caecce074645`. The log does not embed its execution SHA; none is fabricated from its timestamp or the older checkpoint.

Reconstruction uses canonical T-IGX-043-J regression paths, `governance/tickets/plans/regression_scope_fc3_bundle.txt`, and the prior 145-path inventory. Collection resolves **1312 historical node IDs**, exactly matching the prior slices (407 hosting + 89 queue + 816 app/other); **missing authorized node-ID set = empty**. `git diff --quiet b6ed56d138a85a6472e07127da35fcebfe3dbe28 a10324df78fa0b0749c35c03f3e7f7404560001c -- <the prior 145 selected paths>` exits **0**. This establishes selected test-file identity for reconstruction, not platform semantic parity.

Current replay: **15 failed, 92 passed, 1275 deselected**, exit **1**, execution SHA `a10324df78fa0b0749c35c03f3e7f7404560001c`, end SHA `57e8bf769a53c2858b49a48702103c0855625f67`. Log `.tmp/session/codex/af-w3-15-19/ptwf-trust-g02/pytest.log`, SHA256 `e475a385fedec95bc97df9abeb1bf8a2a0c4aba15a9cfd1b6395c301b6134ccb`. Passes: mandatory current TRUST (80), existing PT-G02 presence tests (9), FastAPI-MCP dependency replay (2), preceding hung-server failure (1).

`tests/unit/applications/test_mcp_catalog_e2e_hung_server_qualification.py::test_tl11_e2e_reconnect_after_catalog_timeout_fresh_session` now passes without a product fix. No replay of the 404 green hosting or 60 focused tests. Nineteen historical app greens overlap TASK-10's mandatory current TRUST replay; two more were replayed for the relevant `b58ee1380cfeb2dd7d3b783a72a111931de86a4a` FastAPI dependency delta. The other 772 app greens were reused; no blanket 793-node replay.

| Exact remaining app/other node | Expected / target | Actual / exception |
|---|---|---|
| `tests/unit/applications/local_workspace_application/test_lkw_background_worker_queue_dependencies.py::test_worker_wiring_uses_canonical_queue_execution_dependencies` | valid host projection, then dependency assertions | local_workspace_application.host.host_runtime_composition.LocalWorkspaceHostRuntimeAuthorityError: local_workspace_host_tenant_authority_missing |
| `tests/unit/applications/local_workspace_application/test_lkw_background_worker_queue_dependencies.py::test_worker_wiring_does_not_create_lkw_specific_causal_store` | valid host projection, then dependency assertions | local_workspace_application.host.host_runtime_composition.LocalWorkspaceHostRuntimeAuthorityError: local_workspace_host_tenant_authority_missing |
| `tests/unit/applications/local_workspace_application/test_lkw_background_worker_queue_dependencies.py::test_worker_wiring_fails_closed_when_platform_queue_dependencies_missing` | valid host projection, then dependency assertions | local_workspace_application.host.host_runtime_composition.LocalWorkspaceHostRuntimeAuthorityError: local_workspace_host_tenant_authority_missing |
| `tests/unit/applications/test_host_queue_execution_wiring.py::test_resolve_host_queue_execution_dependencies_requires_platform_storage` | reach storage acceptance/refusal assertions | intergrax.integrations.contracts.base.IntegrationConfigurationError: vector_store 'inmemory' has catalog status beta; strict host composition requires IntegrationStatus.STABLE |
| `tests/unit/applications/test_host_queue_execution_wiring.py::test_resolve_host_queue_execution_dependencies_accepts_direct_distributed_kv_store` | reach storage acceptance/refusal assertions | intergrax.integrations.contracts.base.IntegrationConfigurationError: vector_store 'inmemory' has catalog status beta; strict host composition requires IntegrationStatus.STABLE |
| `tests/unit/applications/test_host_queue_execution_wiring.py::test_resolve_host_queue_execution_dependencies_accepts_distributed_kv_store_provider` | reach storage acceptance/refusal assertions | intergrax.integrations.contracts.base.IntegrationConfigurationError: vector_store 'inmemory' has catalog status beta; strict host composition requires IntegrationStatus.STABLE |
| `tests/unit/applications/test_host_queue_execution_wiring.py::test_resolve_host_queue_execution_dependencies_rejects_provider_with_non_kv_store` | reach storage acceptance/refusal assertions | intergrax.integrations.contracts.base.IntegrationConfigurationError: vector_store 'inmemory' has catalog status beta; strict host composition requires IntegrationStatus.STABLE |
| `tests/unit/applications/test_host_queue_execution_wiring.py::test_resolve_host_queue_execution_dependencies_rejects_unrelated_capability` | reach storage acceptance/refusal assertions | intergrax.integrations.contracts.base.IntegrationConfigurationError: vector_store 'inmemory' has catalog status beta; strict host composition requires IntegrationStatus.STABLE |
| `tests/unit/applications/test_host_queue_execution_wiring.py::test_resolve_host_queue_execution_dependencies_wires_platform_storage` | reach storage acceptance/refusal assertions | intergrax.integrations.contracts.base.IntegrationConfigurationError: vector_store 'inmemory' has catalog status beta; strict host composition requires IntegrationStatus.STABLE |
| `tests/unit/applications/test_http_canonical_execution.py::test_http_root_uses_canonical_execution_facade[dispute_sim]` | facade spy/count accepts the canonical call | TypeError: test_http_root_uses_canonical_execution_facade.<locals>._spy_execute() got an unexpected keyword argument 'held_root_capacity_permit' |
| `tests/unit/applications/test_http_canonical_execution.py::test_http_root_uses_canonical_execution_facade[research]` | valid tenant_id/user_id request, then execution assertions | ValidationError: ResearchRunRequestV1 requires tenant_id and user_id; fixture supplies only message |
| `tests/unit/applications/test_http_canonical_execution.py::test_http_request_produces_single_root_execution_invocation[dispute_sim]` | facade spy/count accepts the canonical call | TypeError: test_http_request_produces_single_root_execution_invocation.<locals>._count_facade_execute() got an unexpected keyword argument 'held_root_capacity_permit' |
| `tests/unit/applications/test_http_canonical_execution.py::test_http_request_produces_single_root_execution_invocation[research]` | valid tenant_id/user_id request, then execution assertions | ValidationError: ResearchRunRequestV1 requires tenant_id and user_id; fixture supplies only message |
| `tests/unit/applications/test_http_canonical_execution.py::test_http_reaches_strategy_router_with_expected_capability[research]` | valid tenant_id/user_id request, then execution assertions | ValidationError: ResearchRunRequestV1 requires tenant_id and user_id; fixture supplies only message |
| `tests/unit/runtime/execution/test_execution_runtime.py::test_resume_root_execution_id_matches_identity_through_lifecycle` | resume retains original root execution id | intergrax.runtime.long_running.checkpoint_resume_validation.CheckpointResumeValidationError: checkpoint task_snapshot is empty |

Each app failure remains **UNRESOLVED**, without a controlled baseline replay; canonical regression/settlement carrier T-IGX-043-J. Repair ownership is not expanded. Effect: clean PT-WF regression remains blocked, independently of SUPPLY/TRUST. Historical app execution-SHA metadata remains an explicit evidence gap.

### R5 — ancestry correction record

At fixed HEAD snapshot `57e8bf769a53c2858b49a48702103c0855625f67`, direct full-SHA resolution and `git merge-base --is-ancestor <full SHA> <snapshot>` give:

| Full SHA | is-ancestor exit | Disposition |
|---|---|---|
| `2c6d7af1a0ab1c05efeb99adbde2e47166439cf4` | 0 | ancestor |
| `c945260f909a7035c09205c1db38f95204e1ac04` | 1 | not an ancestor; no semantic-parity claim |
| `df2b99c67dbf61e2fc52500f20449ef49dce6b82` | 1 | not an ancestor; no semantic-parity claim |

This additive correction supersedes reliance on the preceding blanket ancestor assertion and unsupported semantic-parity wording for `c945260f` / `df2b99c6`; the historical statements remain visible. No code-parity evidence for those two commits is asserted.

Additional integrity finding: current PLAN_T-IGX-043-J digest `2c88a607ada7fece72556d8444d48bdf91625bd1f5bca9aac19ccd34d8a66def` differs from stored `3f0265cdddf89229ec4921274e4cce4356574aba9b54cb887a5faf2bf786277d`. Neither digest nor approval is edited. E2–E4 and absent owner gates remain open under existing binding triggers; no waiver.

Mechanical encoding recovery: two pre-existing standalone Windows-1252 em-dash bytes were normalized to UTF-8 before adding this checkpoint. All historical wording is retained. Raw pre-edit bytes are preserved at `.tmp/session/codex/af-w3-15-19/T-IGX-043-J.before-encoding-recovery.bin`, SHA256 `fd41a14e7c349c681fb5c294fec93735a9439857c0c45e43a8e184c8af276ce5`.

## AF-W3-BATCH-12-14 — qualification & owner-repair inventory (2026-11-28)

Session: `INTEGRAX | ARCH-FREEZE | W3 | ENT-FC1-WF | AF-W3-BATCH-12-14`. Write set: this checkpoint only (`PRODUCT_CODE_CHANGES: NONE`).

**G-09:** `test_harness_evaluation_wiring.py` + tenant/debug/experiment focused files — **60 passed** @ `2f8ec5dd5` (log sha256 `b641b1d2…`). Ancestry: `2c6d7af1a`, `c945260f`, `df2b99c6` are ancestors of `development` HEAD (verified).

**FRZ-BND-06 / NT-BND-06-1:** `tests/unit/architecture/test_rw_gates_transport_semantics.py` — **ABSENT**; **EVIDENCE_MISSING** (OP-B unchanged).

**E2–E4:** Campaign B-1 trigger not binding for new product edits — **BLOCKED** (provisional anchors green: `test_inference_root_runtime_binds_identity_authority_budget`, `test_from_langchain_rejects_missing_tenant`, `test_experiment_session_echo_workflow` in focused batch).

**Owner rows (execution snapshot):** probes in `test_nt_plg_red_first_probes.py`, `test_nt_ten_red_first_probes.py`, `test_nt_ent_iso_red_first_probes.py` — see batch report; FRZ-PLG-07 / FRZ-PRD-08 remain **RED_FIRST_OUT**; gate files `test_rw_gates_*.py` largely absent from repo.

**Consolidated regression:** rw_plan **145** paths deduped (+ fc3 bundle); hosting/queue/application slices executed under pytest lock (logs under `.tmp/session/af-w3-batch-12-14/`). Lifecycle **in_progress** (owner gate files + E2–E4 product slices open). No independent PASS.

**Regression slices @ HEAD `b6ed56d138a85a6472e07127da35fcebfe3dbe28`:** hosting **404 passed, 3 skipped** (exit 0); queue **75 passed, 14 failed** (exit 1; dispatcher rate-limit/retry nodes); app/other batch **NOT_EXECUTED** (pytest lock contention — long-running slice). Ancestry: `2c6d7af1a` ancestor=0; `c945260f`/`df2b99c6` **not** ancestors (semantic parity only, not fabricated).

**Governance @ batch close:** phase_check3 **0**; pre-g2 **1** (11 OP-B); traceability **0**; igx_gov ticket — **FAIL** locally when `uv` absent from subprocess PATH (same class as ENT `test_run_qual_wave`).

## Verification record (2026-12-04, signed digest a090ddd2, pin c00f1b4cad2d2634dd64719170f2d990dbc42047)

No product edit: every node of plan sections 7.1, 7.3 and 7.5 is green at the pin.

Results at the pin:

| Run | Result |
|-----|--------|
| Plan verification run (`final.log`) | 159 passed |
| FC-3 bundle, plan section 7.2, extras `dev-ci`, `dev-ci-rag`, `llm-ollama` (`fc3.log`) | 372 passed, 3 skipped |
| Campaign B tracked negatives, T-IGX-065-A plan section 6 command 2 | 45 passed, 2 failed |

The two tracked-negative failures are pre-existing and sit in the T-IGX-043-A file `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py`, which this branch does not change:

- `test_tier2_build_context_takes_posture_from_the_host` fails: the strict external contractor agent raises without a materialization binding.
- `test_injected_human_decision_store_reaches_tool_wiring_context` times out after 300 s as a tracked target: the Python process hangs on exit. The cause of the hang is not diagnosed.
- Run alone, the whole file gives 8 passed, 2 failed (the first node above and `test_strict_tier2_context_without_host_admission_configuration_fails_closed`), then the process hangs on exit.

Owner, reported as T-IGX-065-A plan section 6 requires: T-IGX-043-A, PT-Q02 remediation. Nothing was repaired, skipped or removed from the matrix here.

Red-first (plan section 7.5, assertion failures at the prefix, green with the same node ids at the pin). Logs are session artifacts under `.tmp/session/af-impl-gates/` of the `af-impl-gates` worktree:

| Log | Run | sha256 |
|-----|-----|--------|
| `red-wfta.log` | NT-WF-TA-01..05 at prefix `6e4017c86c8b1ca3ade3853793dbb48a9eabecb2`: 5 failed (`200 == 403`, `404 == 403`, `ValueError` not raised) | `989c41fcd5fb0f47e7352051e2354cde825d46ef2a65e5f3edbb053c322f4dab` |
| `red-g09.log` | NT-WF-G09-01 and -03 at prefix `3497faa58d21095e1ac6dbec1dad0edfbd571c60`: 1 failed (-01), 1 passed (-03) | `827a8a53892cb3ac55ed42b33a45f530c88f96b88a3a3ff4a7e22da446e512b7` |
| `green-pin.log` | the same node ids at the pin (with the NT-REG-09-2 file): 12 passed | `98fa42afca4507e6b0f52ac256ea2ca502bccd8ec454df318cae9c37281d2113` |

NT-WF-G09-01 fails on its assertion at the prefix, not on collection or import (2 items collected):

```text
>       assert not result.valid
E       assert not True
E        +  where True = EvaluationAssemblyValidationResult(valid=True, errors=()).valid
tests\unit\applications\test_harness_evaluation_wiring.py:112: AssertionError
```

NT-WF-G09-03 passes at that prefix, so it carries no red-first claim.

Not covered and unchanged: FRZ-BND-06 and the other rows of plan section 4.2. No FRZ, G2 or G6 claim.

## Planned-test reconciliation (2026-12-07)

- `test_wf_tenant_evaluation_fail_closed.py` (NT-WF-A01..A04): written. `test_ten_04b`/`04d` covered only blank observation ids and a STRICT host with no tenant argument; the new file adds `test_fail_closed_host_without_tenant_refused` (None, empty, blank x STRICT, PRODUCT). Red evidence: with the G-09 guard disabled the two `None` cases fail; guard restored, 7 passed. No product change.
- Open clause: "an observation without tenant_id is rejected". The base model accepts `None`; a tenant-scoped registry stamps the host tenant (`test_observation_without_tenant_is_bound_to_host_tenant`). Isolation holds, literal rejection is not claimed.
- `test_wf_fail_closed.py`: not decided. No `rw_plan.v1.json` node names it; plan 4.2 lists it as the not-started owner-repair batch.
- The three RW gate files are settled in the section below.

## RW gate tests (2026-12-07)

| NT | Result |
|----|--------|
| NT-OWN-02-1 | `test_rw_gates_contract_census.py`. New duplicate contracts (same annotated field set) fail. 111 pre-existing groups are frozen as unratified in `rw_gates_contract_census_unratified.txt`; ratifying them stays open (PT-Q05). |
| NT-PLG-01-1 | Superseded: `tests/qualification/pdc_x/d5/test_d5_evaluators.py::test_r005_duplicate_and_non_contract_registration_rejected`. |
| NT-PLG-02-1 | Superseded: `tests/unit/rag/test_rag_plugin_discovery.py::test_external_chunker_entry_point_uses_normal_splitter_and_profile`. |
| NT-PLG-02-2 | `test_rw_gates_plugin_contracts.py`. |
| NT-PLG-06-1 | Same file. Six integration directories are outside the `layout` map and named in the test; there is no separate MCP package tree. |
| NT-PLG-07-1 | Same file. Product fix: `build_registry_from_profile` accepted tools beyond the bundle manifest; it now refuses them. |
| NT-PRD-08-1 | `test_rw_gates_production_only_bypass.py`. Product fix: `validate_context_plugin_ids` only warned in production mode; it now raises. |
| NT-PRD-08-2 | Uncovered, not written. No legacy PIS CREATE provenance / history-admission contract exists in code (checklist: direction ratified, authority inventory pending). Needs that contract design first. |

## Closure review (ARCH-FREEZE W3)

Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Scope and residuals: FRZ-BND-06 slice only; part 2 stays open. No FRZ, G2 or G6 claim.
