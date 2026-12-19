# K1-A plan: runtime execution, effects, queue, recovery

## Context

AF-CLOSE lane K1-A (master plan section 5, K1). Planning only. Implementation starts after the SCOPE gate and `GO K1-A`, in a dedicated worktree. Base read: `development` 646e63953. Static analysis plus the saved gate log `.tmp/session/af-g/gate-unit-4.log` (gate at bea81c492: 545 failed, 25 errors). No pytest was run in this session.

Result:
- The four 076-A package G clusters are **test drift**. No product change is needed. Production code is fail-closed by design. Tests must follow it, not the reverse.
- The invoker decorator fix is excluded (K0.1).
- The real product work left is in three places: schedule-store ports, identity at three enqueue sites, and the drain controller that no product host constructs.

This file is at the plan-mode path. Master plan section 4 names `agent-env/plans/af-close/K1-A.md`; the orchestrator may copy it there.

## Common lane rules

- One ticket per batch (T-IGX-078+, numbers assigned by the orchestrator). `Ref:` trailer. Worktree `D:\Projekty\_wt\intergrax\<slug>`.
- One `uv run pytest` per batch, under `D:/Projekty/_wt/_locks/pytest.lock`. Then `uv run python -m scripts.governance.igx_gov ticket` (add `--profile smoke` for B5-B7) and `verify_plan_approval.py`.
- No weakened or removed assertion, no skip or xfail, no new `no_ci`. No FRZ row marked PASS.
- B1-B4: nothing under `intergrax/`, `agents/`, `applications/` changes. If a product defect shows, report `BLOCKED:` with it.
- Memory note: product-path edits break IIAC activation until the RB-2 rebind (after G2). This is expected for B5-B7; do not rebind.

Order: B1, B2, B3 (independent) -> B4 (after K0.1) -> B5 -> B6 -> B7. B1-B4 can share one writer slot in sequence.

## B1 (slug `k1a-ucl-own`): UCL ownership test drift

**Root cause.** `intergrax/runtime/context_lifecycle/repository.py:514-558` requires keyword `ownership: UclArtifactOwnershipScope` on `lookup`, `try_acquire_creation_reservation` and `wait_for_artifact_or_reservation_change` (introduced by 8552029bd). Production callers pass it (`runtime/nexus/context/ucl_orchestration.py:349-355`, `runtime/token_optimization/durable_compaction_candidate.py:672-677`). Two test files do not.

**Write set**
- `tests/unit/runtime/context_lifecycle/test_in_memory_repository_concurrency.py` (calls at 68-306; lookup 134)
- `tests/unit/runtime/nexus/session/test_context_revision_activation.py` (`_prepared` :54, `_persist_artifact` :146)

Reuse `_ownership_scope(key)` from the sibling `test_in_memory_repository.py`.

**Test:** `uv run pytest tests/unit/runtime/context_lifecycle tests/unit/runtime/nexus/session/test_context_revision_activation.py`

**Acceptance:** the 25 failing gate nodes (13 + 12) pass; concurrency assertions unchanged. The second file may show more drift after :54; fix it only if it is test-side.

## B2 (slug `k1a-loop-sig`): NexusLoop contract drift

| Nodes | Cause | Fix |
|---|---|---|
| 6 | `_finish_task` requires `runtime_event_metric_scope` (`runtime/nexus/nexus_loop.py:945-957`; 39265e263, be1b8df82, c90c3edcf). `test_p0c6_terminal_outcome_convergence.py:458` omits it. The other two callers already pass it. | `open_runtime_event_metric_scope_for_tests(task_id=, run_id=)`, same use and cleanup as `test_g3b_governance_coverage.py:296` |
| 2 | `handle_task(task, *, run_id, attempt_id=None)` needs an active execution identity with the same `run_id` (`nexus_loop.py:819-833`). `test_hook_parity_b06.py:44,87` passes neither. | `canonical_governed_execution_scope(seed, governance_tenant_id=, governance_principal_id=)` (`testing_support/builder.py:691`), `bind_active_execution_authority`, pass `run_id` |
| 2 | `test_nexus_loop_finalization_hook_failure.py:67,110` opens the scope without governance ids. `EchoAgent` runs through `run_acp_session`, which calls `resolve_agentic_pre_model_scope` unconditionally (`intergrax/agents/authoring/acp_run.py:433`); it raises (`runtime/policy/pre_model_principal.py:87`), so the task ends FAILED (:79, :122). Static result; the batch pytest confirms it. | pass `governance_tenant_id="t1"`, `governance_principal_id="u1"` |

**Write set:** `tests/unit/runtime/execution/test_p0c6_terminal_outcome_convergence.py`, `tests/unit/runtime/hooks/test_hook_parity_b06.py`, `tests/unit/runtime/nexus/test_nexus_loop_finalization_hook_failure.py`.

**Test:** `uv run pytest <the three files>`

**Acceptance:** 10 nodes pass; every hook, event and terminal-state assertion unchanged. If the finalization pair still fails with identity bound: `BLOCKED:` with the traceback.

## B3 (slug `k1a-worker-dur`): worker durability architecture test

**Root cause** (`tests/unit/runtime/architecture/test_gr10_r12_r2_worker_continuation_durability_mode.py`, 7 nodes):
- 6 NameError (:84-148): missing import of `REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION` (`testing_support/reference_root_execution_authority_admission.py:11`; broken by c6f97c22b, which also left bad indentation).
- 1 stale AST check (:56-70): it wants `NexusLoop(` in `runtime/task/nexus_worker_execution.py`. Ownership moved: worker (~:123-152) -> `build_worker_host_task_execution_from_registry(..., production_mode=)` -> `runtime/execution/worker_host_task_execution_composition.py:53,91` -> `runtime/execution/environment_orchestration_materialization.py:62` (`production_mode=spec.production_mode`).

**Fix:** add the import; retarget the AST check to assert `production_mode` forwarding at each of the three hops, and keep the assertion that the worker does not hardcode it. Check that a mutation (dropped forwarding) would fail it.

**Write set:** that file only. **Test:** `uv run pytest <file>`. **Acceptance:** 7 nodes pass; the check is at least as strict as before.

## B4 (slug `k1a-gov-ident`): governance identity fixtures. After K0.1

**Root cause.** PRE_MODEL (`pre_model_principal.py:67-89`) and the tool side-effect path (`runtime/nexus/tools/tool_invocation_inner_governance.py:49`, `tool_invocation_meaningful_side_effect.py:41`; `runtime/governance/active_execution_governance_identity.py:57-60`) require a bound identity (612cdfb7a, ca6ae4126, 7a096e2bb). Production binds it only in `runtime/execution/runtime.py` (~:489-501). Older tests bind nothing. The docstring at `pre_model_principal.py:74` ("or harness projection") is stale; leave it (product path, out of this batch).

**Write set and counts**
- New or extended `tests/unit/agents/conftest.py`: move the **non-autouse** `bound_governance_identity` fixture up from `tests/unit/agents/authoring/conftest.py`.
- PRE_MODEL, 15 gate nodes, in `tests/unit/agents/`: `fleet/test_pilot_migration.py` 3, `fleet/test_product_migration.py` 5, `fleet/test_remaining_migration.py` 3, `test_acp_shadow_workspace_propagation.py` 2, `test_runtime_request_bridge.py` 2.
- KR-04, 7 `no_ci` nodes, in `tests/unit/agents/`: `test_acp_token_budget_enforcement.py` 2, `_reactions` 3, `_usage_metering` 2.
- Tool path, 7 gate nodes: `tests/unit/runtime/architecture/test_ee_b3_c_hitl_misuse_abuse.py` 1, `tests/unit/runtime/nexus/tools/test_declarative_hitl_acceptance.py` 2, `tests/unit/runtime/policy/test_declarative_policy_e2e.py` 3, `tests/unit/runtime/tools/test_idempotent_invoker.py` 1.

Identity values must match the request under test (the projection check rejects a mismatch). Use `canonical_governed_execution_scope` or `canonical_agent_run_smoke_scope` (`intergrax/dev_support/execution_identity_scope.py`) where a test already opens a scope. Bind identity only; do **not** copy the patch of `require_meaningful_side_effect_authorization` from `test_tools_side_effect_safety.py:101`. The tool nodes can show further failures once K0.1 lands; keep test-side ones, report product ones.

**Test:** one `uv run pytest` over those 12 test files plus `tests/qualification/pdc_x/d1_repair/test_d1_repair_acp_identity_gate.py` (no `-m` filter, so `no_ci` nodes run).

**Acceptance:** 15 + 7 + 7 nodes pass; the unbound-identity gate test still passes (fail-closed proof); no autouse binding.

**KR-04 register:** `known_red_register.v1.json` lists cause "UNKNOWN" and a wrong `file_scope` (`runtime/policy/...`). K1-A supplies cause and evidence; the register edit belongs to its owner (T-AF2-RW-GATES / K1-F).

## B5 (slug `k1a-sched-port`): UNCERTAIN schedule ports (PDC-D7-R015, Q-RC-01). Product

**Root cause.** Three things are missing, not one:
1. SQLite and PostgreSQL stores do not implement `UncertainScheduleSource` (`runtime/long_running/uncertain_reconciler.py:26-28, 70-84`); `ScheduledResumePersistence` (`scheduled_resume.py:97-142`) has no listing by status and no resolve.
2. No product class implements `UncertainExecutionEvidence` (:87-93).
3. `runtime/long_running/wiring.py:46-70` builds `LongRunningScheduler` without `uncertain_reconciler` (`scheduler.py:94,190-194`); only the test constructs a reconciler.

**Step 0 (stop gate).** `_classify` (:213-226) resolves nothing unless the attempt count is observed. `ScheduledResume` (`scheduled_resume.py:72-84`) has `task_id` but no `run_id`; the lineage query `list_attempts_for_run` is keyed by run. Find an existing authority that maps (tenant, task) to attempts (`contracts/attempt_lifecycle.py:57`, `runtime/execution/lineage/persistence.py:450`, checkpoint behind `resume_token`). If none exists: `ESCALATION: unplanned architecture`. Do not add a store, and never return 0 for "unknown".

**Design**
- Both stores: `list_uncertain(limit)` oldest first. A quarantined malformed row (it fails `_row_to_scheduled_resume`, `store.py:827`, PG :752) is logged and skipped, and must not consume the limit or poison the batch.
- `resolve_uncertain`: one fenced update (`status=uncertain AND fence=expected`). `EXECUTION_PROVEN` -> completed; `NOT_STARTED_PROVEN` -> pending, owner and lease cleared. Keep fence handling consistent with `claim_due` (`store.py:489-580`, PG :436-525) so a stale owner cannot complete the row.
- New `runtime/long_running/uncertain_evidence.py`: terminal from `get_terminal_record` (`store.py:194`, PG :186); a failed or ambiguous read returns `None`.
- `wiring.py`: construct and pass the reconciler. Update the module docstring limit.

**Write set:** `intergrax/runtime/long_running/{store.py, postgresql_task_checkpoint_store.py, uncertain_evidence.py, wiring.py, uncertain_reconciler.py}`; new `tests/unit/runtime/long_running/test_uncertain_schedule_store_port.py`; extend `test_postgresql_task_checkpoint_store_contract.py`.

**Test:** `uv run pytest tests/unit/runtime/long_running`

**Acceptance:** one port contract suite passes on SQLite and on the PG contract double: ordering, limit with malformed rows, stale fence refused, second resolve is a no-op, exactly one redrive; tenant isolation in evidence reads; wired host proven by a test through `wire_long_running_scheduler_with_host_execution`. A live PostgreSQL proof is not claimed (K1-F L3 row).

## B6 (slug `k1a-enq-ident`): identity at three enqueue sites (Q-RC-04, PDC-D7-R016). Product

**Root cause.** `TaskRequest.identity` is optional (`queueing/contracts/task_queue.py:142-160`) and three producers never set it; 051-E covered only its own two sites.

Rule (ADR-PDC-07): carry the identity the caller already holds and validated; never mint one, never take it from tool parameters. Pattern: `intergrax/memory/retention_sweep.py:250-278`, LKW `background_ingest/worker_handler.py:97-112`.

| Site | Design |
|---|---|
| `runtime/task/queued_host_task_execution_adapter.py:56-63` | Carry `run_id`, plus attempt/execution ids only from a bound active execution identity with the same `run_id`. `fastapi_core.execution.models.ExecutionRequest` (:10-17) has no canonical ids; **no contract change** here. Do not map `user_id` to `principal_id` without an authority. |
| `runtime/vendor_knowledge/sync_jobs.py:148-242` | Optional `identity` passthrough on `enqueue_job` and the four `enqueue_*`. Pass it from `sync_task.py:458-486`, `sync_worker.py:152`, `sync_runtime.py:281` wherever an identity is held. |
| `tools/providers/message_bus/service.py:46-59` | Source: the governed execution's active identity, only if it matches `params.tenant_id` and `run_id`; mismatch fails closed; no active execution -> `identity=None`. |

**Step 0:** check what consumers do with a partial identity (`has_canonical_execution_ids()` false). If a consumer needs canonical ids that no caller holds, report the residual; a contract change goes to K1-B.

**Write set:** those three files plus `sync_task.py`, `sync_worker.py`, `sync_runtime.py`; `tests/unit/queueing/test_rw_recovery_producer_identity.py` (move the three sites to `ADOPTED_ENQUEUE_SITES`; add the `gate` marker). `queue_worker_wiring.py` is **not** edited.

**Test:** `uv run pytest tests/unit/queueing tests/unit/runtime/vendor_knowledge tests/integration/applications/test_unified_execution_entry_j3.py applications/local_workspace_application/tests/background_ingest`

**Acceptance:** residual tuple empty; per site a behaviour test (held identity arrives unchanged; none held -> none minted; mismatch refused). A bare `identity=None` passthrough with no caller supplying it does not close a site: list such callers as residual.

## B7 (slug `k1a-drain-wire`): compose the drain controller (Q-RC-03; EX-D4-01, EX-D7-01). Product

**Root cause.** 051-E shipped `BackgroundActiveWorkController` (`intergrax/background_tasks/active_work.py:39`), the runner seam (`hosting/runner.py:198,314-337`) and `QueueWorkerWiring.active_work_sources`. No product code constructs the controller or passes `active_work_controller_factory` (only `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py:353`). `PLAN_T-IGX-051-E.md` section 5 left composition in `vendor_knowledge/sync_runtime.py` and LKW `workspaces/sync_runtime.py` as a follow-up. Without it the engine records the drain phases SKIPPED (`hosting/shutdown.py:260-343`).

**Step 0:** list the product compositions that run a queue consumer and call the hosted runner. If none can pass a factory without a new hosting concept: `ESCALATION: unplanned architecture`.

**Write set (confirm in step 0):** `intergrax/runtime/vendor_knowledge/sync_runtime.py` (serialized after B6), `applications/local_workspace_application/workspaces/sync_runtime.py` and the one host bootstrap that calls the runner; tests next to them. Name `queue_worker_wiring.py` only if needed (hotspot).

**Test:** one `uv run pytest` over `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py`, `tests/unit/runtime/vendor_knowledge`, `tests/qualification/pdc_x/xd/test_xd_05_host_background.py` and the new composition test.

**Acceptance:** a product composition test shows STOP_INTAKE and DRAIN executed, not SKIPPED, and no preemption claim. Re-pointing XD-05 (Q-RC-05) stays out.

## Verification-only (no ticket, no write set): 051-D and 051-E rows

- `rw_plan.v1.json` has 051-D rows only for FRZ-CTR-01, -02, -06 (regression `ENT-A-CTR-01..03`, `tests/qualification/ent_audit_x/acceptance/`) and no 051-E rows. 051-D (PR #670) and 051-E (PR #674; Part D by EC-V7-A, ec89a1df8) are in HEAD.
- After B7, run once: `uv run pytest tests/qualification/ent_audit_x/acceptance -k ent_a_ctr`. If 01-03 are red, report it; contract fixes are coordinated with K1-B.
- Write an evidence table `.tmp/session/arch-freeze/close/k1a-find-af2-12.md`: each EX / D3-R / D7-R id in FIND-AF2-12 (gap register :45) -> merged commit, test, or open residual. D3-R018 belongs to RW-SUPPLY (Q-RUN-01). The lane closes no finding: closure is only by independent acceptance at the FREEZE SHA.
- 051-D lifecycle still says `plan_approved`: hand to K0.3.
- G-20: done as a process-local cap (051-E Part F). After B5 the durable "park in UNCERTAIN" option exists, but changing the cap is not in this lane.

## FRZ rows served

No batch closes a row. Rows close only by independent acceptance at the FREEZE SHA. Status authority is `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`.

| Batch | Evidence for |
|---|---|
| B1-B4 | FRZ-FRZ-03 (mandatory qualification suite green), input to G2.1 |
| B5 | PDC-D7-R015 / FIND-AF2-12; FRZ-REC-01, -03 already PASS, so regression only |
| B6 | PDC-D7-R016 / EX-D7-03; no verified FRZ mapping |
| B7 | EX-D7-01 and EX-D4-01 -> FRZ-REL-04 (OPEN) |
| Verification | FRZ-CTR-01, -02, -06; FIND-AF2-12 refs behind FRZ-REL-01, -06, FRZ-CTR-06 (all OPEN) |

FRZ-REL-02, -03, -05, -07..-11 have no K1-A batch. K0.4 must confirm their owner.

## Dependencies on other lanes

- **K0.1:** before B4 (tool nodes go through `RuntimeToolInvoker`, `invoker.py`). It also adds `gate` markers to 13 package A-F test files: do not touch them before it merges.
- **K0.4:** the WORKLIST must not assign these clusters or files twice.
- **K1-B:** any change to `contracts/`, `queueing/contracts/` or `ExecutionRequest`; ENT-A-CTR reds; FIND-AF2-01 import moves can touch `wiring.py` and `queue_worker_wiring.py` call sites. K1-A edits no import boundary.
- **K1-C:** FIND-AF2-11 (see question 1).
- **K1-F:** gets these non-K1-A agent failures: `persistence/test_catalog_declarative_invoker` (recheck after K0.1), `readiness/test_section_40_12_checklist`, `test_boundary_demo_skill_resolution`, `test_reference_harness_strict` (2; `dependency_attempt_boundary_composition.py:36`). Also the KR-04 register edit and live PostgreSQL proof.

## Write-set overlaps to avoid

| File | Other writer | Rule |
|---|---|---|
| `long_running/postgresql_task_checkpoint_store.py` | PT-WB (043-*, K1-E; conditional path) | never parallel; B5 first or rebase after PT-WB |
| `applications/_shared/queue_worker_wiring.py` | 043-B -> 051-E hotspot, K1-B | B6 does not edit; B7 only if named |
| `known_red_register.v1.json`, gap register | K1-F, RW-GATES, K0.3 | K1-A does not edit |
| `tests/unit/agents/**` | K1-F | K1-A owns only the B4 files and `conftest.py` |
| `invoker.py` | K0.1 | not edited |
| `vendor_knowledge/sync_runtime.py` | B6 and B7 | serialize |

## Ticket draft (per batch)

```text
# T-IGX-<NN>-A: AF-CLOSE K1-A <batch title>
## Scope        <batch root cause, design, write set>
## Plan digest  <digest of this plan>
## Approved     Approved: <operator or delegate> @ <ISO time>  (Delegation, Delegate session, Implementer session)
## Test contract  <the batch pytest command and acceptance>
## Out of scope   invoker decorator fix (K0.1); contract changes (K1-B); registers; FRZ status; new stores, queues or vendors
## Lifecycle state  plan_approved
```

## Risks

- B1, B2, B4: later assertions can show more drift once the first error is gone. Test-side stays in the batch; product defects are reported.
- B5 step 0 can end in escalation (no task -> attempts authority). Then ship nothing partial that looks closed; PDC-D7-R015 stays PARTIAL.
- B5-B7 change product paths: they must land before G2 (D-1) and they move the IIAC and EBH-7 pins.
- Node counts come from the gate at bea81c492; re-count at the lane base.

## Verification of the lane

Per batch: the one pytest command, `igx_gov ticket` (smoke for B5-B7), `verify_plan_approval.py`, independent REVIEW_PASS. Lane end: the listed cluster nodes are absent from the G2.1 full unit gate (`-m "gate and not no_ci"`); the 7 KR-04 nodes are proven by the B4 command because the gate excludes `no_ci`.

## Orchestrator answers (plan accepted as a wave-2 draft)

Source: AF-CLOSE orchestrator session. Hold: no implementation until `GO K1-A`, which follows the SCOPE gate (GA.3).

1. FIND-AF2-11 moves to K1-C. K1-A is listed in `touches` only. No K1-A batch.
2. Counts accepted: 25 ownership-keyword nodes; KR-04 family 7 `no_ci` + 22 gate nodes.
3. **Decided** (DW0-01 option A, Operator, 2026-11-26; record `.tmp/session/arch-freeze/close/OP-A_RECORD.md`). It replaces the 051-E defaults: Q-RC-01 = ports + evidence adapter + wiring (B5); Q-RC-04 = adopt all three enqueue sites (B6); Q-RC-03 = compose the drain controller now (B7). B5-B7 are no longer conditional on this ruling. Their step 0 stop gates still apply.

Still required before implementation: `GO K1-A` (after GA.3) and the ticket numbers.
