# ECS-S5-42-TENV: independent check of the combined tenant isolation tree

- Subject: tree `93aabe9650071951b9a045e968e10db0db59b2ca`, the combination of the Enterprise Campaign (EC, before: `0f8672343b`) with ARCH-FREEZE (AF) pull request 2361 at `e4998e73c2`.
- Reviewer: an AI review agent (`igx-reviewer`) that wrote none of the code. It is not an external audit.
- Method: reading and searching only. No test was run and no file was changed by the reviewer.
- The report below is the reviewer's text. The section "Follow-up by the orchestrator" at the end is not part of it.

## Verdict per question

**Q1. Protection lost or weakened: none found.**

- The invoker.py and records/handlers.py resolutions (`cf36761df2`) keep both sides. The resolutions in `7e76a9691f` touch only docs and fixtures.
- In the files merged without textual conflict, the EC store checks remain: blank run tenant refused, store tenant must equal run tenant, raw SQL and Cypher refusals, document path allowlist.
- LKW `tenant_authority.py` has both the AF 403 refusal (line 32) and the EC service identity (line 68). `application_security_wiring.py` keeps the stricter EC side.

**Q2. Invoker order: correct on all four paths.**

- `invoke` and `invoke_sanctioned_physical_redrive` both go through `_prepare_invocation` (invoker.py:562). The tenant check (600 -> 811) runs before input validation and before any idempotency claim.
- `_execute_once` (2367-2370) applies the wiring, stamps tenant and identity, and checks again before the external-operation record, admission and submit.
- Both stamped values come from run state (`state.request`) and overwrite any caller value. Tool arguments are not used.

**Q3. `run_tenant_id=run_tenant` in records/handlers.py: right field.**

- `records/service.py:56` reads it through `run_bound_tenant_id`. Without it, every records call is refused.
- It is the invoker's value, stripped, so it cannot name another tenant.

**Q4. Contradiction between the mechanisms: none found on a shipped host.**

- Blank wiring tenant: the invoker check is skipped, but the EC handlers and the cache and harness services refuse on their own.
- Blank run tenant: EC store handlers refuse.
- Whitespace: Task, RequestIdentity, gate and invoker all strip. `sandbox/session_tenant.py:30` compares unstripped, which can only refuse.
- User or service principal: wired and run identity come from the same request (`runtime_config_bridge.py:348`; governed contractor injection:199), so RUN_IDENTITY_MISMATCH does not hit a legal run.
- User checkpoint, later service principal:
  - Scheduler and HTTP resume rebuild the task from the snapshot, so it stays a user principal. The HTTP caller is separate approver evidence.
  - `coordinator.py:150-225` does not copy the snapshot identity, so a resubmitted task keeps its incoming one.
  - Neither path yields two identities in one run.

**Q5. `A_CANONICAL_RESUME`: correct.**

- The gate forwards `resume_checkpoint` and `restore_existing_execution` unchanged. Classes B to F do not fit.
- `bind()` carries all 25 fields. A later field with a default would be dropped silently at run time, but `test_host_tenant_bound_execution.py` compares all dataclass fields and should fail. A later field without a default raises TypeError.

**Q6. Tests: the added tests read are not vacuous, with one gap (F4).**

**Q7. Scheduler: a real cross-tenant effect, not only a wasted claim (F1).** It needs hosts of different tenants on one checkpoint store.

**Q8. Forecast:** see below.

## Findings

| ID | Severity | Location | Input and wrong result | Shipped host? | Origin | Smallest repair |
|---|---|---|---|---|---|---|
| F1 | MEDIUM | `intergrax/runtime/long_running/scheduler.py:204, 288-299, 451, 495-500, 580-596` | Host A polls a store holding a due row of tenant B. It marks the row started, takes the one-shot claim, and sends B's task id, checkpoint id and resume token to A's notification channel. Only then does the gate refuse. B's resume can be delayed or lost. | Only if hosts of different tenants share a store | Older scheduler plus AF gate | Give the scheduler the host tenant; skip foreign checkpoints before claim, marker, enricher and notification |
| F2 | LOW | `invocation_wiring_adapter.py:17-22`; `invoker.py:768-770` | A tool whose handler takes no wiring context gets empty wiring, so a tenant B run calling a tenant A bound tool is not refused by the invoker | Host gate covers gated hosts; no shipped exploit found | AF; closed by later PR commits | Take `wiring_tenant_id=` on register |
| F3 | LOW | `intergrax/runtime/task/nexus_worker_execution.py:117-171` | A standalone `from_registry` worker accepts any tenant whose payload, scope and identity agree | Shipped queue wiring injects the host's own execution, so not through it | AF; closed by later PR commits | Require `host_tenant_id` |
| F4 | LOW | `invoker.py:2370, 2535` | No test covers a tenant refusal in redrive, the second check, or refusal before the claim. Removing one of the two checks would likely stay green. | Test gap | Combination | One redrive refusal test that also asserts no claim was taken |
| F5 | LOW | `host_tenant_gate.py:33`; `harness_host_runtime.py:857-861`; governed contractor `factory.py:395` | A blank host tenant, or a contractor host without strict tenant binding, leaves the gate inert, so any tenant's task passes it | Yes, for the non-strict contractor host; deliberate per the comment at 388-389 | AF | Refuse a blank tenant when gating is requested; document the non-strict exception |
| F6 | INFO | `host_tenant_gate.py` `bind()` | Fields are listed by hand; only a test guards completeness | No current defect | AF | Build kwargs from `dataclasses.fields` |
| F7 | INFO | `invoker.py:2369` | The comment says redrive skips the earlier authorization; it does not | No effect | Combination or AF, not separated | Correct the comment |
| F8 | INFO | `resume_planner.py:187` | LKW host-owned jobs parked before the service identity change resume as USER | Yes, after upgrade with old checkpoints; no refusal found | EC | Accept and note, or drain before upgrade |

## Q8 forecast (not findings)

- **Gate module moves to `intergrax/runtime/task/host_tenant_gate.py`.** Old imports break at:
  - `intergrax/applications/_shared/`: `harness_host_runtime.py:102`, `host_tenant_refusal.py:10`
  - `applications/`: `dispute_sim_application/serving/fastapi_router.py:8`, `research_application/serving/fastapi_router.py:8`, `lab_application/host/run_tenant_gate.py:9`, `legal_application/tests/host/test_legal_runs_tenant_binding.py:14`, `local_workspace_application/tests/host/test_lkw_host_tenant_gate.py:9`
  - `tests/unit/`: `applications/test_host_tenant_bound_execution.py:10`, `runtime/execution/lineage/test_host_task_resume_lineage_identity.py:6`
  - Path constants: `_trace_x_p6_restart_resume_classification.py:41, 261`, `_afs_w7_05_p353_prod_delta.py:202`
- **`NexusWorkerRuntime.from_registry` requires `host_tenant_id`.** Callers:
  - Code: `intergrax/runtime/task/worker_bootstrap.py:135`
  - Tests: `test_gr10_r12_r2_worker_continuation_durability_mode.py:111, 127, 146, 161, 173`; `test_background_execution_bootstrap.py:334`; `test_ue_11e_redelivery_recovery.py:256`; `test_ue_9a_background_identity_redelivery.py:255, 594, 694`; `test_harness_02_r1a_qualification.py:350`; `test_pba_fix_a_checkpoint_port_consumption.py:275`; `test_ecs_x_prodv_r2_production_paths.py:158`; `test_nexus_worker_governance_admission.py:54, 66`; `test_host_governance_admission_wiring_architecture_gates.py:112`; `test_fc1_harness_strict_persistence_wiring.py:318`
- **`build_nexus_task_execution_registry` and `create_nexus_celery_worker_app` need `host_tenant_id` unless `host_execution` is injected.** Callers:
  - Code: `worker_bootstrap.py:248`, `celery/bundle.py:165` (passes kwargs on). `queue_worker_wiring.py:250, 347` inject it and are unaffected.
  - Tests, injection not confirmed for each: `test_gr10_r12_r2...:187`, `test_pba_fix_a...:302, 315`, `test_nexus_worker_governance_admission.py:41`, `test_worker_retention_composition.py:31, 42`, `test_unified_execution_entry_j3.py:46, 201`, `test_arch_freeze_076_f_worker_idempotency_topology.py:211`, `test_c5b_worker_skill_pin_resolution.py:179`, `test_fc1...:350`
- **Records:** RP14 replay rows and the line-keyed COMPAT-X exclusions for invoker.py (ids 1501, 2733) will likely need a re-pin.
- **Behaviour:** `/runs` for a foreign tenant becomes 403.

## Not determined by reading

- Whether any shipped deployment shares one checkpoint store between hosts of different tenants. This decides the practical weight of F1.
- Whether every LKW composer strips `host_bound_tenant_id` before the comparison at `tenant_authority.py:32`. Unstripped input would refuse legal users, not admit foreign ones.
- A complete list of application-owned tools without a wiring context (F2).
- Any test outcome. The Q6 statements are based on reading the assertions.

## Overall verdict

**CONFIRMED WITH FINDINGS.** No protection of either side was found lost through the combination, and there is no HIGH finding. F1 is the only MEDIUM; it predates the combination and should be settled before hosts of different tenants share a checkpoint store. This is an advisory review, not a gate pass.

## Follow-up by the orchestrator (not part of the review)

- F1 was re-read in the code and holds: `claim_due` and `list_paused` are called without a tenant, and `_execute_resume` notifies before `resume_task`. Repair item: ECS-S5-42-SCH, which also takes F4 and F7.
- F2 and F3: the later commits of pull request 2361 are expected to close them. They are re-read when the merged pull request is integrated (ECS-S2-01-RP15).
- F5, F6 and F8: open, for the cross-cutting register.
