# W7 re-ruling preparation for rows the G2 change touches (preparation)

**Prepared before the final pin; claims no outcome.** No verdict is given or changed here.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05, section 1.8a). Item: AFS-W7-05-P372.

G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; previous G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`; change: PR 2361 (merge `7f6de042208e7b643574bd4dbd73933fe78269f2`, including the earlier part PR 2357). Every row below is IMPLEMENTED — PENDING VERIFICATION until the one final certification (OD-AF-98). Row list and bases: [`AFS_W7_FINAL_PIN_CARRY_FORWARD_PREP.md`](AFS_W7_FINAL_PIN_CARRY_FORWARD_PREP.md) section 2. Test files are named from the diff; none was run for this record, and a listed file is not proof of full coverage.

Correction (AFS-W7-05-P373): PR 2363 was integrated into `development` (`9d8159d66eb08706e0e63b8d9cdec8fe44842f0b`) at head `2894161aae`, whose review was FAIL on the FRZ-HRN-08 entry of section 2; this text corrects it.

## 1. What PR 2361 changed (mechanisms)

| Id | Change (file:symbol) | Targeted test files |
| --- | --- | --- |
| M1 host execution gate | `runtime/task/host_tenant_gate.py`:`TenantBoundHostTaskExecution`, `refuse_foreign_host_tenant`; `applications/_shared/harness_host_runtime.py`:`build_harness_host_runtime`; `applications/_shared/host_tenant_refusal.py`:`register_host_tenant_refusal`; `runtime/task/worker_bootstrap.py`:`create_nexus_celery_worker_app`, `nexus_worker_execution.py`:`NexusWorkerRuntime.from_registry`; `/runs` of the legal, dispute_sim, lab, research and governed contractor hosts | `tests/unit/applications/test_host_tenant_bound_execution.py`; `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py`; `applications/research_application/tests/host/test_research_host_tenant_gate.py`; `tests/unit/applications/test_fc2_queue_worker_fail_closed.py`, `test_queue_worker_active_work_wiring.py`, `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py`, `tests/unit/runtime/task/test_nexus_worker_governance_admission.py`; `applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py`, `applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py`. No test file of the diff names the lab gate `LabHostTenantExecutionPort`. |
| M2 LKW tenant authority | `applications/local_workspace_application` `tenant_authority.py`:`LkwTenantAuthority.resolve` | `applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py` |
| M3 invoker gate | `runtime/nexus/tools/invoker.py`:`RuntimeToolInvoker._require_run_tenant_matches_wiring` | `tests/unit/tools/core/test_tool_tenant_isolation_gates.py` |
| Run-tenant bound tools | `tools/core/run_tenant_handler.py`:`RunTenantBoundToolHandler.execute`; message_bus, interaction, notify, eval handlers; `tools/registry/runtime.py` | `tests/unit/tools/core/test_run_tenant_bound_tools.py`; `tests/unit/tools/core/test_tool_tenant_isolation_gates.py`; `tests/unit/tools/core/test_handler.py`; `tests/unit/tools/providers/message_bus/test_message_bus_extensions.py` |
| RAG binding (DF-250) | `tools/providers/rag/run_tenant.py`:`RagRunTenantToolHandler`, `RagWiredStoreToolHandler.execute`, `bind_idempotency_key_to_tenant`; retrieve, ingest, ingest job, lifecycle and index lifecycle handlers | `tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py`, `test_rag_retrieve.py` |
| Provider gates F1 to F4, F6, F7 | `records`:`_RunTenantPartitionHandler.execute`; `vector_store`:`_WiredStoreTenantHandler.execute`; `database`:`_InvocationBoundSqlHandler.execute`; `graph`:`GraphRunQueryHandler.execute`, `GraphGetNodeHandler.execute`; `document`:`_AllowlistedSourceHandler.execute`; `codecraft_list_ephemeral_tools` | `tests/unit/tools/core/test_tool_tenant_isolation_gates.py` |
| F8, F9 queues | `queueing/providers/celery/celery_task_queue.py`:`CeleryTaskQueue._require_owned`; `queueing/task_index.py`:`is_task_indexed`; `integrations/_shared/cloud_task_queue.py`:`CloudTaskQueue._require_owner` | `tests/unit/queueing/providers/test_celery_task_queue.py`; `tests/unit/tools/core/test_run_tenant_bound_tools.py` |

Paths without a prefix are under `intergrax/`. Open limits to read with these rows: DF-253 to DF-258 in [`ARCH_FREEZE_DEFERRED_FINDINGS.md`](../ARCH_FREEZE_DEFERRED_FINDINGS.md).

## 2. Named rows

### FRZ-TEN-02

- **Criterion:** end-to-end tenant propagation across relevant semantic and runtime boundaries.
- **T4 verdict:** NOT DETERMINABLE.
- **What PR 2361 changed for it:** The T4 cause (`rag.retrieve` took the tenant from its argument, DF-250) is addressed by `tools/providers/rag/run_tenant.py`:`RagRunTenantToolHandler` on `tools/core/run_tenant_handler.py`:`RunTenantBoundToolHandler.execute` (`rag.retrieve` through `handler.py`:`RagRetrieveHandler`): the argument tenant must equal the run tenant, else the call is refused. In addition: M1, M2, `runtime/nexus/tools/invoker.py`:`RuntimeToolInvoker._require_run_tenant_matches_wiring` (M3), the other run-tenant bound tools, F8 and F9 check the run tenant at host admission, tool invocation and queued task access.
- **Test files (section 1):** RAG (`test_rag_run_tenant_binding.py`, including `test_probe_scenario_through_the_runtime_invoker`), M1, M2, M3, queues.
- **Evidence the final certification must produce:** Targeted files of M1, M2, M3 and the queue row pass at `<M3>`; the auditor traces one tenant from admission through execution, tool call and queue, states the boundaries not gated (DF-255, DF-256), and re-reads the row's earlier evidence, including TRACE-X.

### FRZ-TEN-04

- **Criterion:** cross-tenant state/cache/persistence/memory/index access blocked without explicit governed cross-tenant semantics.
- **T4 verdict:** FAIL.
- **What PR 2361 changed for it:** The T4 cause (DF-250, `rag.retrieve`) is addressed: the RAG tools are bound to the run tenant (`tools/providers/rag/run_tenant.py`:`RagRunTenantToolHandler`, `RagWiredStoreToolHandler.execute`); records, vector store, SQL, graph, document and codecraft access is gated; queue access requires the recorded tenant owner.
- **Test files (section 1):** RAG, provider gates, queues.
- **Evidence the final certification must produce:** A cross-tenant refusal result at `<M3>` for each gated family, in particular `rag.retrieve`, `rag.ingest_document` and the index lifecycle tools (DF-250 probe no longer returns foreign data); the auditor judges ungated paths (DF-254, DF-255) and STATE-X evidence.

### FRZ-TEN-05

- **Criterion:** provider selection, configuration, profiles and effective bindings preserve tenant scope.
- **T4 verdict:** NOT DETERMINABLE.
- **What PR 2361 changed for it:** The T4 cause (`rag.retrieve` took the tenant from its argument, DF-250) is addressed by `tools/providers/rag/run_tenant.py`:`RagRunTenantToolHandler` on `tools/core/run_tenant_handler.py`:`RunTenantBoundToolHandler.execute` (`rag.retrieve` through `handler.py`:`RagRetrieveHandler`): the argument tenant must equal the run tenant, else the call is refused. `RagWiredStoreToolHandler.execute` requires the wired store's tenant to be the run tenant; `RuntimeToolInvoker._require_run_tenant_matches_wiring` refuses a tool call when the wiring tenant differs; one host serves one tenant (OD-AF-94 point 1).
- **Test files (section 1):** RAG, M1, M3, provider gates.
- **Evidence the final certification must produce:** Targeted files of RAG, M1, M3 and provider gates pass at `<M3>`; the auditor checks provider selection, profiles and effective bindings (with `integration_profile` wired, the RAG store built or used stays in the run tenant), including CONFIG-X evidence and DF-254.

### FRZ-TEN-11

- **Criterion:** runtime extensions/providers/plugins cannot mint, rewrite or widen tenant scope beyond explicitly supplied authority.
- **T4 verdict:** FAIL.
- **What PR 2361 changed for it:** The T4 cause (`rag.retrieve` took the tenant from its argument, DF-250) is addressed by `tools/providers/rag/run_tenant.py`:`RagRunTenantToolHandler` on `tools/core/run_tenant_handler.py`:`RunTenantBoundToolHandler.execute` (`rag.retrieve` through `handler.py`:`RagRetrieveHandler`): the argument tenant must equal the run tenant, else the call is refused. The other tool provider handlers no longer take the tenant from tool arguments as authority; `RuntimeToolInvoker._require_run_tenant_matches_wiring` covers the wiring; application-owned tool registries are merged under the same gate; host refusal is enumerated.
- **Test files (section 1):** run-tenant bound tools, RAG, M3.
- **Evidence the final certification must produce:** Negative results at `<M3>` showing an extension, provider or tool argument cannot set or widen the tenant; the auditor checks application-owned and MCP-served tools (`apply_application_owned_tool_registry`, `mcp_server_engine`) and EBH-5 evidence.

### FRZ-HRN-08

- **Criterion:** no PARTIAL/GAP/TARGET remains in frozen scope.
- **T4 verdict:** FAIL (High; RAG tool tenant not bound to the run; supersedes NOT DETERMINABLE), [`WP_E_RERULING_T4_AFTER_TRIAGE.md`](rows_m3_277d417a/WP_E_RERULING_T4_AFTER_TRIAGE.md).
- **What PR 2361 changed for it:** It addresses the cause of the FAIL (DF-250): `tools/providers/rag/run_tenant.py`:`RagRunTenantToolHandler` on `tools/core/run_tenant_handler.py`:`RunTenantBoundToolHandler.execute` (`rag.retrieve` through `handler.py`:`RagRetrieveHandler`); the same binding covers ingest, ingest jobs, preview, graph maintenance, search and purge handlers, and `RagWiredStoreToolHandler.execute` covers the index and document lifecycle handlers. `RuntimeToolInvoker._require_run_tenant_matches_wiring` compares the wiring tenant with the run tenant; it does not inspect tool arguments. The carry-forward screen marks the row basis C only because its cited evidence does not name these files; that basis understates the effect.
- **Test files (section 1):** `tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py`, `test_rag_retrieve.py`; `tests/unit/tools/core/test_tool_tenant_isolation_gates.py` (invoker gate).
- **Evidence the final certification must produce:** A negative result at `<M3>`: a `rag.retrieve` argument tenant other than the run tenant is refused without backend access, also through the runtime invoker, and the same for the other RAG tools; the auditor confirms no PARTIAL, GAP or TARGET remains, re-reading the T4 remainder items (EX-L-10 and the row G path) against OD-AF-85, the final TEN and SEC verdicts and DF-253 to DF-258.

## 3. Other rows with a cited evidence file in the diff (basis A)

Evidence needed: the cited test files pass at `<M3>`; the auditor re-reads the changed cited documents and rules whether the row claim still holds. `d:` is `docs/project/`, `q:` is `docs/project/maintainers/qualification/`; other short paths are under `intergrax/` or are full paths.

| Row | Criterion | Cited files in the diff | Changed product modules imported |
| --- | --- | --- | --- |
| FRZ-CTL-02 | Reliability: one owner; one canonical boundary; no peer execution/governance authority; typed contracts; regression protection | `tests/unit/queueing/providers/test_celery_task_queue.py` | `_shared/queue_worker_wiring.py`, `queueing/providers/celery/celery_task_queue.py`, `queueing/task_index.py`, `runtime/task/nexus_worker_execution.py` and 1 more |
| FRZ-CTR-04 | public/internal contracts classified | `d:architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md` | - |
| FRZ-DEBT-02 | unresolved transitional authority = 0 | `q:ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | - |
| FRZ-DEBT-04 | PARTIAL inside frozen scope = 0 | `q:platform_domain_completeness/PDC_EXCEPTION_REGISTER.md`, `_shared/harness_host_runtime.py` | `runtime/task/host_tenant_gate.py`, `tools/registry/runtime.py` |
| FRZ-DEBT-05 | DEFERRED inside frozen scope = 0 | `q:platform_domain_completeness/PDC_EXCEPTION_REGISTER.md`, `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`, `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py`, `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` and 4 more | `_shared/application_owned_tool_conformance.py`, `_shared/harness_host_runtime.py`, `_shared/mcp_server_engine.py`, `_shared/queue_worker_wiring.py` and 6 more |
| FRZ-DOC-02 | no conflicting semantic authority | `d:capabilities/architecture/SCENARIO_FACTORY.md`, `d:capabilities/plan/SCENARIO_FACTORY.md` | - |
| FRZ-GOV-06 | missing HITL never approval | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` | `_shared/harness_host_runtime.py`, `runtime/task/nexus_worker_execution.py`, `runtime/task/worker_bootstrap.py` |
| FRZ-GOV-07 | required evidence before work | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` | `_shared/harness_host_runtime.py`, `runtime/task/nexus_worker_execution.py`, `runtime/task/worker_bootstrap.py` |
| FRZ-HRN-02 | A-Z Top-Tier audit repeated current HEAD | `q:arch_freeze_program/w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md`, `q:arch_freeze_program/w7_records/rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md`, `q:arch_freeze_program/w7_records/rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` | - |
| FRZ-PLG-02 | external structural implementation works without core patch | `q:platform_domain_completeness/PDC_EXCEPTION_REGISTER.md` | - |
| FRZ-PLG-08 | dynamic registration reversible/scoped when supported | `d:architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md`, `d:architecture/CONTEXT_ENGINEERING.md`, `d:architecture/INTEGRATIONS.md`, `d:architecture/LLM_ADAPTERS.md` and 19 more | - |
| FRZ-PRD-01 | production qualification independent of lab/harness | `q:ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | - |
| FRZ-PRD-03 | unsupported production configuration fails closed | `tests/unit/applications/test_fc2_queue_worker_fail_closed.py` | `_shared/queue_worker_wiring.py` |
| FRZ-REG-01 | every frozen invariant has evidence protection | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py`, `tests/unit/applications/test_fc2_queue_worker_fail_closed.py`, `tests/unit/applications/test_host_tenant_bound_execution.py`, `tests/unit/applications/test_queue_worker_active_work_wiring.py` and 21 more | `_shared/application_owned_tool_conformance.py`, `_shared/harness_host_runtime.py`, `_shared/mcp_server_engine.py`, `_shared/queue_worker_wiring.py` and 34 more |
| FRZ-REG-05 | stale inventories = 0 | `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`, `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py` | `runtime/nexus/tools/invoker.py`, `tools/registry/runtime.py` |
| FRZ-REL-08 | bounded concurrency and work-admission semantics explicit | `tests/unit/applications/test_fc2_queue_worker_fail_closed.py` | `_shared/queue_worker_wiring.py` |
| FRZ-RPL-04 | vendor/backend switch does not modify consumers | `_shared/application_owned_tool_conformance.py`, `_shared/application_owned_tool_wiring.py`, `_shared/harness_host_runtime.py`, `_shared/host_tenant_refusal.py` and 33 more | `_shared/application_owned_tool_conformance.py`, `_shared/application_owned_tool_wiring.py`, `_shared/harness_host_runtime.py`, `_shared/mcp_server_engine.py` and 32 more |
| FRZ-SEC-01 | tenant isolation proven | `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py` | `runtime/task/host_tenant_gate.py` |
| FRZ-STA-06 | configured/effective/persisted state distinction | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` | `_shared/harness_host_runtime.py`, `runtime/task/nexus_worker_execution.py`, `runtime/task/worker_bootstrap.py` |

## 4. Rows whose evidence imports a changed product module (basis B)

Evidence needed: the row's cited tests pass at `<M3>`; the auditor rules whether the imported change alters the row claim, or records equivalence. `d:` is `docs/project/`, `q:` is `docs/project/maintainers/qualification/`; other short paths are under `intergrax/` or are full paths.

| Row | Criterion | Cited files in the diff | Changed product modules imported |
| --- | --- | --- | --- |
| FRZ-CTL-06 | Observability: one owner; one canonical boundary; no peer execution/governance authority; typed contracts; regression protection | - | `_shared/harness_host_runtime.py` |
| FRZ-CTL-08 | Tools: one owner; one canonical boundary; no peer execution/governance authority; typed contracts; regression protection | - | `runtime/nexus/tools/invoker.py`, `tools/providers/codecraft/service.py`, `tools/registry/runtime.py` |
| FRZ-GOV-08 | policy/profile revision attributable | - | `_shared/harness_host_runtime.py` |
| FRZ-PLG-05 | activation/admission explicit | - | `_shared/harness_host_runtime.py` |
| FRZ-REC-01 | crash recovery deterministic | - | `queueing/task_index.py` |
| FRZ-REC-02 | restart recovery preserves authority | - | `runtime/task/nexus_worker_execution.py` |
| FRZ-REC-03 | resume does not mint new identity incorrectly | - | `runtime/task/nexus_worker_execution.py` |
| FRZ-REC-04 | replay cannot create divergent truth | - | `queueing/task_index.py` |
| FRZ-REC-06 | partial persistence fails closed where required | - | `queueing/task_index.py` |
| FRZ-REC-07 | external operation uncertainty modeled | - | `queueing/task_index.py` |
| FRZ-REC-09 | restore preserves canonical identity, authority, tenant isolation and exactly-one truth | - | `runtime/task/nexus_worker_execution.py` |
| FRZ-REC-10 | partial/corrupt durable state is detected and cannot silently become accepted canonical truth | - | `queueing/task_index.py` |
| FRZ-REL-07 | no hidden infinite retry/fallback | - | `_shared/queue_worker_wiring.py` |
| FRZ-SEC-03 | raw secrets do not cross unrelated layers | - | `runtime/nexus/tools/invoker.py` |
| FRZ-SEC-05 | sandbox/isolation boundaries qualified | - | `runtime/nexus/tools/invoker.py`, `tools/providers/codecraft/service.py`, `tools/registry/runtime.py` |
| FRZ-SEC-06 | provider/plugin trust qualified | - | `_shared/harness_host_runtime.py` |
| FRZ-STA-03 | atomic/transaction boundaries explicit | - | `queueing/task_index.py` |
| FRZ-TEN-06 | tenant-specific credentials/secrets references cannot resolve or reuse under another tenant context | - | `runtime/nexus/tools/invoker.py` |
| FRZ-TRC-08 | profile revision attributable | - | `_shared/harness_host_runtime.py` |

## 5. Not covered

Rows with basis C or D (see the carry-forward record) have no entry here. For the TEN rows not named above, the state and basis are in that record. No test was run, no row was ruled, no status changed.
