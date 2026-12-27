# Tenant arguments of tools compared with the run tenant

> **Status note, 2026-12-27.** The text below describes the revision it names. Since then ECS-S5-42-REC and ECS-S2-01-RP13 bound to the run tenant or the trusted identity: `records.*`, `cost.get_run_budget`, `cost.check_quota`, `cost.forecast_spend`, `platform.evaluate_feature_flag`, `memory.semantic_search` and five `hitl.*` tools; PR 2357 bound the RAG, message bus, notification and interaction tools and `eval.trajectory`. Residuals: `INDEPENDENT_CHECK_REC.md`. The other rows stand.

Static inventory at `10a57c75e7`, made on 2026-12-27 by a read-only AI reviewer session that wrote none of the code.
It is not an external audit, not a test run and not a qualification. The report below the line is verbatim.

**Orchestrator's own reading of the code** (static, no probe) confirms: `ServiceToolHandler` passes only the wiring
context and the input, so the run tenant is dropped; the invoker checks the tenant of the invocation context and not of
the input; `rag.retrieve` and `rag.ingest_document` build a store manager for the named tenant when a profile is wired;
`interaction.get_last_input`, `interaction.get_session_history`, `message_bus.get_status`, `get_result`, `list_tasks`,
`cancel` and `purge_completed` hand the argument tenant to the store or bus unchanged; a configured message bus,
notification channel, workflow orchestrator, vector store or document parser enables the tools listed for it. Every
other row rests on the reviewer's reading alone.

**Relation to ARCH-FREEZE.** `rag.retrieve` is the defect behind FRZ-TEN-04, FRZ-TEN-11 and FRZ-HRN-08 at
`277d417a70` (`WP_G_TRIAGE_T4_TEN_SANDBOX.md`), owner ARCH-FREEZE. All tool files read here for the confirmation are
unchanged in this branch against that revision, so the finding holds there too. No product file is changed by this
record and no limitation is accepted.

---

# ECS-S5-42-TEN: tools whose input selects whose data is touched

**Basis**
- This is static reading only. I had no shell, ran no tests, and could not verify HEAD `10a57c75e7`.
- All paths are relative to `D:\Projekty\_wt\intergrax\ec-integration\`. Provider paths are relative to `intergrax/tools/providers/`.

## 0. Main result

| # | Finding |
|---|---|
| 1 | The defect is not limited to `rag.retrieve`. 24 tools use a tenant, or a tenant-like scope key, from the argument without comparing it with any trusted identity. Another 26 have the same shape with a different selector: user, customer, account, vendor store id, workflow run, SQL or project. |
| 2 | Most BOUND tools compare with the **host-wired** `ctx.tenant_id` (`intergrax/tools/registry/tenant_binding.py:10-18`), not the run tenant. If one host serves several run tenants, these are not the same. Only codecraft and sandbox tools check the real run tenant. |
| 3 | The brief needs a correction. In this tree the invoker sets the run tenant at `intergrax/runtime/nexus/tools/invoker.py:2313` (not 2206-2207), on the **request**, not on the context. `ServiceToolHandler` then drops it (`intergrax/tools/core/handler.py:54-57`). |
| 4 | The invoker already refuses a tenant mismatch at `invoker.py:764-773`, but only for `request.invocation_context.tenant_id`. It never looks at `request.input`. |

**Ruling on the RAG tools you named**

| Tool | Verdict |
|---|---|
| ingest (`rag.ingest_document`) | NOT BOUND, High |
| ingest job (`rag.schedule_ingest_job`) | NOT BOUND, High |
| graph maintenance (`rag.schedule_graph_maintenance_job`) | NOT BOUND, Medium |
| index lifecycle: `rag.search_by_metadata`, `rag.purge_collection` | PARTLY; the store stops a foreign tenant |
| index lifecycle: `rag.list_documents`, `rag.get_document`, `rag.check_index_status` | NOT APPLICABLE; no tenant argument |
| `rag.rerank` | NOT APPLICABLE; works only on the supplied chunks |

## 1-2. Tools and verdicts

"None" under comparison means no comparison with the run tenant, the host tenant or a request identity.

### 1A. NOT BOUND: tenant or scope key (24)

| Tool | Contract | Use | R/W | Comparison; mismatch; missing trusted tenant |
|---|---|---|---|---|
| `rag.retrieve` | `rag/contracts.py:18-21` (session, user, tenant, workspace) | `rag/service.py:66-96,126-134`; `rag/scope.py:65-97` | R | None. With a profile, `scope.py:94` builds a manager for the named tenant. Without one, `service.py:119` returns `tenant_scope_conflict`. A missing run tenant is not noticed. |
| `rag.preview_retrieval` | same model | `rag/preview_service.py:14` | R | Same as `rag.retrieve` |
| `rag.ingest_document` | `rag/ingest_contracts.py:14-16`, plus free metadata | `rag/ingest_service.py:27-34,77-78,87` | W | None. `metadata["tenant_id"]` alone also selects the tenant (`scope.py:37`). Only argument against metadata is compared. No tenant in either: refused. |
| `rag.schedule_ingest_job` | `rag/ingest_contracts.py:43-45` | `rag/ingest_job_service.py:60-65,87-116` | W, deferred | None. Tenant, workspace, user and `meta.*` become workflow parameters. The caller also picks the workflow id and idempotency key. |
| `rag.schedule_graph_maintenance_job` | `rag/graph_maintenance_contracts.py:23-24` | `rag/graph_maintenance_service.py:26-33,67-94` | W, deferred | None. Tenant is required only when no explicit idempotency key is given. |
| `message_bus.get_status` | `message_bus/contracts.py:36` | `message_bus/service.py:87` | R | None |
| `message_bus.get_result` | `:47` | `:93` | R | None |
| `message_bus.list_tasks` | `:60` | `:111-115` | R | None |
| `message_bus.cancel` | `:81` | `:131` | W | None |
| `message_bus.purge_completed` | `:90` | `:141-144` | W, destructive | None |
| `notify.send` | `notify/contracts.py:16` | `notify/service.py:53` | W | None. Channel and metadata are also caller-chosen. |
| `notify.send_batch` | `:34` | `:78` | W | None |
| `notify.schedule` | `:46` | `:98` | W | None |
| `notify.list_scheduled` | `:61` | `:114-118` | R | None |
| `notify.cancel_scheduled` | `:83` | `:143` | W | None |
| `notify.dispatch_due` | `:94` | `:164,177,182` | W | None |
| `interaction.list_sessions` | `interaction/contracts.py:10-11` (tenant, user) | `interaction/service.py:43-47` | R | None |
| `interaction.get_last_input` | `:30` | `:71` | R | None |
| `interaction.get_session_history` | `:47` | `:82-86` | R | None |
| `interaction.post_reply` | `:53` | `:112-120` | W | None |
| `eval.trajectory` | `eval/contracts.py:115` | `eval/trajectory.py:73` | R | None. It uses the same `trace_reader` that the harness tools do bind. |
| `platform.evaluate_feature_flag` | `platform/contracts.py:61-62` (tenant, user) | `platform/service.py:103-107` | R | None |
| `cost.get_run_budget` | `cost/contracts.py:10` | `cost/service.py:42-50` | R | None |
| `cost.check_quota` | `cost/contracts.py:27` (`scope_id`) | `cost/service.py:77` | R | None |

### 1B. NOT BOUND: other selectors (26)

| Tools | Contract | Use | R/W | Reason |
|---|---|---|---|---|
| `openai.file_search.query`, `openai.vector_store.upload`, `openai.vector_store.clear` | `openai_vector_store/contracts.py:16,50,72` | `openai_vector_store/service.py:122-134,164-174,181,238,293` | R / W / destructive | Caller `vector_store_id` overrides the wired id; no allowlist |
| `collaboration.send_mail`, `list_messages`, `get_message`, `list_calendar`, `get_user`, `reply_message`, `create_event` | `collaboration/contracts.py`: `user_id` in seven inputs (10,22,41,50,71,85,95) | `collaboration/service.py:46-51,69-73,82,90-95,111,125-129,137-144` | R / W | Caller names the mailbox or calendar owner |
| `billing.record_usage`, `billing.list_usage` | `billing/contracts.py:10,24` | `billing/service.py:28-32,49-52` | W / R | Caller names the customer |
| `crm.get_account`, `crm.list_contacts`, `crm.list_tickets` | `crm/contracts.py:10,25,43` | `crm/service.py:33,52,65` | R | Caller names the account |
| `workflow.trigger`, `poll`, `fetch_logs`, `list_runs`, `cancel_run` | `workflow/contracts.py:12-13,23,34,44,60` | `workflow/service.py:37-78` | R / W | Free `parameters` can carry a tenant; run ids have no ownership check |
| `database.query`, `execute`, `describe_schema` | `database/contracts.py:18,52` | `database/service.py:54-78`, `81` onward | R / W | Caller SQL or table name; no tenant code in the tool |
| `graph.run_query`, `graph.get_node` | `graph/contracts.py:11,23` | `graph/service.py:26-37` | R (query text not checked) | Free query or node id |
| `braintrust.log_eval` | `braintrust/contracts.py:14-15` | `braintrust/service.py:21-26` | W | Caller names the project |

### 1C. PARTLY (9)

| Tool | Contract | Use | R/W | What is bound, what is not |
|---|---|---|---|---|
| `rag.search_by_metadata` | `rag/index_lifecycle_contracts.py:53,55` | `rag/index_lifecycle_service.py:163-169` | R | No check in the tool. Both lifecycle stores refuse a different tenant (in-memory `rag_store.py:217-229`, Qdrant `rag_store.py:722-726`). Bound to the wired store's tenant, not the run tenant. |
| `rag.purge_collection` | `rag/index_lifecycle_contracts.py:73-74` | `rag/index_lifecycle_service.py:207-230` | W, destructive | The vector purge runs first and raises on a foreign tenant (in-memory `:248-252`, Qdrant `:760-762`), so the graph purge is not reached. The graph purge has no check of its own. |
| `memory.semantic_search` | `memory/contracts.py:96,98,99` | `memory/service.py:170-215` | R | Tenant is bound (208). With `include_ltm=False`, caller `user_id` and `session_id` are not checked, so another user of the same tenant is reachable. |
| `records.get`, `put`, `delete`, `query`, `describe_collection`, `count` | `records/contracts.py:12,29,42,53,64,78` | `records/service.py:49-63` | R / W | Keys are confined to `ctx.tenant_id` when it is set. When it is blank, the caller key is used unscoped. |

### 1D. BOUND (39)

| Tools | Contract | Check | Bound to | Mismatch / missing |
|---|---|---|---|---|
| `cache.get`, `set`, `delete`, `list_keys` | `cache/contracts.py:12,24,43,54` | `cache/service.py:37-86` | host tenant | raises / raises |
| `harness.get_run`, `list_runs`, `get_run_cost`, `get_run_events`, `compare_runs`, `export_run_bundle` | `harness/contracts.py:13,35,56,68,90,112` | `harness/service.py:77,88,111,138,172-173,191` | host tenant | raises / raises |
| `hitl.list_pending`, `get_decision`, `summarize_queue`, `submit_response`, `list_for_task` | `hitl/contracts.py:10,38,50,61,82` | `hitl/service.py:68,82,99,136-138,166` | host tenant | raises / raises |
| `memory.read`, `write`, `list_keys`, `delete_key`, `search` | `memory/contracts.py:13,25,38,56,67` | `memory/service.py:61-160`; `intergrax/runtime/task_memory/memory_view.py:56-69` | request identity | access denied. The view's list, search and delete methods were not read. |
| `ltm.search`, `ltm.write_fact` | `ltm/contracts.py:10,29` | `ltm/service.py:29-58,78-90` | request identity | raises / raises |
| `message_bus.enqueue` | `message_bus/contracts.py:14` | `message_bus/service.py:49-54,75` | governed execution task | `producer_identity_required` in both cases |
| `platform.get_secret`, `put_secret`, `delete_secret` | `platform/contracts.py:28,41,51` | `platform/service.py:48-62,70,84,92` | host tenant prefix | refused / refused |
| `storage.get`, `put`, `delete`, `exists` | `storage/contracts.py:12,24,55,64` | `storage/service.py:147-209` | host tenant prefix | refused / refused |
| `workspace.export_artifact`, `import_artifact` | `workspace/contracts.py:89,104` | `workspace/service.py:160,185` | host tenant prefix | refused / refused |
| `codecraft.run`, `start`, `iterate`, `get_state`, `dispose`, `promote`, `list_ephemeral_tools` | `codecraft/contracts.py:13-19` (shared base) | `intergrax/runtime/codecraft/ownership.py:63-106`; `orchestrator.py:123,189,481,519` | **run tenant** and sandbox session | refused / refused |

`hitl.submit_response` is bound for tenant, but takes the approver id from caller `user_id` (`hitl/service.py:137-140`) with no check against a trusted identity. This is a separate finding: approver impersonation inside a tenant.

### 1E. NOT APPLICABLE (14)

| Tools | Reason |
|---|---|
| `rag.rerank` | Caller-supplied chunks only (`rag/rerank_service.py:33-55`) |
| `rag.list_documents`, `get_document`, `list_collections`, `delete_documents` | No tenant argument; wired manager only. Qdrant collections are per tenant (`intergrax/integrations/providers/vector_store/qdrant/rag_store.py:160`). `delete_documents` also calls the graph store without a tenant (`rag/lifecycle_service.py:33,40`); that store method was not checked. |
| `rag.check_index_status`, `rag.describe_collection` | The collection name is only echoed (`index_lifecycle_service.py:129`, `lifecycle_service.py:64`) |
| `vector_store.count`, `delete`, `list_collections`, `health` | `tenant_id` is required but **ignored** (`vector_store/service.py:32-89`). A caller naming tenant B silently gets the wired tenant. |
| `cloud_platform.health`, `resolve` | `tenant_id` is ignored (`cloud_platform/service.py:28-60`) |
| `storage.presigned_url` | Always refuses (`storage/service.py:251-271`) |

### 1F. Not ruled, or no selector found

| Group | Status |
|---|---|
| `jira.*`, `issues.*`, `confluence.*`, `knowledge.*` | **Not checked in full.** They take issue or page ids, queries, or a project (`jira/contracts.py:31`) on one wired backend. Grep found no tenant code. |
| Observability, `errors.capture`, `platform.*` CI/CD tools | **Not checked in full.** Free queries, tags or run ids on a wired backend. |
| `identity.list_tenants` | No selector, but returns every provider tenant (`identity/service.py:41-60`) |
| `cost.forecast_spend`; the other `eval.*` tools | No tenant selector. They return all wired envelopes or an unscoped registry (`eval/service.py:104,124,187`). |
| Sandbox tools | No tenant field; the run tenant is enforced (`intergrax/runtime/sandbox/session_tenant.py:19-30`) |
| agent, browser, catalog, context_tool, document, filesystem, gitlab, health, http, ml, pagerduty, security, skill_tool, speech, vision, websearch | No tenant selector or use found by grep; services not read in full. Some take paths or artifact ids. |
| Registration outside providers | `agents/`: none found. `applications/`: one test file only. `intergrax/tools/examples/custom_echo/plugin.py` and the scaffold templates define contracts. `intergrax/runtime/token_optimization/llm_router.py` was not read. Third-party plugins cannot be listed statically. |

## 3. Exposure of NOT BOUND and PARTLY tools

### Host facts that decide reachability

| Fact | Source |
|---|---|
| A configured integration category auto-enables its tools on every host using `wire_application_environment` | `intergrax/applications/_shared/integration_tool_profile.py:115-238`; `environment_wiring.py:413-414` |
| Such hosts put the profile in the tool context, which meets the RAG condition | `environment_wiring.py:446-480` |
| Only the legal and local workspace hosts pass `tenant_id` | `applications/legal_application/host/wiring.py:166`; `applications/local_workspace_application/host/wiring.py:57` |
| Lab passes only a sandbox tenant. Research, dispute_sim, governed_contractor, assistant, poc_template and attestation_demo pass none, so tools bound to the host tenant refuse there. | their `host/wiring.py`; lab line 66 |

Policy and governance gates may still refuse a tool, but I found none that compares the tenant argument.

| Tools | Condition for foreign data | Does a store or port stop it? | Severity | Shipped host |
|---|---|---|---|---|
| `rag.retrieve` | Profile wired, foreign tenant named | No; a manager is built for that tenant. Without a profile, yes. | High | Enabled in lab, poc_template, dispute_sim, governed_contractor; default on in local workspace; opt-in in legal and research |
| `rag.preview_retrieval` | Same | Same | High | Not shown |
| `rag.ingest_document` | Same, or tenant in metadata only | No with a profile. Without one, `add_records` raises (`vectorstore_manager.py:188-218`). | High (poisons another tenant's index) | dispute_sim, governed_contractor; default on in local workspace, which also has an explicit allow rule (`host/policy_profile.py:17,34`); opt-in in legal and research |
| `rag.schedule_ingest_job` | Workflow orchestrator wired | No check in the tool; the worker was not checked. Reusing an active run can return its id and status (94-108). | High | Auto-enabled with an orchestrator; actual configuration not shown |
| `rag.schedule_graph_maintenance_job` | Orchestrator and `graph_rag_enabled` | Same | Medium | Not shown |
| `message_bus.get_status`, `get_result` | Task id known | No. Broker and document queues use the caller tenant; Celery and cloud queues ignore it (`celery_task_queue.py:81,105`; `cloud_task_queue.py:35-55`). | High | Auto-enabled with a bus |
| `message_bus.list_tasks` | Tenant name known | No; also reveals the task ids needed above | High | Same |
| `message_bus.cancel`, `purge_completed` | Tenant or task id known | No. Celery terminates by task id alone (155-157). | High | Same |
| `notify.send`, `send_batch`, `schedule` | Channel wired | None found; adapters not checked | Medium | Auto-enabled with a channel |
| `notify.list_scheduled`, `cancel_scheduled`, `dispatch_due` | Tenant name known | No; the binding filters by caller tenant (`scheduled_notification_binding.py:52-111`) | Medium | Binding wired (`environment_wiring.py:543`); tool enablement not shown |
| `interaction.*` reads (3) | Tenant plus user or session id | No; the binding filters by caller tenant (`session_storage_binding.py:35-99`) | High (conversation content) | Binding wired (`:542`); tool enablement not shown |
| `interaction.post_reply` | Channel wired | None found | Medium | Not shown |
| `eval.trajectory` | Run id and tenant known | No; the trace store filters by the given tenant | Medium (returns score and counts) | Not shown |
| `platform.evaluate_feature_flag` | Flag backend wired | None found | Low | Auto-enabled with a flag backend |
| `cost.get_run_budget`, `check_quota` | Several scopes wired | No | Low | Lab harness mode |
| `openai.*` (3) | Same API credential can reach the other store | Only the vendor credential | High | Not shown |
| `collaboration.*` (7) | Suite credential covers several mailboxes | Only the suite's own permissions | High | Auto-enabled with a suite |
| `billing.*` (2) | Meter wired | Only the vendor credential | Medium | Auto-enabled with a meter |
| `crm.*` (3) | CRM wired | Only the vendor credential | Medium | Auto-enabled with a CRM |
| `workflow.*` (5) | Orchestrator shared by tenants | None found | High for trigger and cancel, Medium for reads | Auto-enabled with an orchestrator |
| `database.*` (3), `graph.*` (2) | Store shared by tenants | Execution port, row security and graph store **not checked** | High if shared, otherwise none | Auto-enabled with a store |
| `braintrust.log_eval` | Backend wired | Only the vendor credential | Low | Lab harness mode |
| `rag.search_by_metadata` | Wired store tenant differs from run tenant | Yes for a foreign argument | Low | Always listed in local workspace |
| `rag.purge_collection` | Same. Extra risk: the graph store's `purge_graph` uses the given tenant unchecked, and a blank tenant can purge everything if the graph store has no scope or tenant (`cypher_rag_graph_store.py:523-543`, `inmemory_graph_store.py:370-390`). | Yes for a foreign argument, by call order only | Medium | Always listed in local workspace |
| `memory.semantic_search` | `include_ltm=False` and another user's id | Tenant yes, user no | Medium | Not shown |
| `records.*` (6) | Host names no tenant and shares the store | Reserved tenant namespace is refused; other keys are open | Medium | attestation_demo enables the bundle and names no tenant; its store is in-memory |

## 4. Reading the run tenant, and a single enforcement point

| Handler type | Can it see the run tenant today? | Source |
|---|---|---|
| `ServiceToolHandler` (all NOT BOUND and PARTLY tools whose handlers I opened) | **No.** It passes only `(ctx, request.input)`. | `intergrax/tools/core/handler.py:54-57` |
| `RunTenantScopedToolHandler` (codecraft, sandbox) | Yes; copies it into `ctx.run_tenant_id` | `intergrax/tools/core/run_tenant_handler.py:16-25` |
| Custom `WiringContextToolHandler` or `ToolHandler` | Yes, from `request.run_tenant_id`, if the author reads it | `handler.py:38`; `intergrax/tools/execution_models.py:49-50` |

| Candidate single place | What it has | Limits |
|---|---|---|
| Invoker authorization, `invoker.py:748-773` | Run state, contract and input; already refuses a context tenant mismatch and records a trace event | Nothing in the contract says which input field is a tenant |
| Invoker execution, `invoker.py:2300-2313` | Run tenant, contract and input together | Same. `_run_tenant_id` returns `None` on error (228-233), so a missing tenant needs its own refusal rule. |
| `ServiceToolHandler.execute`, `handler.py:54` | Request and context for all service tools | Does not cover custom `ToolHandler` subclasses |

**So:** one place can refuse a mismatch for inputs with a plain `tenant_id`. It cannot by itself cover:
- `metadata["tenant_id"]` in ingest, or `filters` in metadata search
- `scope_id`, `vector_store_id`, `user_id`, `customer_id` or `account_id`
- SQL, or workflow `parameters`

Those need a declaration in the contract or a check per tool.

**Points for the fixing programme**
- The host's own RAG context step fills the argument from `cfg.tenant_id`, not from run state (`intergrax/runtime/nexus/tools/catalog_context.py:175`). A central check would refuse it wherever the two differ.
- `RegistryToolExecutor` is also created at `intergrax/runtime/execution/agent_runtime_context.py:406`. Whether that path always goes through the invoker was not checked.

## 5. Existing negative tests

Searched by test name and by tenant use in `tests/`, not exhaustively. Paths are under `tests/unit/tools/providers/` unless stated.

| Tools | Foreign-tenant test |
|---|---|
| `rag.retrieve` | Without a profile only: `rag/test_rag_retrieve.py:346`. **With a profile: none found.** `rag/test_rag_scope.py:94,123` assert the rebinding to the named tenant, so a fix inside `scope.py` may need them changed. |
| `rag.ingest_document` | Argument against metadata only: `rag/test_rag_scope.py:88` (helper). Against the run tenant: none found. |
| `rag.preview_retrieval`, `rag.schedule_ingest_job`, `rag.schedule_graph_maintenance_job` | None found |
| `rag.search_by_metadata`, `rag.purge_collection` | None found at tool level; the lifecycle test uses one tenant |
| `message_bus.*` | None found. `test_celery_list_tasks_filters_tenant` (`message_bus/test_message_bus_extensions.py:78`) tests filtering, not refusal. |
| `notify.*` | None found; blank tenant only (`test_tool_input_tenant_required.py:53`) |
| `interaction.*`, `eval.trajectory`, `platform.evaluate_feature_flag`, `cost.*` | None found |
| All tools in 1B | None found |
| `memory.semantic_search` (foreign user) | None found |
| `records.*` | `records/test_records_tenant_scope.py:32`; it also asserts unscoped keys without a tenant |
| `harness.*`, `cache.*`, `hitl.*` | `test_tool_tenant_binding.py:52,69,75,90,96,116`; covers some tools of each group, against the host tenant |
| `platform` secrets | `test_platform_secret_tools_boundary.py:93` |
| `storage.*`, `workspace` export/import | `test_rw_tenant_storage_workspace_keys.py:154,169,178` |
| `ltm.write_fact` | User mismatch: `test_ltm_trusted_identity.py`. Foreign tenant: none found. |
| `codecraft.*`, sandbox | `codecraft/test_codecraft_run.py:180`; `sandbox/test_afs_w7_10_sandbox_run_tenant.py` |
| Invoker | `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_cross_tenant.py:48`; context tenant only, not the input |

## Not checked

- Workers that run the scheduled ingest and graph jobs.
- Notification, collaboration, CRM and billing adapters.
- The relational execution port and graph store isolation.
- Actual integration settings of deployed hosts, and tool enablement in the assistant host.
- Whether any host really serves several run tenants. This decides how much the host-tenant binding in 1D matters.

DONE: 112 tools ruled: NOT BOUND 50 (24 tenant or scope key, 26 other selectors), PARTLY 9, BOUND 39, NOT APPLICABLE 14; the groups in 1F are listed but not ruled.
