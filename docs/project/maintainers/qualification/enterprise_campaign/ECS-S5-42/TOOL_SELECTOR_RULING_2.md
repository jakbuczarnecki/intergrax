# ECS-S5-42-SEL2: tenant and resource selector gaps, current state

- **Tree:** `D:/Projekty/_wt/intergrax/ec-integration`. The commit named in the task is `6a7888927e7b29e7e33d122019b6bfc8416358ad`; I had no shell, so I did not verify HEAD.
- **Method:** static reading and search only. No tests were run and nothing was changed.
- **Paths:** relative to the tree root. `P/` means `intergrax/tools/providers/`, and `S/` means `intergrax/applications/_shared/`.

- Made by an AI session (read-only reviewer), not an external audit. Stored by the campaign session as returned.

## Result

**I found no reachable gap on a shipped host.** Seven rows are still open, four are partly closed and six are closed.

The nearest to reachable is `database.describe_schema`. It is registered and wired on every shipped host, including hosts that name no tenant. Nothing shipped calls it.

| Tool | State now | File:line | Severity if enabled (multi-tenant) | Reachable now | Cheapest repair before first enabling |
|---|---|---|---|---|---|
| `rag.search_by_metadata` | CLOSED | `P/rag/index_lifecycle_handler.py:43`; `intergrax/tools/core/run_tenant_handler.py:61-71` forces the run tenant | - | Enabled in local_workspace; gap closed | None |
| `rag.purge_collection` | CLOSED | `P/rag/index_lifecycle_handler.py:47`; graph purge gets a non-blank tenant, `graph_lifecycle_sync.py:31-39` | - | Enabled in local_workspace; gap closed | None |
| `rag.delete_documents` | PARTLY CLOSED | Vector store tenant checked at `P/rag/lifecycle_handler.py:19`; graph delete passes no tenant at `P/rag/lifecycle_service.py:40` | LOW-MEDIUM: could delete B's graph entries, only if the graph store is unbound or bound to B | Not enabled by any shipped host list; can be added by an environment tool-id setting | Also require the graph store's bound tenant to equal the run tenant |
| `vector_store.*` (4) | CLOSED | `P/vector_store/handlers.py:32-48` | - | Not auto-enabled | None |
| `openai.*` (3) | STILL OPEN | Caller's `vector_store_id`: `P/openai_vector_store/service.py:122-134, 164-173`; used at 181 (query), 238 (upload), 293 (clear) | HIGH: read, add to or clear B's vector store | Not registered by any shipped host | Resolve the id from a per-tenant mapping and refuse any other |
| `collaboration.*` (7) | STILL OPEN | `P/collaboration/handlers.py:34-67`; `P/collaboration/service.py:44, 65, 78, 86, 110, 121, 133` | HIGH: act on any mailbox or user the suite credential covers | Not registered; no shipped host configures a suite | Bind the suite and the mailbox or user to the run tenant |
| `database.query`, `database.execute` | PARTLY CLOSED | Default adapter refused at `P/database/handlers.py:28-32`; the execution-bound port runs the caller's SQL with no row filter, `intergrax/integrations/execution_bound_configured_relational_store_port.py:132-173` | HIGH if tenants share a database: read or change B's rows | Registered, but needs an execution port no shipped host supplies (`P/database/service.py:45-46`) | Require the port to declare a database dedicated to the run tenant; refuse otherwise |
| `database.describe_schema` | STILL OPEN | `P/database/handlers.py:43-44`; `P/database/service.py:88-141` reads the host store directly | LOW: table and column names only, no rows | Registered and wired on every shipped host (`S/integration_tool_profile.py:158-162`); no shipped caller (note 1) | Apply the query/execute refusal, or drop it from auto-enable |
| `graph.run_query`, `graph.get_node` | PARTLY CLOSED | `run_query` refused only when graph_rag is on, `P/graph/handlers.py:30-34`, else raw Cypher at `P/graph/service.py:26-27`; `get_node` at 42-48 returns a node that has no tenant property | HIGH: raw Cypher reads or changes B's graph | Not registered; no shipped host configures a graph store | Refuse `run_query` on any shared store; treat a node without a tenant as not found |
| `document.parse`, `document.parse_preview` | PARTLY CLOSED | Limited to host-wide read roots, not per tenant: `P/document/handlers.py:20-30` | MEDIUM: read B's files under a shared root | Registered in local_workspace (tenant-bound) and `parse_preview` in research; no shipped caller | Make the read roots per tenant |
| `workflow.*` (5) | STILL OPEN | `P/workflow/handlers.py:27-44`; `P/workflow/service.py:37, 45, 55, 60, 71` | MEDIUM; `cancel_run` HIGH: read, start or cancel B's runs | Not registered; no orchestrator configured | Store the owning tenant per run and check it |
| `billing.*` (2) | STILL OPEN | `P/billing/handlers.py:16, 20`; `P/billing/service.py:27, 41` | MEDIUM: use B's billing customer | Not registered; no meter configured | Derive the customer from the run tenant |
| `crm.*` (3) | STILL OPEN | `P/crm/handlers.py:18, 22, 26`; `P/crm/service.py:32, 44, 57` | MEDIUM: read or change B's CRM records | Not registered; no CRM configured | Bind the CRM connection to the run tenant |
| `records.*` (6) | CLOSED | `P/records/handlers.py:37-46`; `P/records/service.py:49-57` | - | Called by the attestation_demo agent; the old live defect is closed | None |
| `memory.semantic_search` | CLOSED | `P/memory/handlers.py:52`; `P/memory/service.py:191-198` | - | Not auto-enabled | None |
| `braintrust.log_eval` | STILL OPEN | `P/braintrust/handlers.py:11-12`; `P/braintrust/service.py:13-27` | LOW: writes into a shared eval project | Enabled by lab `tool_wiring.py:89`, but needs an eval backend no shipped host supplies (`observability/resolve.py:40-45` raises) | Tag entries with the run tenant and bind the project |
| `hitl.submit_response` | CLOSED | `P/hitl/handlers.py:28-45`; `P/hitl/service.py:132-148` | - | Gap closed | None |

## Notes

**1. `database.describe_schema`, checked twice.** Every shipped integration preset sets a relational store, so the tool is enabled automatically. I checked each route that could call it:

- **Agent code:** shipped agents call only `records.put`, `rag.ingest`, `rag.retrieve`, `workspace.write_file` and `workspace.search`. The tool-selection qualifier accepts tool ids from the request, but offers the model schemas for the two workspace tools only (`tool_selection_job.py:58-89, 135-138`).
- **Agent skills:** none of the skills used by shipped agents lists it. Three data skills do (`intergrax/skills/providers/data/manifests.py:9, 31, 66`), but no shipped agent uses them.
- **LLM planner:** it is built from the whole registry, and `tools_mode` defaults to `auto` (`host_runtime_config.py:204`). It runs only on a `nexus.tools` or `nexus.capability_plan` request, and no shipped code sends one.
- **Declarative actions:** the kernel runs `requested_actions`, but no shipped agent returns any.
- **MCP:** no shipped host passes a catalog tool invoker, so MCP clients can list and describe tools but not call them.

**2. What currently protects this tool.** On a host without a tenant, the protection is the absence of a caller, not a tenant check:

- The invoker's tenant check returns early when no tenant is wired (`intergrax/runtime/nexus/tools/invoker.py:766-768`), and so does the host gate (`host_tenant_gate.py:33`).
- attestation_demo, intergrax_assistant and poc_template wire no tenant.
- lab is gated only when `LAB_SANDBOX_TENANT_ID` is set.
- legal, research and dispute_sim can run without a tenant outside strict mode.
- Outside strict mode, a request can also widen an agent's tool allow-list (`intergrax/agents/configure_run_strict.py:123-124`).

A new agent that uses a data skill or the planner route on such a host would make this gap live.

**3. Operator configuration can change these answers.**

- governed_contractor accepts a full integration profile from the environment (`manifest.py:19`). Configuring a category there auto-enables its tools, including collaboration, workflow, billing, CRM and graph.
- legal, research and local_workspace accept extra tool ids from the environment.
- The environment overrides in dispute_sim and legal host wiring change only the notification channel.

**4. `database.query` and `database.execute`.** The refusal names one adapter type, so any other port is accepted. The composition that supplies the execution-bound port is imported only by tests.

**5. Severities.** Mine agree with the old ruling. `rag.delete_documents`, `vector_store.*` and `document.*` are not in its table, so those ratings are mine alone.

## Residuals

**(a) Direct `ToolRegistry.register()` without `wiring_tenant_id`: latent, LOW.**
- `intergrax/tools/registry/runtime.py:42-57` still accepts it without refusal.
- I found no shipped case for a tenant-sensitive tool. The provider bundles omit the argument, but those I sampled give their handlers a wiring context, which carries the tenant when the host names one.
- No `register()` call under `applications/` registers a catalog tool.
- Repair: refuse registration when a tenant-sensitive contract has neither a wiring context nor `wiring_tenant_id`.

**(b) `P/rag/run_tenant.py`: latent, LOW; neither half is reachable.**
- **Blank tenant:** lines 31-37 return a key without a namespace. Both callers (`ingest_job_service.py:92`, `graph_maintenance_service.py:29`) sit behind a handler that refuses a missing run tenant. Repair: raise on a blank tenant.
- **Graph store:** lines 63-70 check only the vector store. In shipped composition both stores come from one RAG stack, built only for a named tenant (`S/environment_wiring.py:397-407, 589-595`). Only `rag.delete_documents` depends on this. Repair: check the graph store's tenant in the same place.

## Not checked

- HEAD, tests and any runtime behaviour.
- **Residual (a):** provider bundles from `hitl` onward alphabetically, and the base class of every handler. "No shipped case" rests on the sample.
- **Residual (b):** that the graph store bootstrap's caller really passes the tenant.
- Whether the declarative-action route applies an agent's tool allow-list. I saw none passed in `catalog_declarative_invoker.py:132-211`, but did not trace the later checks.
- Tools that appear only in `TOOL_TENANT_ARGUMENT_INVENTORY.md` and not in the ruling or the task list.
- Real deployment environment values. "Reachable" here means the shipped defaults and code.

DONE: 17 rows covering all listed tools: 6 closed, 4 partly closed, 7 still open; 0 reachable on a shipped host (nearest: `database.describe_schema`, registered and wired but with no shipped caller).
