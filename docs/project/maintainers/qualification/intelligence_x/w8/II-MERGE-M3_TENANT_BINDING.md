# II-MERGE-M3: tenant binding merge

Merge of `development` at `1723275211` (#2341, #2350, #2357, #2361) into `ii-integration` at `436ecb2df3`.
State: candidate prepared in phase A. Only ruff, compile and import checks were run; no test was executed.

## Rule

Development's tenant mechanism is canonical (`RunTenantBoundToolHandler`, `RagRunTenantToolHandler`, the invoker
check, `TenantBoundHostTaskExecution`). The Intelligence side keeps what only it adds: run user binding, job owner,
source path confinement, run-scoped wiring, admission, recovery and the accepted goal source.

## Conflicting files

| File | Kept from development | Kept from Intelligence | Removed as duplicate |
| --- | --- | --- | --- |
| `applications/_shared/harness_host_runtime.py` | host tenant gate, wiring tenant from `execution_tenant_id` | admission, recovery, accepted goal source; recovery now gets the run tenant | none |
| `runtime/nexus/tools/invoker.py` | wiring tenant check on the redrive path | `run_identity` on the request | none |
| `eval/handlers.py` | trajectory is `RunTenantBoundToolHandler` | registry scoping for the other eval tools | tenant check in `eval_trajectory_for_run` |
| `interaction/handlers.py` | handlers | run user and own-session checks in the service | own handler bindings |
| `message_bus/handlers.py` | handlers and reason codes | run context from the shared helper | `_for_run` ports |
| `notify/handlers.py` | handlers and reason codes | run context from the shared helper | `_for_run` ports |
| `vector_store/handlers.py` | wired-store handlers | none | `_for_run` ports, `require_run_store_tenant` |
| `rag/handler.py`, `preview_handler.py`, `index_lifecycle_handler.py`, `lifecycle_handler.py`, `list_collections_handler.py`, `graph_maintenance_handler.py` | handlers | none | `_for_run` ports |
| `rag/graph_maintenance_service.py`, `index_lifecycle_service.py` | tenant-bound job key, ports | none | `_for_run` ports, `run_scoped_idempotency_key` |
| `rag/lifecycle_service.py`, `list_collections_service.py`, `preview_service.py`, `service.py` (auto-merged) | ports | none | `_for_run` ports |
| `rag/ingest_handler.py`, `ingest_job_handler.py` | RAG refusals (`RagRunOwnerToolHandler` subclasses them) | run context, owner-bound entry points | own handler bindings |
| `rag/ingest_service.py` | tenant scope check in the port | owner binding, source confinement | tenant part of `bind_run_owner` |
| `rag/ingest_job_service.py` | `rag-tenant:` job key in the port | owner, source confinement, run user namespace (`rag-user:`) | second tenant prefix |

The ingest job key is namespaced once by user (entry point) and once by tenant (port). The graph maintenance job is
tenant-wide and has no user namespace.

## Semantic conflicts outside the conflict hunks

- `TenantBoundHostTaskExecution.bind` listed fields by name and dropped `_accepted_goal_source`. It now carries every
  field of `HostTaskExecution`.
- `launch_root_execution` (autonomous work) was a second entry point without the host tenant gate. A foreign task is
  now denied there.
- `RunTenantBoundToolHandler` did not pass the run tenant and identity into the wiring context that the Intelligence
  services read. Both run-bound bases now use `run_scoped_wiring`. RAG handlers keep the registered context.

## Session history: decision on the contradiction

Session history stays fail-closed: it needs a canonical request identity and an own session. Product code is not
changed.

One development test was adapted,
`tests/unit/tools/core/test_run_tenant_bound_tools.py::test_matching_run_tenant_reads_its_session_history`, because
it called the tool without a request identity, which this rule refuses. It now passes an identity of the run tenant
on the request and the session storage lists the session for that user; its assertions are unchanged. The sibling
test `test_session_history_without_a_request_identity_is_refused` covers the refusal. Neither test was run.

## Not changed by this merge (open)

- `message_bus.enqueue`: a model-chosen `idempotency_key` is scoped by tenant and task name, not by user.
- Open II-HW-F decisions (`collaboration.*`, `cost.check_quota`, `cost.forecast_spend`).
- II-HW-F and II-HW-I notes name `_for_run` ports that this merge removed; the table above supersedes them.

## Phase B: targeted tests

1. `tests/unit/tools/providers/test_run_tenant_binding.py`, `test_run_store_tenant_binding.py`
2. `tests/unit/tools/core/test_run_tenant_bound_tools.py`, `test_tool_tenant_isolation_gates.py`
3. `tests/unit/applications/test_host_tenant_bound_execution.py`, `test_host_tenant_gate_goal_source.py`
4. `tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py`, `test_rag_schedule_ingest_job.py`,
   `test_rag_ingest.py`, `test_source_operation_wiring.py`, `test_graph_maintenance_job.py`
5. `tests/unit/runtime/security/test_iis_w8_05_adversarial.py`,
   `tests/unit/tools/providers/eval/test_eval_critic_tools.py`,
   `tests/unit/tools/providers/message_bus/test_message_bus_extensions.py`,
   `tests/unit/tools/providers/vector_store/test_vector_store_tools.py`
6. Host tenant gate tests of the applications (`applications/*/tests/host/test_*tenant*.py`) and the LKW goal tests
