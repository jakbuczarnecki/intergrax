Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# II-HW-G - stored shared context of another task (phase A candidate)

Base `f7a2a5780f`. Tests are written and were **not run**.

## 1. Verified gaps and fix

| Report (IIS-W8-04) | Found in code | Change |
|---|---|---|
| `shared_context_bridge.load_view` returns a stored context without a task check | confirmed | `load_view` requires `task_id`; a mismatch raises `SharedArtifactRefused(FOREIGN_TASK)`; `NexusSharedContextAccess.load` passes the request task id |
| `acp_run` reuses a stored view without a task check | confirmed for every access implementation, including the neutral one | `acp_run` returns a failed `AgentRunResult` (`VALIDATION_FAILED`, message `shared context refused (foreign_task)`) before any step; the stored view is unchanged |

A refusal, not a fresh context: a later `persist` of a fresh context would overwrite the other task's
entry on the neutral path. `acp_run` does not raise `SharedArtifactRefused` itself because agent
authoring imports nothing from Nexus (HARNESS-01).

Tenant: neither `SharedTaskContext` nor `SharedContextView` carries a tenant, so the task binding is
the check. Artifact entries and messages carry their own tenant and their read paths check it.

A request without `task_id` gets a newly minted one, so it is now refused a stored context. This
includes reusing one `AgentRunRequest` object for a second run without `task_id`.

## 2. Callers that must keep working (established by reading, not run)

- Same-task run through the engine: `runtime_request_bridge.py:53` sets `metadata["task_id"]` from
  the `RuntimeRequest` (`agent_engine.py` ACP branch).
- Graph node reading the outputs of earlier nodes: `context_manager.apply_to_task` writes the context
  into a `model_copy` of the same task, so the task id is unchanged.
- Child execution reading its parent's view: `runtime/execution/child.py` runs under the parent's
  task id (`peek_active_execution_task_id`); no child with its own task id that reads a parent view
  was found.
- UAEP execution attach already refuses a foreign task (`uaep_executor.py`), same reason code.
- Resume: the task is reloaded with its task id. A direct caller of `run_acp_session` must pass the
  same `task_id` again.

## 3. Events without a tenant - change needed, contract not changed

`resolve_event_tenant_id` (`runtime/events/persistence_contract.py:460`) returns `""` when neither
the route nor the event has a tenant. `RuntimeEvent.tenant_id` is optional.

Writers that can produce no tenant: `RuntimeEventBus.publish` and `record` without a route tenant
(`event_bus.py:395`), fed by `RuntimeExecutionContext.emit_tool_event` without a canonical identity
(`contracts/runtime_execution_context.py:191`), `context_skill_recording.py` when the active recorder
was bound without a tenant, and `trace_middleware.py` with a hook subject without a tenant. Other
constructors pass a variable; whether each of them is always set was **not verified**. Governance
evidence and the security audit trail pass an explicit tenant.

Who can see such an event:

- in-memory and SQLite stores accept `""` on append; their `list_*` methods do not validate the
  reader's tenant, so only a reader passing `tenant_id=""` gets the event. A reader with a real
  tenant never does: the event is missing from that tenant's run and task history.
- `get_by_event_id` rejects `""` in all three stores, so it cannot be read by id.
- the document store rejects `""` on append (`build_runtime_event_identity_claim`), so the same
  write behaves differently per backend.

Exact change (owner: runtime events):

1. Give each writer above a run tenant, or have it not persist.
2. Then replace `return ""` at `persistence_contract.py:460` with a typed `ValueError` subclass
   ("tenant_id is required"), so all backends refuse the write alike.
3. Validate the reader's tenant in `list_*` of the in-memory and SQLite stores with
   `_validate_persistence_tenant_id`.

Step 2 before step 1 would stop executions: `event_bus.py:395` calls the resolver outside its `try`.
