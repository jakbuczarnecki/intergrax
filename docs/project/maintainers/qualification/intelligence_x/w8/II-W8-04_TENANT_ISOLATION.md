Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W8-04 - tenant and principal isolation in cooperation (phase A candidate)

State: candidate prepared in phase A on base `00ed5e5103`; the second commit merges
`ii-w6-02-recovery-selection` first. Tests are written and imported, **not
executed**. Process-local only; nothing here is distributed isolation. Not qualified.

Owners (W1-04 section 3): `RequestIdentity`, `Task.tenant_id`, `memory/memory_scope_authority.py`.
No new identity, policy or tenant store. `contracts/agent_run.py` is unchanged.

Paths below are under `intergrax/`; line numbers are those of this candidate.

## 1. Matrix

| Path | Tenant source | Checked at | On mismatch | Gap |
| --- | --- | --- | --- | --- |
| Goal admission | `Task.tenant_id` | `runtime/execution/authority/goal_binding.py:69`; `runtime/execution/host_task.py:798` | `GoalAdmissionRefusal.TENANT_MISMATCH` | none found |
| Goal projection and evidence attribution | caller tenant of the run | `runtime/nexus/orchestration/goal_completion.py:405`, `:425` | `GoalProjectionBindingError`; `EvidenceRefusal.FOREIGN_TENANT` | none found |
| Goal in one agent's context | `Task.tenant_id` | `runtime/nexus/context/context_distribution.py:112` | `ContextDistributionRefused(FOREIGN_TENANT)` | none found |
| Goal checkpoint | run identity | `runtime/long_running/goal_checkpoint.py:127`, `:145`, `:227` | `GoalCheckpointRefusal.FOREIGN_TENANT` | not edited (IIS-W8-03) |
| Child run | inherited from the active parent execution; `ChildExecutionRunner.execute` takes no tenant (`runtime/execution/child.py:173`) | `runtime/execution/agent_runtime_io.py:157` refuses a metadata override or a missing tenant | `ValueError` | refusal is not a dedicated type |
| Shared context (outputs, handoff payloads) | `Task.tenant_id`, `Task.canonical_identity` | **closed**: `runtime/nexus/context/context_manager.py:156` | `ContextDistributionRefused(FOREIGN_TENANT)` | before this change a context of another task, so possibly of another tenant, was read and distributed; `SharedTaskContext` has no tenant field, the task binding is the only proof |
| Message routing | `Task.tenant_id` | `runtime/nexus/handoff/coordinator.py:263` | `AgentMessageRefusal.FOREIGN_TENANT` | none found |
| Message read | `Task.tenant_id` | **closed**: `context_manager.py:674`; assembly filters and records `context_distribution.py:259` | `ContextDistributionRefused(FOREIGN_TENANT)` (was an empty tuple) | the assembly view still filters, with a `DENIED` manifest entry (IIS-W5-04 behaviour kept) |
| Artifact read | `Task.tenant_id` and the caller's `ArtifactAccessContext` | `runtime/nexus/context/shared_artifact_access.py:48`; governed port in `runtime/nexus/artifacts/governed_access.py` | `SharedArtifactRefused(FOREIGN_TENANT)` | none found |
| Artifact write | `Task.tenant_id` | `context_manager.py:629` durable scope; **closed** `:625` rewrite of another tenant's label | `SharedArtifactRefused(FOREIGN_TENANT)` | a plain trace reference carries no tenant of its own; it is stamped with the task's |
| Artifact in a handoff | `Task.tenant_id` | **closed**: `coordinator.py:142` | handoff invalid, `artifact_refusal` set, node fails, no retry (was: label existence only) | none found |
| Tool | runtime state from the canonical request | `runtime/nexus/tools/tool_runtime.py:195`, `uaep_tool_gateway.py:71`; memory view `runtime/task_memory/memory_view.py` | `MemoryViewAccessDenied` | tool authorisation itself is Governance's |
| Memory scope | `RequestIdentity` | `memory/memory_scope_authority.py:38`; **closed** `:42` foreign `user_id` on any scope kind; plane binding `memory/default_memory_control_plane.py:392` | `MemoryControlAccessDenied` | session ownership: next rows |
| Shared context through the agent bridge | the stored context's `task_id` | **closed**: `runtime/nexus/agents/shared_context_bridge.py:57`, `:81` | `SharedArtifactRefused(FOREIGN_TASK)`, stored context unchanged (was: read as is, or silently overwritten) | `load_view` takes no task id (section 3) |
| Shared context into an execution and task memory | the execution's task id | **closed**: `runtime/nexus/uaep/uaep_executor.py:1194`, checked before shadow workspace, sandbox, context or memory are attached | `SharedArtifactRefused(FOREIGN_TASK)` | retry handling of this raise not verified |
| Session resume | caller's `user_id` | **closed**: `runtime/nexus/session/session_lifecycle.py:54` | `MemoryControlAccessDenied` | no production caller today (section 3) |
| Evidence persistence | event tenant and routing tenant | `runtime/events/persistence_contract.py:441` | `EvidenceTenantRoutingMismatchError`, zero write | **open**: with neither tenant present `:460` returns `""`, so a tenant-less event is accepted (owner: runtime events) |
| Experience write | `ExperienceScope` against publisher grants | `memory/trusted_experience_service.py` `publish` | `ExperienceAuthorizationDenied` | `delete` and legal hold take a scope but no identity |
| Experience read | `ExperienceRetrievalQuery.scope` | `select_references`, exact scope equality | empty result | **open, IIS-W7-03**: the caller chooses the scope; no identity is checked. The only consumer found is `runtime/adaptive/` (other campaign) |

## 2. Lines for other owners

- `runtime/nexus/execution/graph_executor.py:1761` (IIS-W4-06): a failed handoff keeps only error
  strings; `validation.artifact_refusal` is available for a typed record. `put_structured_output`
  and `record_node_output` can now raise `ContextDistributionRefused` for a foreign context, which
  only the context build catches; elsewhere it stops the run.
- `tools/providers/interaction/service.py` (`interaction.list_sessions`, `get_last_input`,
  `get_session_history`): the handlers pass `tenant_id`, `user_id` and `session_id` from the tool
  arguments to storage and compare none of them with the run identity. Whether a check upstream
  constrains these arguments was **not verified**. **Open**, owner: interaction tools.

Legitimate paths under a different task id were looked for by reading and none was found: graph
nodes copy the task (`graph_executor.py` `model_copy`, `to_runtime_request` keeps `task_id`), the ACP
bridge passes it on (`runtime_request_bridge.py:53`), and `acp_run` projects a new context only when
none is stored. No exception rule was added.

## 3. Known limits and open decisions

- Task memory is keyed by tenant and task; the `shared` namespace inside it is not split per agent.
  Not a tenant or principal gap; per-agent scope stays with IIS-W5-04.
- `shared_context_bridge.load_view` and `acp_run` reuse a stored view without comparing it with the
  run's task id; the port gives `load` no task id. A later `persist` keeps the stored binding.
- Session history: no production request path that loads a session by a caller-supplied id was found
  (`RuntimeState.session` is never assigned, `HistoryLayer` and `get_or_create_session` have no
  caller). The check sits in `get_or_create_session`, the only method that receives both the session
  id and the caller's user id; it protects future callers. A session or caller without a user id is
  not checked. No evidence of multi-user sessions was found (`ChatSession` has one `user_id`; only
  the workspace must match). `get_session` and `get_history` stay keyed `(tenant_id, session_id)`.
- `AgentMessage` has no runtime producer (no construction outside tests found). Routing and read
  checks exist and are exercised only by tests.
- Tenant-less evidence events (matrix) and the experience read (IIS-W7-03) stay open.
- HTTP user principals without a side-effect rule: recorded by W1-03; not re-verified here. It
  refuses rather than shares, so it is not an isolation leak.

## 4. II-OPR-06.17 obstacle signals

Added to `TENANT_ISOLATION_ATTEMPT` in `runtime/execution/reliability/default_failure_classifier.py`;
modules and members were checked by import. Left out: `MemoryControlAccessDenied` (also raised for a
missing `session_id` or `user_id` and for missing configuration, which are not attempts) and
`SharedArtifactRefusal.FOREIGN_TASK` (a task mismatch within one tenant is not a tenant attempt).
`ContextDistributionRefusal.FOREIGN_TENANT` is also raised by the context manager on a task mismatch,
since the task binding is the only tenant proof of a shared context.

## 5. Tests

`tests/unit/runtime/security/test_iis_w8_04_cooperation_isolation.py`: one negative case per path
bridge, execution attach, session resume and obstacle routing cases, and one mixed two-tenant case on the IIS-W8-01 admission (round-robin grant, bounded queue share of
the noisy tenant, no marker of one tenant in the other's context). Per-tenant resource and trace
observations from a real run are not produced; they need an executed run.

## 6. Message bus and document listing (IMPLEMENTED)

- `message_bus.enqueue` (catalog entry point): the model's idempotency key is stored as
  `mbus:` + SHA-256 of the JSON list (run user, task name, key). A caller that passes `identity`
  keeps its key. A task enqueued earlier under the raw key is not deduplicated against the new one.
- The tool invoker now passes the governed task into its tool threads; without it the catalog
  `message_bus.enqueue` refused every call with `producer_identity_required`.
- Open, not changed: `message_bus.get_status`, `get_result`, `list_tasks`, `cancel` and
  `purge_completed` (`tools/providers/message_bus/service.py`) are confined to the tenant only, and
  the stored task carries no owner for them to check, so one user reaches another user's task in the
  same tenant. No existing contract demands user scope there.

Tests: `tests/unit/tools/providers/message_bus/test_message_bus_idempotency_scope.py`.

- IMPLEMENTED: with a store manager bound to a namespace or workspace, `rag.list_documents`,
  `rag.get_document` and `rag.search_by_metadata` stay inside it (the store's own listing filters the
  tenant only) and `rag.purge_collection`, which removes the whole tenant, is refused
  (`tools/providers/rag/index_lifecycle_service.py`). Tests:
  `tests/unit/tools/providers/rag/test_rag_lifecycle_bound_scope.py`.

## Several processes on one host (IMPLEMENTED, not qualified)

DEC-07 option B: real worker processes over one throwaway native PostgreSQL 17 on 127.0.0.1
(`testing_support/native_postgresql_cluster.py`), tests in `tests/integration/distributed/`
(`integration`, `network`). Local runs are diagnostics, not qualification. No claim about several hosts.

`test_iis_w8_04_multiprocess_isolation.py`: a process of another tenant cannot read, list, cancel, renew or claim
the owner's rows, ledger entry or budget. Isolation is the tenant argument of the store calls: a process that
names the owner reads its rows. The processes share one database role and the ledger files.
