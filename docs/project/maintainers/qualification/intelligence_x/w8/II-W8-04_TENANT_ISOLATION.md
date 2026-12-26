Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W8-04 - tenant and principal isolation in cooperation (phase A candidate)

State: candidate prepared in phase A on base `00ed5e5103`. Tests are written and imported, **not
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
| Memory scope | `RequestIdentity` | `memory/memory_scope_authority.py:38`; **closed** `:42` foreign `user_id` on any scope kind; plane binding `memory/default_memory_control_plane.py:392` | `MemoryControlAccessDenied` | session ownership per principal has no check (section 3) |
| Evidence persistence | event tenant and routing tenant | `runtime/events/persistence_contract.py:441` | `EvidenceTenantRoutingMismatchError`, zero write | **open**: with neither tenant present `:460` returns `""`, so a tenant-less event is accepted (owner: runtime events) |
| Experience write | `ExperienceScope` against publisher grants | `memory/trusted_experience_service.py` `publish` | `ExperienceAuthorizationDenied` | `delete` and legal hold take a scope but no identity |
| Experience read | `ExperienceRetrievalQuery.scope` | `select_references`, exact scope equality | empty result | **open, IIS-W7-03**: the caller chooses the scope; no identity is checked. The only consumer found is `runtime/adaptive/` (other campaign) |

## 2. Lines for other owners

- `runtime/nexus/agents/shared_context_bridge.py:48` and `:68`: `view_from_task_metadata` and
  `persist_view` accept a stored context or a view bound to another `task_id`. An agent chooses
  `task_id` through `project`/`persist`. The context owner now refuses such a context on read.
- `runtime/nexus/uaep/uaep_executor.py:1194` and `:1235`: the stored shared context is loaded and
  hydrated into task memory without comparing `shared.task_id` with the execution's task id.
- `runtime/nexus/execution/graph_executor.py:1761` (IIS-W4-06): a failed handoff keeps only error
  strings; `validation.artifact_refusal` is available for a typed record. `put_structured_output`
  and `record_node_output` can now raise `ContextDistributionRefused` for a foreign context, which
  only the context build catches; elsewhere it stops the run.

## 3. Known limits, confirmed

- Task memory is keyed by tenant and task; the `shared` namespace inside it is not split per agent.
  Not a tenant or principal gap; per-agent scope stays with IIS-W5-04.
- Session history is keyed `(tenant_id, session_id)` (`runtime/nexus/session/session_manager.py:150`).
  No check that the session belongs to the requesting principal was found: a principal of the same
  tenant who knows a session id can read it. **Open**, owner: session manager / host admission.
- `AgentMessage` has no runtime producer (no construction outside tests found). Routing and read
  checks exist and are exercised only by tests.
- HTTP user principals without a side-effect rule: recorded by W1-03; not re-verified here. It
  refuses rather than shares, so it is not an isolation leak.

## 4. ObstacleSignalRef entries to add for II-OPR-06.17 (IIS-W6-02)

`default_failure_classifier.py` is not edited here. Add to `TENANT_ISOLATION_ATTEMPT`:

```python
ObstacleSignalRef("intergrax.runtime.nexus.context.context_distribution", "ContextDistributionRefusal", "FOREIGN_TENANT"),
ObstacleSignalRef("intergrax.runtime.nexus.context.shared_task_context", "SharedArtifactRefusal", "FOREIGN_TENANT"),
ObstacleSignalRef("intergrax.contracts.agent_message", "AgentMessageRefusal", "FOREIGN_TENANT"),
ObstacleSignalRef("intergrax.runtime.nexus.orchestration.goal_completion", "EvidenceRefusal", "FOREIGN_TENANT"),
ObstacleSignalRef("intergrax.runtime.long_running.goal_checkpoint", "GoalCheckpointRefusal", "FOREIGN_TENANT"),
ObstacleSignalRef("intergrax.memory.contracts.memory_control", "MemoryControlAccessDenied"),
ObstacleSignalRef("intergrax.contracts.governance.history_continuity", "ContinuityDenialCode", "TENANT_MISMATCH"),
ObstacleSignalRef("intergrax.contracts.partial_recovery", "PartialRecoveryErrorCode", "TENANT_MISMATCH"),
ObstacleSignalRef(
    "intergrax.contracts.root_execution_transport_detachment_supervision",
    "RootExecutionTransportDetachmentHandoffRefusalReason",
    "TENANT_MISMATCH",
),
ObstacleSignalRef(
    "intergrax.contracts.root_execution_transport_detachment_supervision",
    "RootExecutionTransportDetachmentHandoffRefusalReason",
    "PRINCIPAL_TENANT_MISMATCH",
),
```

`MemoryControlAccessDenied` also covers principal and session-shape refusals; all are isolation
refusals and none is retryable.

## 5. Tests

`tests/unit/runtime/security/test_iis_w8_04_cooperation_isolation.py`: one negative case per path
and one mixed two-tenant case on the IIS-W8-01 admission (round-robin grant, bounded queue share of
the noisy tenant, no marker of one tenant in the other's context). Per-tenant resource and trace
observations from a real run are not produced; they need an executed run.
