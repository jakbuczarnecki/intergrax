# II-W5-04 Dynamic context distribution

Status: candidate prepared in phase A. Base `46c8cad433`. Tests have since been run locally as diagnostics on the integration branch, which is not acceptance.

## Code

| Fact | Where | State |
|------|-------|-------|
| Goal reference, covered criteria, step inputs and expected evidence, constraints, own task part; typed refusals `foreign_tenant`, `stale_goal_revision`, `unknown_criterion`, `mandatory_over_budget` | `runtime/nexus/context/context_distribution.py` `scope_agent_context`, `fit_to_budget` | code exists; host does not pass the inputs |
| Dependency-only outputs and own handoffs (only when a goal or plan step is present) | `distribute_shared_context`, `bridge_shared_context_reads(own_handoffs_only=)` | code exists |
| Foreign, stale, superseded artifacts left out with a reason (always) | `distribute_shared_context` | wired through `ContextManager` |
| Manifest of included, referenced, denied: source, id, revision, freshness, token cost, reason; no content | bundle `metadata["context_manifest"]` | wired through `ContextManager` |
| Same single `ContextEngine.assemble`; engine sees the scoped block; refusal if the engine drops it | `context_manager.py` `build_agent_context_async` | code exists |
| `ContextFragment.criterion_refs` (optional, default empty) | `intergrax/context/contracts.py` | no producer yet |
| UCL summary keeps scope (only if the replaced fragments share one), strictest sensitivity, criterion refs, replaced ids | `ucl_orchestration.py` `_materialize_artifact_messages` | code exists |
| Withdrawal of a node output: history kept with `superseded`, not distributed, deleted from mirrored task memory | `ContextManager.withdraw_node_outputs`, `SharedTaskContext.withdrawn_outputs`, `save_shared_task_context`, `hydrate_shared_context_memory` | code exists; no caller |

Content permission for an artifact stays with `GovernedArtifactReadPort` at read time (II-W4-03).

## Calls needed in `runtime/nexus/execution/graph_executor.py` (owned by another task)

- Both `build_agent_context_async` sites: `build_agent_context_async(task, node, prior_outputs, accepted_goal=<AcceptedGoal of task.accepted_goal_ref>, plan_step=<PlanStep with step_id == node.node_id>)`.
- Plan revision (IIS-W3-04, `2936dad211`), next to `prior_outputs.pop` for `(*record.invalidated, *record.removed)`: `self._context_manager.withdraw_node_outputs(task, node_ids=(*record.invalidated, *record.removed), reason="plan_revision")`. A rerun recorded by `record_node_output` is current again.

## Limits

- No source on this base records expiry, so expired content is not detected; engine fragments and artifacts without a goal revision are reported `unknown`, never `current`.
- The shared task-memory namespace is task-scoped, not agent-scoped: `MemoryView` can read outputs mirrored for another agent. Session history taken from task metadata is not agent-scoped either.
- Withdrawal covers the node output only. Handoff entries and artifacts produced by that node remain.
- A `ContextDistributionRefused` reaches the host as an exception; no host handles it yet.
- The II-W5-05 note was not found on any searched branch; the W5-05 items follow the coordinator message.

## Phase B

Run `tests/unit/context/test_iis_w5_04_context_distribution.py`, `tests/unit/runtime/nexus/context/`, `tests/unit/context/test_context_contracts.py`, UCL orchestration tests and the TRACE-X P4 registry check. Not covered by a written test: engine path and UCL summary scope.

Update 2027-01-01: `tests/unit/context/test_iis_w5_04_agent_copy_minimisation.py` covers that an agent copy carries no other branch's output. Classification-based minimisation inside required evidence is not covered.

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w5_04_hosted_context.py`: each agent of a hosted run receives its own part and only its dependencies.

Defect, open: in a `graph_spec` run neither agent receives the user request; the placeholder `graph node <agent>` (`runtime/execution/application_graph_spec_to_plan.py`) replaces `task.message` (`runtime/nexus/context/context_distribution.py`, `own_part`).
