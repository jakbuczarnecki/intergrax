# II-W4-03 SharedTaskContext and artifact cooperation

State: candidate prepared in phase A. Base `11efcf2ac7` (`ii-bundle-03`). No test was run.

## 1. What exists

| Concern | Where (`intergrax/runtime/nexus/context/`) |
|---|---|
| Reference provenance: tenant, task, producer agent, execution, `GoalRevisionRef`, content digest, class, store version, label version; unknown stays `None` | `shared_task_context.py` `SharedArtifactEntry` (frozen) |
| Write under the existing version check; only the producer or the context owner (no producer id) rewrites a label | `context_manager.py` `ContextManager.put_artifact` |
| Governed read with provenance | `shared_artifact_access.py` `read_shared_artifact` |
| Permission and audit | existing `GovernedArtifactReadPort` (`artifacts/governed_access.py`); no second decision |
| Refusal reason codes | `SharedArtifactRefusal`: foreign_tenant, foreign_task, stale_revision, unknown_revision, superseded, unauthorized, unresolvable, not_producer |
| Consumer cannot mutate the source | frozen entries; shared reads and prior outputs are deep copies |
| Message delivery (W4-04 finding 1, delivery half) | `context_assembler.py` `bridge_shared_context_reads`: the node agent's messages, with sender provenance and "not an instruction" framing, in `shared_reads` and in the trimmed message; bounded by `max_prior_entries` and the context budget |
| Message visibility (finding 2) | `bundle.shared_context` and the agent task copy carry no message log |

Under an accepted revision, a reference or message of another revision, or of unknown revision, is left out or refused. Without one (`accepted_revision=None`, the default) no revision filter applies.

Wired (IMPLEMENTED, not qualified): `graph_executor.py` passes `accepted_revision` at both assembly sites and `_share_node_artifacts` calls `put_artifact` after a completed node with the producer id and goal revision. With an `artifact_store` on the host (`build_harness_host_runtime(artifact_store=...)`) the store-proven tool artifacts cited by the result are shared too; a reference of another task, or of another producer's label, is refused and recorded in `node.metadata["shared_artifact_refusals"]`.

Open: `read_shared_artifact` has no production caller. The read port is composed only by `compose_worker_artifact_services` (`runtime/execution/agent_runtime_context.py`); handing it to an agent that reads shared references belongs to host and agent runtime composition. The handoff coordinator passes no accepted revision.

## 2. Calls needed outside the write scope

| Owner file | Call |
|---|---|
| `runtime/nexus/execution/graph_executor.py` (IIS-W4-07) | `HandoffCoordinator.route_message(message, task=task, graph=graph, context=self._context_manager, from_agent_id=node.agent_id, execution_id=<node execution id>, accepted_revision=<accepted GoalRevisionRef>)` |
| same, both assembly sites | `build_agent_context_async(task, node, prior_outputs, accepted_revision=<accepted GoalRevisionRef or None>)` |
| producer of artifacts (same owner or tool runtime) | `put_artifact(task, label=..., artifact=<DurableArtifactRef>, producer_agent_id=execution.agent_id, goal_revision=<ref or None>)` |
| `tests/unit/architecture/rw_gates_contract_census_unratified.txt` | The new fields end the field-set match of `SharedArtifactEntry`: remove that one owner from the group line naming it, keeping the other four. Until then `test_nt_own_02_1_no_unratified_duplicate_contract` fails (census function run) |
| `runtime/nexus/agents/shared_context_bridge.py` | `persist_view` rebuilds `SharedTaskContext` without `messages` and without entry provenance; on the original task it would drop both. It must carry them over |

## 3. Limits

| Item | State |
|---|---|
| Listing versus reading | Assembly lists references (no content) after tenant, task and revision checks; the permission decision is made only when content is read through the port |
| Legacy `TraceArtifactRef` writes | No digest or class: listed, not readable (`unresolvable`) |
| Original `Task.metadata` | Still holds the whole log and all references; code handed the original task sees them |
| Run binding | The port default is run-bound; a cross-run read needs the existing `cross_run_grant` |
| Line pin | The W4-04 import had moved the TRACE-X P4 pinned statement to line 240; it is at 239 again |

## 4. Phase B must run

| What |
|---|
| `tests/unit/runtime/nexus/context/` (incl. new `test_artifact_cooperation_iis_w4_03.py`), `tests/unit/runtime/nexus/handoff/` |
| `tests/qualification/trace_x` P4 closed world, contract census, compat_x inventory |
| Producer/consumer trace through a wired host; tenant/ACL fixtures against the real port; independent review |

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w4_03_hosted_artifact_read.py`: producer and delegate of a hosted run over the real SQLite store and read port; unauthorized, foreign-tenant and superseded reads are refused. Open: `read_shared_artifact` still has no production caller; the test calls it from the delegate.
