# II-W1-03 - Product connectivity along the canonical path

Item: IIS-W1-03. Base source: `e500a5d7f1a6f85705870447be5212d3e7f2faf5`.
State: a candidate prepared in phase A. Every row below is a static source reading: it says that code
exists and how it is wired. No behaviour is proven; the probe (section 6) has not been executed.

Path prefixes: `lkw/` = `applications/local_workspace_application/`, `rt/` = `intergrax/runtime/`,
`sh/` = `intergrax/applications/_shared/`.

## 1. Host and representative goal

Host: `lkw/` (Local Workspace). Among the hosts read it declares a multi-node `graph_spec` with its
own orchestration triggers (`lkw/host/environment_profile.py:64-80`), uses catalog tools, runs STRICT
with Collaborative Work governance and a runtime policy evaluator
(`lkw/host/host_runtime_composition.py:188-290`), and wires terminal persistence and functional
evidence (`lkw/host/factory.py:195-205`). The other hosts were not traced hop by hop; the choice is a
judgement, not a ranked measurement.

| Goal | Entry | Why |
| --- | --- | --- |
| G1 (representative) | `POST /v1/local_workspace/run`, capability `local.workspace.synthesize` (or `.pipeline`) | Orchestration path through NexusPlan and the decision gate, ending in a side-effecting tool |
| G2 (contrast) | Managed indexing, `local.workspace.index`, principal `lkw.managed_workspace` (`lkw/workspaces/document_indexing.py:370-395`) | The only policy-allowed effect, but a direct agent path (no NexusPlan, no decision gate) |

Composition: `activate_local_workspace_reference_production_authority`
(`lkw/host/background_worker_main.py:122-151`) then `create_local_workspace_process_app`
(`lkw/host/main.py:52`) -> `create_local_workspace_backend_app` (`lkw/host/factory.py:123`) ->
`build_harness_host_runtime` (`sh/harness_host_runtime.py:319`). The stores of the reference
composition are process-local (`sh/production_process_composition.py:91-120`).

## 2. Call-path map (G1)

Wired: D = by default, P = only by profile/configuration, N = not at all.
Identity: G goal (`message`/`task_id`), T tenant, Pr principal, R run/attempt/execution, B budget.

| # | Caller | Callee | Identity carried | Wired |
| --- | --- | --- | --- | --- |
| 1 | `lkw/serving/fastapi_router.py:153` `POST /run` | `bind_run_request_identity` `:110` | T, Pr from body or auth context (`body_or_context` outside PROD, `lkw/host/settings.py:386`) | D |
| 2 | `fastapi_router.py:70-84` builds `Task` | `LocalWorkspaceTaskExecutor.execute` `lkw/host/task_executor.py:54` | G, T, Pr, `canonical_identity`; no R, B | D |
| 3 | `task_executor.py:51` | source-scope guard `lkw/host/source_scope_authority.py:97-98` (`factory.py:250`) | Task; grant checked only when `allowed_source_ids` is present | D |
| 4 | guard | `HostTaskExecution.execute` `rt/execution/host_task.py:629` | mints/resolves R (`:655-665`); workspace from metadata, else fabricated `harness-workspace:{tenant}` (`sh/harness_admitted_root_governance_identity.py:26-27`) | D |
| 5 | `host_task.py:775` | `_admit_root_governance_identity` | T = `task.tenant_id`, Pr = `task.user_id` (`harness_admitted_root_governance_identity.py:14-32`) | D, permissive policy (`sh/harness_root_execution_launch_wiring.py:19-29`; `harness_host_runtime.py:818-832`) |
| 6 | `host_task.py:788` `launcher.launch` | `DefaultRootExecutionLauncher.launch` `rt/governance/default_root_execution_launcher.py:60` -> `ExecutionRuntime.execute` `rt/execution/runtime.py:349` | R, authority, B ledger factory (`nexus_host_execution.py:64-65`) | D; budget values for this host: unknown |
| 7 | strategy router (`host_task.py:408-445`) | `TaskBoundOrchestrationDelegate.execute` `rt/execution/orchestration.py:205` | Task, R | P: pipeline suffix or `local.workspace.pipeline`/`.synthesize`; other capabilities take the direct agent path (`host_task.py:272-316`) |
| 8 | `orchestration.py:143` | `NexusLoop.handle_task` `rt/nexus/nexus_loop.py:894` | G, T, Pr, R | P |
| 9 | `nexus_loop.py:990` | `NexusPlanningRunner.run` `rt/nexus/orchestration/planning_runner.py:83` | T, Pr as policy scope | P; deterministic planner and classifier, no model (`rt/execution/host_orchestration_planner_classifier_wiring.py:176-248`) |
| 10 | `nexus_loop.py:1002-1006` | `plan_to_execution_graph`, `NexusGraphRunner.run` `rt/nexus/orchestration/graph_runner.py:301` | Task, plan | P |
| 11 | `rt/nexus/execution/graph_executor.py:922` | `ChildExecutionRunner.execute` `rt/execution/child.py:134` | child R, requested budget and permission scopes | P |
| 12 | `graph_executor.py:1046-1068`, `:1153` | strategy router -> `AgentEngine.run_with_result` `rt/nexus/agents/agent_engine.py:115` | `RuntimeRequest`, injected tool invoker, `allowed_tools` | D |
| 13 | agent engine | `UAEPExecutor.execute` `rt/nexus/uaep/uaep_executor.py:276` | `workspace_id=request.workspace_id`; tool invoker applied `:358` | D |
| 14 | agent step `agents/local_synthesizer/steps/synthesize_job.py:250-262` | `BoundToolGateway.invoke` `rt/nexus/tools/uaep_tool_gateway.py:58-85` (set `uaep_executor.py:450`) | run_id, T; request id derived from task_id | D; needs caller metadata `shadow_workspace` (`synthesize_job.py:215-230`) |
| 15 | bound gateway | `RuntimeToolGateway.invoke` `rt/nexus/tools/tool_gateway.py:98-200` | access policy | D |
| 16 | gateway | `catalog_dispatch.invoke_catalog_tool_request` `rt/nexus/tools/catalog_dispatch.py:238` -> `RuntimeToolInvoker.invoke` `rt/nexus/tools/invoker.py:390` | R, B (tool-call accounting) | D (catalog tools reach the invoker, not `ToolRuntime.invoke`) |
| 17 | `invoker.py:901` | meaningful-side-effect authorization `:976` `boundary.authorize` | active T, workspace, Pr = `task.user_id` (`tool_invocation_meaningful_side_effect.py:32-70`) | P: built only for production mode (`sh/harness_meaningful_side_effect_authorization_wiring.py:132-215`) |
| 18 | `graph_runner.py:481` | `evaluate_agent_execution_flow` `rt/decision_flow_host.py:161` | identity seed `graph.final` | P: structural stage only (`:106-133`), `max_revisions=0`, UAEP step off |
| 19 | `nexus_loop.py:1025` | `_finish_task` `:1037` -> `_commit_durable_terminal_authority` `:1355-1400` | T, task_id, R | D |
| 20 | host terminal publisher `host_task.py:464` | `publish_host_task_terminal_runtime` `nexus_loop.py:1409` | task_id, run_id, attempt_id, execution_id | D |

Evidence: tool-plan evidence in `ToolRuntime` records `workspace_id=state.tenant_id`
(`rt/nexus/tools/tool_runtime.py:145-292`), a different workspace value than hop 4 establishes.
Functional evidence attaches from `tool_wiring_context.extras` (`uaep_executor.py:455-461`).

## 3. Unbound ports on the path

Owner is the composition that should bind it; "harness" = `sh/` host assembly, "LKW" = `lkw/host/`.

| Port | Default at this host | Should bind |
| --- | --- | --- |
| Root execution authority admission | `AllowingRuntimeExecutionPolicyAdmission` even in STRICT: no `strict_production_serving_execution_tenant_binding` | LKW |
| Admitted workspace identity | fabricated from tenant when metadata lacks `workspace_id` | LKW |
| `_recovery_admission`, `_execution_capacity_admission` | `None` (never set by `rt/execution/nexus_host_execution.py:58-81`) | harness |
| `_run_budget_persistence`, `_deadline_authority_resolver`, `_root_child_work_ingress` | `None` (not passed at `sh/harness_host_runtime.py:833-848`) | harness |
| `post_run_governance` | `None` (LKW passes none) | LKW |
| Side-effect profile/policy rule for user principals | only `rag.ingest_document` for `lkw.managed_workspace` (`lkw/host/indexing_governance.py:31-75`, `lkw/policy/rules/product.yaml`) | LKW |
| Decision finalization payload codecs | strict SQLite store built without codecs (`rt/execution/decision_finalization_composition.py:36-60`) | harness |
| Live decision commit | no live-path caller of `commit_authoritative_outcome`; the only non-conformance callers are `decision_finalization_persistence.py:82` and recovery (`decision_recovery.py:352`), by text search | Nexus graph runner / harness |
| Model adapter in agents | `PrefixStubLLMAdapter` in `build_agent_runtime_context` of all three LKW agents | agents |

## 4. Bypass candidates

Found by reading; none has been exercised. "Outside" = no admission on that call or no ToolRuntime.

| Candidate | Where | What is skipped | Certainty |
| --- | --- | --- | --- |
| Live access connector call | `lkw/workspaces/hybrid_ask_execution.py:643` `handler.execute`, reached through `:1086` | external read outside ToolRuntime; own deadline and binding checks only | call read; whether an Execution root is active: unknown |
| Indexed retrieval in hybrid ask | `hybrid_ask_execution.py:1009` | direct retriever call, not a tool | call read; same unknown |
| Ask answer model calls | `lkw/workspaces/ask_service.py:238-240`, `hybrid_ask_service.py:430-431` | host LLM invoked after the Execution returns, outside it | read; governance inside the adapter: unknown |
| Background worker | `lkw/host/background_worker_factory.py:79`, `:129` | uses unguarded `runtime.execution` (no source-scope guard); still canonical `HostTaskExecution` | read |
| MCP entry | `lkw/host/factory.py:498-502` | guarded execution but no LKW enricher (no capability allowlist, no tool-invoker attach by it); default capability `local_indexer.basic` | effect of the missing enricher: unknown |
| Recovery/restore of an existing execution | `host_task.py:743-773` | `Execution.execute` without the launcher's root authority admission | read |
| Internal harness entry `execute_root_task` | `rt/execution/orchestration.py:213` | not used by LKW by text search | read |
| Managed workspace routes and purge | `lkw/workspaces/knowledge_materialization_purge.py` (direct document-store deletes) | mutations without Execution admission; workspace creation self-provisions authority (`factory.py`, `on_workspace_created`) | not traced per route |

## 5. Missing links, in the order they block a goal from admission to verified outcome

1. Admission: root authority admission is permissive and the workspace identity can be fabricated
   (hops 4-5). It does not stop a goal; it makes the admitted identity unverifiable.
2. Admission to Execution: no recovery or capacity admission, budget persistence, deadline resolver
   or child-work ingress (section 3).
3. Orchestration: only trigger capabilities reach NexusPlan; the default `local.workspace.search`
   takes the direct agent path, where success is the agent's own declaration
   (`host_task.py:205-234`).
4. Effect: an HTTP user principal has no side-effect profile or policy rule, so
   `workspace.write_file` (side-effecting, `intergrax/tools/providers/workspace/bundle.py:65-72`) is
   expected to be refused or parked for human approval at hop 17. This is the first link expected to
   stop G1; phase B confirms.
5. Model and retrieval: agents use a stub adapter; retrieval and ingest need a live embedding
   provider. No real reasoning hop can be claimed.
6. Verification: structural only, one stage, no revision.
7. Outcome: the decision verdict is not durably finalized on the live path; only the terminal
   outcome commit is.

## 6. Probe

`scripts/qualification/intelligence_x/connectivity/ii_w1_03_connectivity_probe.py` (compiled and
linted, not executed). It composes the real host, sends G1 through `POST /run`, observes hops with
`sys.setprofile` (no replacement), refuses non-loopback and provider-port connections, and writes
`report.json` with entrypoint, per-hop identities, response, and identity/reference columns of the
SQLite stores under its `--out` directory. In-memory stores leave no receipts there.

Phase B has to:

- run it at the recorded baseline SHA and keep `report.json`;
- confirm that the host composes and starts in this environment, and which hops are observed;
- confirm hop 17 and the resulting task state and receipts;
- check that `sys.setprofile` covers the test client's worker threads (an unobserved hop is not proof
  of absence until then);
- resolve the "unknown" entries of sections 2 and 4; G2 and the bypass candidates are not probed.
