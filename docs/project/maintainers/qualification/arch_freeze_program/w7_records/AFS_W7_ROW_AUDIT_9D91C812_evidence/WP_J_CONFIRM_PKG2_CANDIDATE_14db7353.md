# Confirmation of the delta f8aae017..14db7353 (not a verdict)

Item AFS-W7-05-P184, work package J, independent row auditor. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

Heads: S = `f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (read before). S2 = `14db7353cbb8aa74cf25cd76210d3f368e660809` (branch `afs-final-repair-package-2`, pull request 2317, not merged, not pinned). Changed paths taken from git (38 files). This read counts for nothing until I state a verdict at a pinned M3. No row status, register or manifest was changed. Generated manifests, the manifest README, the held-path freeze file and the ladder and fingerprint pins were not counted. No Operator answer is assumed on any open point.

Abbreviations: `ARCH` = `docs/project/architecture`, `SAT` = `ARCH/satellites`, `GUIDE` = `docs/project/technical/guides`.

## What the orchestrator has to know first

1. Every fact I named at S is closed at S2.
2. My earlier reads missed a whole class of facts: canonical documents that name functions, methods and class members that do not exist. I had compared class names, paths, modules, imports and commands, not function names or `Class.member` references. The facts below were already in the text at S (one exception, added by this delta: section 2, fact N3; the line `SAT/ORCHESTRATION_production_gates.md:857` was edited by the delta and kept a name of fact N1).
3. At S2 I therefore give WOULD FAIL for FRZ-DOC-01, FRZ-DOC-02, FRZ-DOC-03 and FRZ-DOC-04, although at S I gave WOULD PASS for the last three. The change comes from what I found, not from the delta.
4. DOC-02, DOC-03 and DOC-04 close with two small document edits (N2 and N8). DOC-01 does not: hand correction of the list below is possible, but the list is not proven complete. A mechanical check of documented symbols, or an Operator decision on the residue, is needed before the pin if a new cycle is to be avoided.

## Point 2: facts named at S

| Row | Fact | Still true at S2 | File and line at S2 |
|---|---|---|---|
| FRZ-DOC-01 | F2a `L1Gateway` | no | `SAT/NEXUS_EXECUTION_FLOW_extended_depth.md:577` names the current surface |
| FRZ-DOC-01 | F4a `DegradationLadder` | no | `ARCH/UNIFIED_CONTEXT_LIFECYCLE.md:348` |
| FRZ-DOC-01 | F4d `QueuedNexusExecutionAdapter` | no | `GUIDE/APPLICATION_CREATION_GUIDE.md:37`, `GUIDE/AGENT_CREATION_GUIDE.md:829`, `SAT/ORCHESTRATION_production_gates.md:579,857,915` |
| FRZ-DOC-01 | F4f `IdempotentToolInvoker` | no | `SAT/TOOLS_runtime_config_reference.md:12` |
| FRZ-DOC-01 | F4g Elasticsearch vector store class | no | `ARCH/INTEGRATIONS.md:651-652` |
| FRZ-DOC-01 | imports from `intergrax.integrations` | no | `GUIDE/AGENT_CREATION_GUIDE.md:952-954,970-972`; `SAT/PLATFORM_FOUNDATION_extended_depth.md:245-247` |

## Section 2: facts that would by themselves fail FRZ-DOC-01 at S2

Each names code that is not in the tree, as current. Held path: no, for all. Severity I would give the row: MEDIUM.

| No. | Fact (what exists instead) | File and line | Cause key | Smallest closing action |
|---|---|---|---|---|
| N1 | `mount_harness_task_routes` (exists: `mount_canonical_harness_task_routes`, `intergrax/applications/_shared/harness_task_routes.py:145`; a test asserts the old name is absent) | `SAT/ORCHESTRATION_production_gates.md:857,903,913`; `SAT/RELIABILITY_FAILURE_AND_HITL_production_gates.md:61`; `SAT/TIER3_APPLICATION_ENVIRONMENT_extended_depth.md:464,477`; `SAT/TIER3_APPLICATION_ENVIRONMENT_production_gates.md:43,273,347,661` | DOC01-NONEXISTENT-SYMBOL | name the current function and recheck the host claims beside it |
| N2 | `invoke_runtime_bound_tool` and `BoundToolGateway._invoke_sandbox`, described as paths that skip `RuntimeToolInvoker`. In code every call goes `BoundToolGateway.invoke` -> `RuntimeToolGateway` -> `ToolRuntime.invoke` -> invoker (`intergrax/runtime/nexus/tools/uaep_tool_gateway.py`); `is_runtime_bound_tool` has no caller | `SAT/TOOLS_selection_and_plugins.md:319-357` (names at 324, 340, 355) | DOC01-REMOVED-DISPATCH-PATH | replace the routing block, the "no `RuntimeToolInvoker`, no pipeline" sentence and the sandbox row with the single path |
| N3 | Comment "`normalized()` sets use_rag": `ToolInvocationPlan` has no `use_rag`; `normalized()` only removes duplicate ids (`tool_runtime.py:31-58`). Added by this delta | `SAT/TOOLS_selection_and_plugins.md:377` | DOC01-FALSE-BEHAVIOUR | delete the comment |
| N4 | `IntegrationProfile.resolve` (exists: `resolve_from_profile`, `slug_for_category`, `instance_for_category`) | `ARCH/INTEGRATIONS.md:129,832`; `ARCH/PLATFORM_PLUGINS.md:683`; `ARCH/TOOLS.md:655`; `SAT/PLATFORM_PLUGINS_provider_qualification.md:578`; `GUIDE/AGENT_CREATION_GUIDE.md:1741`; `GUIDE/EXTENSION_AUTHOR_GUIDE.md:253,269,288` | DOC01-NONEXISTENT-SYMBOL | name `resolve_from_profile` |
| N5 | `migrate_legacy_spine_payload()` and `legacy_spine_type` (nearest: `legacy_spine_payload_to_typed`) | `ARCH/OBSERVABILITY.md:2480` | DOC01-NONEXISTENT-SYMBOL | state what reads old journals now |
| N6 | `PluginQualificationEvidence` under "CURRENT STATE" | `ARCH/PLATFORM_PLUGINS.md:875` | DOC01-NONEXISTENT-SYMBOL | remove the name |
| N7 | `CoreLLMStep`, `inject_tool_traces_system_context`, `EnginePlan` in current flows (`ARCH/REASONING_AND_COGNITION.md` calls `EnginePlan` retired) | `ARCH/CONTEXT_ENGINEERING.md:436`; `SAT/TOOLS_runtime_config_reference.md:229`; `ARCH/TOOLS.md:738`; `SAT/TOOLS_selection_and_plugins.md:189` | DOC01-NONEXISTENT-SYMBOL | name the current step and `NexusPlan` |
| N8 | Gate script `check_legacy_package_boundaries.py` listed as enforcing a boundary; no such file | `GUIDE/AGENT_CREATION_GUIDE.md:3014` | DOC01-ABSENT-GATE | delete the row |

N9, members that the named class does not have (cause key DOC01-NONEXISTENT-SYMBOL; closing action: name the real member or remove the claim):

| Named | Real | File and line |
|---|---|---|
| `AgentContract.skill_ids` | `skills` | `SAT/UNIFIED_EXECUTION_RUNTIME_runtime_extended.md:245`; `GUIDE/AGENT_CREATION_GUIDE.md:1363`; `GUIDE/HARNESS_ENVIRONMENT.md:167` |
| `ApplicationBuildContext.policy_bundle`, `.integration_profile`, `.prompt_registry` | no such fields | `SAT/UNIFIED_EXECUTION_RUNTIME_runtime_extended.md:232,244`; `GUIDE/AGENT_CREATION_GUIDE.md:1362,1808,1955,1987` |
| `RuntimeExecutionContext` fields `trace`, `domain_context` | not fields | `SAT/AGENT_CONTRACTS_AND_ASSEMBLY_extended_depth.md:209,211` |
| `AgentContract.state_schema` | none | same file, 1563 |
| `AgentBinding.llm_slice`, `StepLLMRouter.set_hint` | none | same file, 1828 |
| `MemoryProfile.default_scope` | `scope_boundary` is the nearest field | same file, 1304 |
| `AgentRegistry.query` | `find_by_capability` | same file, 2074 |
| `ReliabilityProfile.idempotency_store` | `idempotency_enabled` | `SAT/AGENT_CONTRACTS_AND_ASSEMBLY_production_gates.md:114` |
| `AgentStepRecord.state_snapshot`, `PolicyVerdictRecord.message` | none; `reason` | same file, 330,331 |
| `PolicyEngine.evaluate_tool_call` | `evaluate_*` methods, none for tool calls | `SAT/RELIABILITY_FAILURE_AND_HITL_production_gates.md:51` |
| `AgentEngine.execute` | `run`, `run_agent` | `ARCH/UNIFIED_EXECUTION_IMPLEMENTATION_MAP.md:61` |
| `ContextCompiler.classify_candidates`, `ContextEngine.resolve_ucl_context_plan` | module functions, not members | same file, 285; `ARCH/UNIFIED_CONTEXT_LIFECYCLE.md:416` |
| `NexusWorkerRuntime.run_task` | `execute_payload` | `ARCH/BACKGROUND_TASKS.md:199` |
| `ToolRuntime.execute` | `invoke` | `ARCH/REASONING_AND_COGNITION.md:91,568` |
| `ApplicationSecurityProfile.scan_tool_calls` | none | `SAT/TOOLS_selection_and_plugins.md:394` |
| `ToolCatalogEmbedder.embed` | `index_for_registry` | same file, 229 |
| `IntegrationProfile.lab_stack()` | preset function `lab_stack()` | `SAT/TIER3_APPLICATION_ENVIRONMENT_extended_depth.md:578` |
| `IntegrationRegistry.resolve` | `get`, `list_by_*` | `SAT/INTEGRATIONS_provider_catalog.md:237`; `SAT/PLATFORM_FOUNDATION_extended_depth.md:236` |
| `CatalogSourceProvider.resolve` | `resolve_package` | `ARCH/AGENT_DISTRIBUTION.md:923` |
| `SessionManager.append` | `append_message` | `ARCH/MEMORY.md:463` |
| `ContextManager.record` | `record_node_output` | `SAT/ORCHESTRATION_production_gates.md:627` |
| `OrchestrationProfile.long_running` | `long_running_enabled` | same file, 76 |
| `ApplicationEnvironmentProfile.orchestration`, `.reliability` | `orchestration_profile`, `reliability_profile` | `ARCH/ORCHESTRATION.md:325`; `SAT/RELIABILITY_FAILURE_AND_HITL_extended_depth.md:125` |
| `RuntimeArchitectureGovernanceBridge.record_shadow_observation` | `record_shadow_run_evaluation` | `SAT/NEXUS_EXECUTION_FLOW_extended_depth.md:558` |
| `TenantConnectionIntegrationFactory.create_integration` | `create_late_bound_integration` | `GUIDE/VENDOR_KNOWLEDGE_PLUGIN_AUTHOR_GUIDE.md:667` |
| `TerminalExecutionDiagnosticPort.dispatch` | `dispatch_terminal_execution` | `ARCH/OBSERVABILITY.md:2018` |
| `AdaptationEngine.analyze` | `run` | `SAT/ADAPTIVE_HARNESS_INTELLIGENCE_extended_depth.md:808` |
| `RuntimePolicyBundle.budget` | no such field | `GUIDE/AGENT_CREATION_GUIDE.md:2461`; `SAT/UNIFIED_EXECUTION_RUNTIME_runtime_extended.md:1525` |

Borderline, not counted: prohibitions (`AdaptationEngine.propose`, also in the system invariants; `AgentRegistry.from_agents`; `WorkItem.assignee_id`; `WorkArtifactVersion.status`; `ObservabilityEmitter.emit_problem`), target, planned, option, legacy or retired-banner text, shorthand for a real function under another owner (`UserProfileManager._require_user_identity_match`, `DecisionSystemIntegrationFactory.filter_admitted_adapter_providers`, `PolicyDecision.require_human`, `TaskExecutionOptions.autonomy_level`, `NexusLoop.context_manager` and `.evaluation_registry`, which are private attributes), integration plan tables (`SignalCollector.emit`), stage names `ToolsStep`, `RagStep`, `HistoryStep`, and the concept names `TaskMemory`, `InstanceGuard`, `AgentPackageTrust`. The runtime-depth satellite of the execution runtime calls itself historical in places; its lines above also stand in a current guide except 1525.

## Point 3: the rows

| Row | Result at S | Result at S2 | Places read | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-DOC-01 | WOULD FAIL (MEDIUM) | WOULD FAIL (MEDIUM) | section 2 | N1 to N9; held path no | all places, and a symbol check over the canonical set |
| FRZ-DOC-02 | WOULD PASS | WOULD FAIL (MEDIUM), DOC02-SECOND-TOOL-PATH | `SAT/TOOLS_selection_and_plugins.md:319-357`; `ARCH/TOOLS.md:36,96` | one canonical document says 18 runtime-bound tools and `sandbox.exec` run without `RuntimeToolInvoker` or pipeline; the other and the code say the invoker is the single execution path. Closing action: N2 | N2 |
| FRZ-DOC-03 | WOULD PASS | WOULD FAIL (LOW), DOC03-OWNER-ABSENT-CODE | N2 and N8 places | execution ownership of sandbox and runtime-bound calls, and enforcement of a boundary, are given to code that does not exist. Closing action: N2, N8 | N2, N8; ownership manifest |
| FRZ-DOC-04 | WOULD PASS | WOULD FAIL (LOW), DOC04-ABSENT-GATE | `GUIDE/AGENT_CREATION_GUIDE.md:3014`; regenerated layer manifest; tier gates | the code side passes (91 units, 0 forbidden edges); the document claims an enforcement that does not exist, the same kind of stale enforcement statement I counted at `9d91c812`. Closing action: N8 | N8; published manifests and drift check |
| FRZ-DOC-05 | WOULD PASS | WOULD PASS | new log search contracts; `test_d4_public_api_manifest.py`; public contract boundary gate | tests pass; the published manifest is stale by design until the pin | regenerated contract manifest, drift check |
| FRZ-DOC-06 | NOT DETERMINABLE (O) | NOT DETERMINABLE (O) | - | with the Operator | Operator answer |
| FRZ-OWN-01 | WOULD PASS | WOULD PASS | `observability_backend.py`, `_log_search_wire.py` | each new contract has one definition; the tool output type is a tool DTO | ownership gate and manifest |
| FRZ-OWN-02 | WOULD PASS | WOULD PASS | same, tool service | no duplicate contract | dedupe tests, contract census |
| FRZ-OWN-03 | WOULD PASS | WOULD PASS | composition manifest regenerated at S2; not-composed gate | gate exit 0. Observation for the debt rows: 10 NOT_COMPOSED entries, one with `reopen_trigger_occurred`; EX-L-14 still NOT_COMPOSED with a pending gate | construction ownership gate |
| FRZ-OWN-04 | WOULD PASS | WOULD PASS | `web_search_resolution.py` | resolves through the existing catalog; registry bypass gate exit 0 | named nodes of my verdict |
| FRZ-OWN-05 | WOULD PASS | WOULD PASS | tool service, shared wire module | the second parsing path in the tool is removed | discovery and dedupe tests |
| FRZ-PLG-01 | WOULD PASS | WOULD PASS | `LogSearchBackend` | runtime-checkable Protocol, consumed through the contract | EBH-5 factory pass |
| FRZ-PLG-02 | WOULD PASS | WOULD PASS | same | an external backend fits structurally without a core patch | external implementation tests |
| FRZ-PLG-03 | WOULD PASS | untouched by S..S2: result at S stands | - | - | as at S |
| FRZ-PLG-04 | WOULD PASS | WOULD PASS | `web_search_resolution.py`, `websearch_executor.py` | selection is explicit, no default slug and no silent skip | selection tests |
| FRZ-PLG-05 | WOULD PASS | untouched by S..S2: result at S stands | - | - | as at S |
| FRZ-PLG-06 | WOULD PASS | untouched by S..S2: result at S stands | - | - | as at S |
| FRZ-PLG-07 | WOULD PASS | untouched by S..S2: result at S stands | - | - | as at S |
| FRZ-PLG-08 | NOT DETERMINABLE (O) | NOT DETERMINABLE (O) | - | with the Operator | Operator answer |

The change at S2 for DOC-02, DOC-03 and DOC-04 applies equally to S and to the G2 text: the places are older than the delta. My PASS on FRZ-DOC-02 at earlier heads did not rest on a read of the N2 section.

## Limits of this read

- Canonical set as before (`ARCH`, capability architecture, `GUIDE`, `README.md`, `AGENTS.md`, the documentation map, two maintainer architecture documents).
- Compared now in addition: function names removed in history, snake_case names absent from code (only verb-prefixed names reviewed out of 435), capitalised names in fenced blocks, `Class.member` references, script basenames. Not compared: member references through variables or prose, signatures, described behaviour, diagrams without symbol names. The list is not proven complete.
- Line numbers were checked with `grep -n` for most places; take the named symbol as the key.

## Runs at S2

| Run | Exit |
|---|---|
| `check_arch_freeze_manifest_drift.py generate --root . --out <temporary directory>` | 0 |
| `scripts/gates/check_not_composed_reachability.py --closed-world`; `scripts/check_no_upward_application_imports.py`; `scripts/maintenance/` `check_agents_no_tier3_imports.py`, `check_agent_registry_bypass.py`, `check_closed_world_tier_gate.py`, `check_intergrax_no_applications_imports.py` | 0 each |
| `pytest tests/qualification/pdc_x/d4/test_d4_public_api_manifest.py tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py` | 0, 26 passed (two earlier attempts exit 4: wrong path, unknown option; nothing ran) |
| temporary read scripts (symbol, import, member and script-name sweeps) | 0 |

Not run: drift unit tests, drift `check` mode, log search and websearch unit tests, broad suites.
