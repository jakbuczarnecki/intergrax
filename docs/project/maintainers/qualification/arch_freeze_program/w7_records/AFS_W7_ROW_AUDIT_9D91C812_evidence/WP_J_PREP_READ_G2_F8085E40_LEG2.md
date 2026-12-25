# Preparation read at G2 f8085e40, second leg (not a verdict)

Item AFS-W7-05-P147, work package J, independent row auditor. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

Tree read: G2 `f8085e40f474460bf00fa8cc0357d539f4cecd53` (pinned by the delegate under OD-AF-51, not ratified by the Operator). Candidate of the verdicts: `9d91c8120c83b6de36e1d7f164f78e351ee97002`. No M3 candidate exists. Nothing here is a verdict; it counts for nothing until a verdict is stated at a pinned M3. A repair package in progress was not merged and is not read. No row status, register or manifest was changed.

Abbreviations: `ARCH` = `docs/project/architecture`, `SAT` = `ARCH/satellites`, `GUIDE` = `docs/project/technical/guides`, `MAN` = `docs/project/maintainers/qualification/arch_freeze_program/manifests`.

## Part A: FRZ-DOC-01 and FRZ-DOC-03

### Where the bound of the two rows comes from

The matrix rows are "canonical docs match code" (`FRZ-DOC-01`) and "ownership docs current" (`FRZ-DOC-03`), evidence class documentation and composition manifests. Their PASS condition deltas name examples (A4-010, PDC-D4-R016, D1-R009, D5-R017, PDC-D7-R011/R022/R023, D1-R021, D8-R001, A2-029). The row text does not narrow "canonical docs" to those examples. I took as canonical what `DOCUMENTATION_MAP.md` routes readers to: `ARCH`, `docs/project/capabilities/architecture`, `GUIDE`, `MAN`, plus the root README, `AGENTS.md`, the map itself, `DEPENDENCY_OWNERSHIP.md` and `LAYER_BOUNDARY_HARDENING.md`. A document or section that declares itself proposed, target, historical or a migration record is not counted as a statement about the code.

Method: a mechanical comparison of backticked class-style names, repository paths, file names and function calls in those documents with the files and words of the tree at G2, then a reading of the candidate lines. "Does not exist" below means no definition or no occurrence in `intergrax`, `agents`, `applications` or `testing_support`.

### Named deltas at G2

| Delta | State at G2 |
|---|---|
| A4-010 (`GOVERNED_EXECUTION.md` certification wording) | Answered by dated notes at lines 26-28 and 50 |
| PDC-D4-R016 (TL-FIX-D plan row) | `maintainers/plans/TIER3_APPLICATION_ENVIRONMENT.md:130` says Done |
| D1-R009 (AC-4 status) | `ARCH/AGENT_DISTRIBUTION.md:2002` says CLOSED |
| D5-R017, PDC-D7-R011, PDC-D7-R022, PDC-D7-R023 | Text present in `ARCH/EXPERIMENTATION_AND_DEVELOPER_EXPERIENCE.md`, `ARCH/BACKGROUND_TASKS.md`, the plan section A.1 and the runtime hub |
| D1-R021 | Owner recorded in `PDC_OWNERSHIP_MATRIX.md:15` |
| D8-R001 | Rated PASS by the PDC-X D8 audit report |
| A2-029 (EBH-6 auditor basis, named by the `FRZ-DOC-01` delta) | Still `BLOCKED_EXACT_AUTHORITY` (`ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md:313`). Not a document-to-code fact; it depends on the Operator point on auditor independence. I do not rate around it. |

### FRZ-DOC-01: facts that by themselves fail the row

No closing action below changes a held path.

| # | Fact | File and line | Cause key | Smallest closing action |
|---|---|---|---|---|
| F1 | Manifest README names `ac333eac` as generation commit; index, manifests and summary name `e1d9dc03` | `MAN/README.md:3,56` | DOC01-STALE-TEXT | Correct the two SHAs |
| F2a | Retired Critic runtime given as implementation (`CriticOrchestrator`, `L0Gateway`, `critic_wiring.py`, `CriticTraceEmitter`, `evaluator_loop_executor.py`, `EvaluatorLoopExecutor`) | `ARCH/CODE_CRAFT.md:298`; `SAT/CODE_CRAFT_extended_depth.md:57`; `SAT/NEXUS_EXECUTION_FLOW_extended_depth.md:569-572,577`; `SAT/UNIFIED_EXECUTION_RUNTIME_runtime_extended.md:270` | DOC01-RETIRED-CRITIC | Name the Decision Verification path or mark retired |
| F2b | `CriticProfile` and other Critic names given as current configuration or tools | `SAT/AGENT_CONTRACTS_AND_ASSEMBLY_extended_depth.md:583,589`; `SAT/TOOLS_selection_and_plugins.md:406,805` (and 416); `SAT/TOOLS_runtime_config_reference.md:86` (`CriticEvalToolClient`); `ARCH/LLM_ADAPTERS.md:678`; `SAT/LLM_ADAPTERS_routing_failover.md:176`; `SAT/ORCHESTRATION_production_gates.md:511`; `SAT/TIER3_APPLICATION_ENVIRONMENT_production_gates.md:42,345`; `SAT/TIER3_APPLICATION_ENVIRONMENT_extended_depth.md:120`; `SAT/REASONING_AND_COGNITION_extended_depth.md:372`; `SAT/OBSERVABILITY_extended_depth.md:45,79` (line 401 of that file says the path no longer exists) | DOC01-RETIRED-CRITIC | Same |
| F2c | Developer guide instructs to use critic files, classes, tests and a check script that do not exist | `GUIDE/AGENT_CREATION_GUIDE.md:2598-2644,3021,3055` | DOC01-RETIRED-CRITIC | Rewrite the section for Decision Verification or remove it |
| F4a | Context provider classes that do not exist (`MemoryContextProvider`, `RagContextProvider`, `ToolOutputContextProvider`, `GraphPriorContextProvider`, `SystemInstructionsProvider`, `PolicyOverlayProvider`, `DegradationLadder`) | `ARCH/CONTEXT_ENGINEERING.md:201,503,504,505,506,507,508,534`; `SAT/CONTEXT_ENGINEERING_extended_depth.md:277-279` | DOC01-NONEXISTENT-SYMBOL | Name the builtin provider ids and collectors of `intergrax/context/providers/builtin.py` |
| F4b | Data model stated as "Implemented ... contracts only" (line 903) lists types that do not exist: `ConversationSnapshot`, `ConversationMessageRef`, `MessageGroup`, `OptimizationArtifact` union with `TextArtifact`, `FragmentSetArtifact`, `ToolCatalogArtifact`, `StructuredDataArtifact`, `OptimizationCandidate`; `ConversationLedger` | `ARCH/UNIFIED_CONTEXT_LIFECYCLE.md:910,916-958,1102`; `ARCH/MEMORY.md:281` | DOC01-NONEXISTENT-SYMBOL | Mark the absent types as target or align with `intergrax/runtime/context_lifecycle` |
| F4c | A document that says it describes existing architecture only names classes that do not exist: `CrossModelBehavioralAnalysisEngine`, `CapabilityProfileEngine`, `MetricsProvider`, `ReportProvider`, `EnterpriseAdaptationEngine`, `ScenarioProvider`, `StrategyAnalyzerProvider` | `ARCH/DECISION_SYSTEM_ARCHITECTURE.md:160,174,252,318,364` | DOC01-NONEXISTENT-SYMBOL | Use the names of `testing_support/decision_e2e/model_matrix` |
| F4d | Current execution and platform paths name absent code: `NexusTaskExecutionAdapter` and `QueuedNexusExecutionAdapter` (listed as legacy tokens by the BG-01 gate), `NexusTaskClassifier`, `RoutingEvaluatingAdapter`, `require_active_decision_checkpoint_persistence()` | `ARCH/NEXUS_EXECUTION_FLOW.md:750`; `ARCH/ORCHESTRATION.md:412`; `ARCH/UNIFIED_EXECUTION_IMPLEMENTATION_MAP.md:172,195`; `ARCH/DECISION_SYSTEM.md:362` | DOC01-NONEXISTENT-SYMBOL | Name the existing symbol or remove the row |
| F4e | Memory names that do not exist: `SessionTurnIndexService`, `UserLongtermMemoryStep`, `CompileContextStep`, `ProceduralMemoryStore`, `create_sqlite_integration()`, `HistorySummaryPromptBuilder` | `ARCH/MEMORY.md:103,411,616`; `ARCH/MEMORY_ARCHITECTURE.md:556`; `SAT/MEMORY_extended_depth.md:13,17,206`; `SAT/REASONING_AND_COGNITION_extended_depth.md:351`; `SAT/PLATFORM_FOUNDATION_extended_depth.md:146` | DOC01-NONEXISTENT-SYMBOL | Name the existing store, strategy or factory |
| F4f | Governance, reliability, tools and runtime names that do not exist: `DecisionGovernedSideEffectCoordinator` (the module has functions, no such class), `HitlRunner`, `ValidationEngine`, `SandboxAdapter`, `validate_step()`, `PolicyRuleHandlerPlugin`, `IdempotentInvoker`, `IdempotentToolInvoker`, `ToolResult`, `ToolCategoryTaxonomy`, `AgentCertification` (row marked Done), `FinalResponseComposerProfile` | `ARCH/GOVERNED_EXECUTION.md:38,718`; `ARCH/CODE_CRAFT.md:372`; `SAT/UNIFIED_EXECUTION_RUNTIME_runtime_extended.md:272,349,528,719,1386`; `ARCH/RELIABILITY_FAILURE_AND_HITL.md:261`; `SAT/ORCHESTRATION_production_gates.md:234`; `ARCH/TOOLS.md:445`; `ARCH/MEMORY.md:163`; `ARCH/CONTEXT_ENGINEERING.md:278`; `SAT/TOOLS_selection_and_plugins.md:257`; `SAT/TIER3_APPLICATION_ENVIRONMENT_production_gates.md:802`; `ARCH/NEXUS_EXECUTION_FLOW.md:506` | DOC01-NONEXISTENT-SYMBOL | Name the existing symbol or mark as concept |
| F4g | Extension, observability and integration contracts that do not exist: `TelemetryProvider`, `TelemetryEnricher`, `TelemetryCollectionContext`; `DetectionResult`, `VisionInferenceRegistry`; `register_vendor_knowledge_plugin()`, `build_tenant_connection_integration_factory_registry()`; `ElasticsearchSearchIntegration`; `RetrievalEngine` | `SAT/OBSERVABILITY_extended_depth.md:645-660`; `SAT/PLATFORM_FOUNDATION_extended_depth.md:624,625`; `GUIDE/VENDOR_KNOWLEDGE_PLUGIN_AUTHOR_GUIDE.md:118,493`; `ARCH/INTEGRATIONS.md:653`; `GUIDE/SYMBOL_INDEX.md:25` | DOC01-NONEXISTENT-SYMBOL | Name the existing API, mark as target, or remove |
| F5 | Paths that do not exist: agent contracts `intergrax/runtime/nexus/agent`; evidence tests `tests/unit/intergrax/hosting/` (the tests are under `tests/unit/hosting`); proof owner `token_optimization/proof/` (the directory is `proofs`) | `GUIDE/SYMBOL_INDEX.md:36`; `ARCH/APPLICATION_HOSTING.md:372`; `docs/project/capabilities/architecture/satellites/TOKEN_OPTIMIZATION_domain_architecture_cross_references.md:141` | DOC01-NONEXISTENT-PATH | Correct the three paths |

Severity I would give: MEDIUM.

Borderline, not counted as failing on their own, to be handled in the same pass if convenient: names that read as concepts (`AgentInstallation`, `TaskPolicy`, `SkillCatalog`, `OrchestrationDefinition`, `ResolutionRecord`, `WorkArtifactVersionId`, `MergePolicy`, `InstanceLease`, `ToolsStep`, `ToolsAgent`, `EventCatalog`, `TraceWriter`, `HumanDecisionStore` at `ARCH/CODE_CRAFT.md:373`, where the class is `SQLiteHumanDecisionStore`).

### FRZ-DOC-03: facts that by themselves fail the row

| # | Fact | File and line | Cause key | Smallest closing action | Held path |
|---|---|---|---|---|---|
| F3 | Retired Critic named as owner of contracts, verdict semantics, verdict on correctness, verification ownership | `ARCH/CODE_CRAFT.md:81,296,535`; `ARCH/RELIABILITY_FAILURE_AND_HITL.md:57,428`; `ARCH/REASONING_AND_COGNITION.md:422` | DOC03-RETIRED-OWNER | Name the Decision System / Decision Verification | no |
| F6 | Ownership or responsibility statements naming absent code: sequencing owner `DecisionGovernedSideEffectCoordinator`; HITL lifecycle `HitlRunner`; "Memory owns ... `SessionTurnIndexService`"; the domain boundary table of Context Engineering (F4a); the responsibility lines of F4c | `ARCH/GOVERNED_EXECUTION.md:38,718`; `ARCH/CODE_CRAFT.md:372`; `ARCH/MEMORY.md:103`; `ARCH/CONTEXT_ENGINEERING.md:503-508`; `ARCH/DECISION_SYSTEM_ARCHITECTURE.md:160,174,318` | DOC03-NONEXISTENT-OWNER | As in F4; one edit closes both rows | no |

The manifest and owner-record parts of `FRZ-DOC-03` showed no open fact. Severity I would give: LOW.

### Completeness

The list is not complete in my judgement. Unread parts of the scope: class names inside fenced code blocks and diagrams (including SVG assets) that are not backticked; snake_case names and bare module names except file names and backticked calls; whether statements about behaviour, status, counts and test results are true (only existence of names was compared); documents under `docs/project/maintainers` other than those listed above, `overview`, and Markdown files under `intergrax/` and `applications/`. A repair should therefore end with a repeated sweep, not with these line numbers alone. Most F4 to F6 statements are older than this delta; my earlier legs did not report them.

## Part B

| Row | Verdict at `9d91c812` | This read | Places read at G2 | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-DOC-02 | FAIL (MEDIUM) | WOULD FAIL (MEDIUM) | lines of F3; the lines named by my verdict | The statements of my verdict are corrected, but F3 still gives the Critic an authority that `ARCH/DECISION_SYSTEM.md` gives to the Decision System (cause key DOC02-CRITIC-AUTHORITY; correct the F3 lines; no held path). The other delta documents are unchanged. | F3 lines, the two SVG captions |
| FRZ-DOC-05 | PASS | WOULD PASS | contract manifest, `tests/qualification/pdc_x/d4/test_d4_public_api_manifest.py` | Manifest drift check exit 0 at G2 (first leg); the row's test file 7 passed (own run, this leg) | Drift check; regenerate if the repair moves declarations out of `intergrax/contracts` |
| FRZ-OWN-01 | PASS | WOULD PASS | `integrations/contracts/document_parser.py:43-75`, `core/plugins/admission.py`, ownership manifest | New media contracts and the admission step have one owner each | Ownership gate and drift check |
| FRZ-OWN-02 | PASS | WOULD PASS | `document_parser.py:54`, `speech_provider.py:34` | `MediaTranscriber` (local media, translation and VTT) stands beside `transcribe(audio_uri)`; different operations, not a duplicate contract. This is my judgement. | PDC-X D8 dedupe tests and the contract census: needs run at M3 |
| FRZ-OWN-03 | PASS | WOULD PASS | application roots forwarding plugin admission; `check_not_composed_reachability --closed-world` (first leg, exit 0) | Same composition owners | Construction ownership gate |
| FRZ-OWN-04 | PASS | WOULD PASS | `core/plugins/first_party.py`; `runtime/nexus/agent_router.py` unchanged | The platform entry-point list recognises, it grants no authority and is not a second registry; `check_agent_registry_bypass` exit 0 (first leg) | Named nodes of my verdict |
| FRZ-OWN-05 | PASS | WOULD PASS | callers of `admit_entry_point_specs`; `websearch/providers` and the catalog adapters | One shared admission step; `discovery.py` unchanged; search providers are wrapped, not copied | PDC-X discovery and dedupe tests |
| FRZ-PLG-01 | PASS | WOULD PASS | new contracts, evaluator surfaces | New mechanisms expose Protocol contracts; no new evaluator class | EBH-5 factory pass and named nodes |
| FRZ-PLG-02 | PASS (evidence file) | WOULD PASS | `rag/**/bootstrap` diff scope | Excluded layer unchanged; chunker entry-point load now passes admission | External chunker tests: needs run at M3 |
| FRZ-PLG-03 | PASS | WOULD PASS | `core/plugins/discovery.py` unchanged; search for raw `entry_points` scans outside it: none | Discovery owner unchanged | PDC-X discovery owner nodes |
| FRZ-PLG-04 | PASS | WOULD PASS, one fact to record | `websearch/service/websearch_executor.py:93-113` | Untouched by the delta. The executor builds `GoogleCSEProvider` and `BingWebProvider` from two flags; the site is not in the AFS-W7-14 switch inventory, so limitation OD-AF-28 R20 does not list it. The owner is explicit and providers can be injected, so I do not read it as failing the row text. My verdict did not mention it. | The repair in progress changes this site: re-read, and add it to the inventory if a switch remains |
| FRZ-PLG-05 | PASS | WOULD PASS | `core/plugins/admission.py`, `runtime/decision_plugin_pre_load.py`, callers | Third-party entry points are admitted or refused before import; without a required posture they are still admitted | Named strict-composition and admission nodes |
| FRZ-PLG-06 | PASS | WOULD PASS | added files of the delta, `first_party.py` | No new package (one added module); recognition needs distribution name and the exact declared triple | Package inventory gate |
| FRZ-PLG-07 | PASS | WOULD PASS | admission diff | The delta narrows what may load and widens no capability set | Named nodes of my verdict |

`FRZ-PLG-08` and `FRZ-DOC-06` are with the Operator and are not read here.

## Limits

Static reading. Runs: one test file named by `FRZ-DOC-05` (7 passed) in my own detached worktree at G2. The `ci full` run at G2 reported in the brief was not opened by me; where a row rests on gate tests it must be confirmed at M3. Part B reads the delta between `9d91c812` and G2 and does not repeat the evidence of the verdicts.
