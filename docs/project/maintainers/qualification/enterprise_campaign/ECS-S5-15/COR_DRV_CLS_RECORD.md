# ECS-S5-15 (WB01) stages COR, DRV, CLS

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-15..26 block, instance ECS-S5-15 = WB01; stages COR, DRV, CLS)

Run revision: `2409bd441f293d7c7a40f5885a7aee43c1597e66`. Inputs: `EXE_RECORD.md`, `DIS_RECORD.md`, `V_AUD_INDEPENDENT_VERIFICATION.md` (overall PASS_SCOPED). `PREREGISTRATION.md` is not edited. No product code is changed by this stage. Read-only static reads were done in this worktree at `origin/development` `aac3246c6`; line numbers below are those of the run revision (the probed product paths are identical, see DRV).

## 1. COR

### 1.1 EQOA-A4-044 (corrected defect): guarding negative test proven real

- Fix: commit `8d4b5b37f` (T-IGX-043-A part A). Fix hunk in `intergrax/runtime/execution/nexus_host_execution.py`: the second `AgentRouter(nexus_loop.registry, event_bus=...)` is replaced by `_agent_router=nexus_loop.agent_router`.
- Guarding tests (already present, no new test needed): `tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py`, `test_host_task_rejects_non_production_state_agent_in_production_loop` (NT-FC1-01, `pytest.raises(AgentRoutingError)`) and `test_host_task_execution_uses_the_loops_router` (NT-FC1-04, identity with `loop.agent_router`).
- Mutation (only the fix hunk reverted, as a second router with posture `False`, which is the defect mechanism; `AgentRouter` now requires `production_mode` as a keyword, so `production_mode=False` is the faithful form of the old default):

| Step | Command (single file) | Result |
|---|---|---|
| fix hunk reverted | `uv run pytest tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py -q --tb=line` | exit 1, `2 failed, 2 passed`: NT-FC1-01 `Failed: DID NOT RAISE AgentRoutingError`; NT-FC1-04 `assert <AgentRouter> is <AgentRouter>` |
| fix restored (file copied back; `git status` clean) | same | exit 0, `4 passed` |

- Conclusion: the negative tests fail without the fix and pass with it; they are real. Negative test exists for the corrected defect. No new test added. Disposition: `CORRECTED_VERIFIED` (fix `8d4b5b37f`, mutation evidence above, independent confirmation in `V_AUD_INDEPENDENT_VERIFICATION.md`).
- Oracle B note (from AUD): preregistered Oracle B was written for the baseline code shape and could not be met as written; the mutation above replaces it as the proof.

### 1.2 EQOA-A5-003: producer record corrected; blocker cleared

- Correction of `DIS_RECORD.md`: the statement "The diff also removes `test_gr10_inf_premodel_scenarios_reference_inference_executor`" is wrong. The test is present at `tests/qualification/governance/strategy/test_gr10_gates.py:324` (re-checked here at `origin/development`); only its body was reflowed. The correction is recorded in the appended "Corrections" block of `DIS_RECORD.md`.
- Evidence: the five removed assertion-matching lines (one import name, three multi-line asserts reflowed to one line, one `assert policy_index < invoke_index` replaced by a stronger `missing_gate_index < policy_index < invoke_index`) and the GR-12 diff (no assertion removed) are reviewed line by line in `V_AUD_INDEPENDENT_VERIFICATION.md` section 4.
- Auditor mutation evidence (NOT PREREGISTERED, run in the audit worktree and restored): removing the `self._pre_model_gate(...)` call from `InferenceExecutor.execute` fails the GR-10 pre-model AST test (exit 1, 1 failed); removing the missing-gate `raise PreModelPolicyConfigurationError` also fails it (exit 1, 1 failed). The producer's commit `252f521ee` claims 13 mutations rejected; 2 were re-run independently, 11 were not.
- Disposition: closed, `REFUTED_NO_WEAKENING`. The blocker "independent weakening review" is satisfied by the AUD review. Residual (informational, not a blocker): check (e) in the new GR-10 test does not check ordering inside `build_structured_inference_pre_model_gate`; that ordering is not an invariant of the builder.

### 1.3 EQOA-A4-015: per-hit classification of the 46 `production_mode ... False` hits

Method: static reads at the run revision. For each hit: the enclosing definition (script on `evidence/P02.out`), then every in-tree caller or constructor (Grep over `agents/`, `intergrax/`, `applications/`, `*.py`) and whether it passes `production_mode`; the production composition root is `NexusLoop.__init__` (`intergrax/runtime/nexus/nexus_loop.py`), which builds the router, graph executor, engine, UAEP executor, planner, classifier, retry engine and graph runner. No test was run for this item and no behavior was exercised: the classes below are reachability facts, not confirmed defects.

Classes:

- **D** documentation or docstring text, no executable assignment.
- **L** lab, stub or debug-only by module role and by in-tree callers.
- **V** default declaration; every in-tree caller or constructor found passes the posture explicitly (default not reachable in-tree).
- **U** no in-tree constructor or caller (the default is owned by an external host).
- **R** reachable from the `NexusLoop` composition (or host wiring) and the posture is NOT propagated: a hard-coded `False`, or a caller that relies on the default.

| # | Hit (run revision) | Class | Basis |
|---|---|---|---|
| 1 | `agents/external_contractor_adapter/external_contractor_adapter_agent.py:138` | L | `build_context` of a stub agent via `build_stub_agent_runtime_context` (stub LLM adapter) |
| 2 | `agents/organization_worker/organization_worker_agent.py:76` | L | constructed by `intergrax/dev_support/agent_registry_bootstrap.py:110` and the lab loop; lab organization worker |
| 3 | `intergrax/agents/authoring/acp_stub_reflex.py:55` | L | reference-stub context (docstring: "default: lab/stub"); 12 reflex agents pass no posture and use `PrefixStubLLMAdapter`; `acp_uaep_shim.py:155` also passes none (stub adapter) |
| 4 | `intergrax/agents/defaults.py:14` | D | docstring; `harness_production_mode()` returns `False` as the documented LAB constant (also `AGENT_CREATION_GUIDE.md` L544) |
| 5 | `intergrax/applications/USAGE.md:242` | D | documentation example |
| 6 | `intergrax/applications/_shared/declarative_tool_wiring.py:67` | V | body passes `production_mode` to `build_production_runtime_tool_invoker` and `CatalogDeclarativeToolInvoker`; the host builder (L100-142) forwards it |
| 7 | `intergrax/runtime/events/emit_context.py:43` | V | only in-tree constructor outside tests is `application_execution_stage_signal.py:108`, which passes it |
| 8 | `intergrax/runtime/events/store.py:57` | R | `NexusLoop` passes it (L316), but `observability_wiring.py:82` and `persistence/integration_profile_wiring.py:145` call `resolve_runtime_event_persistence(db_path=...)` with the default; `debug/store.py:79` is lab |
| 9 | `intergrax/runtime/execution/continuation/durability_policy.py:36` | D | docstring text of `validate_execution_continuation_for_composition`; both `NexusLoop` callers (L519, L536) and `governed_contractor_application/host/factory.py:219` pass the posture explicitly (the signature itself has no default there) |
| 10 | `intergrax/runtime/execution/debug_lab_nexus_loop.py:31` | L | `build_debug_minimal_nexus_loop`; callers `intergrax/debug/app.py:80`, `intergrax/experiments/workflow.py:219` |
| 11 | `intergrax/runtime/execution/debug_lab_nexus_loop.py:46` | L | `build_lab_organization_nexus_loop`; caller `intergrax/lab/organization_worker.py:100` |
| 12 | `intergrax/runtime/execution/execution_terminal/service.py:62` | V | only caller `nexus_loop.py:1326` passes `self._production_mode` |
| 13 | `intergrax/runtime/execution/execution_terminal/service.py:106` | V | only caller `graph_runner.py:637` passes `self.production_mode` |
| 14 | `intergrax/runtime/execution/lab_reference_agent_runtime.py:134` | L | lab reference runtime (module name and docstring); reached through the stub contexts of rows 1 and 3 |
| 15 | `intergrax/runtime/execution/retry/service.py:73` | V | only constructor `graph_runner.py:182` passes `self.production_mode` |
| 16 | `intergrax/runtime/kernel/step_kernel.py:118` | R | field default of `StepKernelContext`; `acp_run.py:348` sets it, but `uaep_step_bridge.build_kernel_session` is called by `uaep_executor.py:297` without it (row 17), so every UAEP kernel session of a production loop gets `False` |
| 17 | `intergrax/runtime/nexus/agents/agent_engine.py:57` | V | both in-tree constructors: `nexus_loop.py:396` passes it; `graph_executor.py:257` fallback is unreachable from `NexusLoop` (which injects the engine) |
| 18 | `intergrax/runtime/nexus/agents/catalog_declarative_invoker.py:72` | V | constructors `declarative_tool_wiring.py:94` pass it |
| 19 | `intergrax/runtime/nexus/agents/uaep_step_bridge.py:260` | R | `uaep_executor.py:297` calls `build_kernel_session(...)` with no `production_mode`; `UAEPExecutor` is built by `nexus_loop.py:402` without the posture and has no `production_mode` attribute. The kernel posture checks (`step_kernel.py:151`, `:162`) therefore see `False` in a production loop |
| 20 | `intergrax/runtime/nexus/context/context_manager.py:239` | R | `RuntimeConfig(..., production_mode=False)` hard-coded in `build_agent_context_async`, called by `graph_executor.py:783` and `:1179` for any loop. Documented as "Non-strict development assembly" in the TRACE-X P4 composition registry (`tests/qualification/trace_x/_trace_x_p4_production_composition_registry.py`), so it is a pinned, known exception; whether it is acceptable for production is an owner decision |
| 21 | `intergrax/runtime/nexus/context/uaep_assemble.py:66` | R | hard-coded `False`; called by `uaep_executor.py:385` for any loop; also pinned by path in the TRACE-X P4 registry |
| 22 | `intergrax/runtime/nexus/execution/graph_executor.py:261` | U | fallback `AgentRouter(..., production_mode=False)` only when no router is injected; the only in-tree constructor `nexus_loop.py:430` injects `router=self._router` (built with the loop posture at L423). Pinned by the TRACE-X P4 registry |
| 23 | `intergrax/runtime/nexus/orchestration/graph_runner.py:176` | V | sole constructor `nexus_loop.py:554` passes `production_mode` |
| 24 | `intergrax/runtime/nexus/planning/nexus_llm_plan_builder.py:31` | R | hard-coded `list_routable_agent_ids(production_mode=False)`; caller `host_orchestration_planner_classifier_wiring.py:91` (host orchestration planner) passes no posture |
| 25 | `intergrax/runtime/nexus/planning/nexus_plan_bridge.py:100` | R | hard-coded `False`; reached through row 24 (`nexus_llm_plan_builder.py:39`) |
| 26 | `intergrax/runtime/nexus/tools/invoker.py:272` | V | callers `idempotency_runtime_overlay.py:22` and `runtime_tool_invoker_composition.py:131` pass it |
| 27 | `intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py:60` | V | constructors `execution_bound_catalog_tool_composition.py:179`, `:219` pass it |
| 28 | `intergrax/runtime/nexus/tools/runtime_tool_invoker_composition.py:73` | V | callers `agent_runtime_context.py:402` (`config.production_mode`), `execution_bound_catalog_tool_composition.py:127`, `declarative_tool_wiring.py:82` pass it |
| 29 | `intergrax/runtime/observability/application_execution_stage_signal.py:99` | U | only in-tree caller is `RuntimeEventApplicationExecutionStageSignalEmitter` (row 30); no in-tree constructor of that emitter (only a Protocol in `contracts/`) |
| 30 | `intergrax/runtime/observability/application_execution_stage_signal.py:143` | U | no in-tree constructor of the emitter class |
| 31 | `intergrax/runtime/observability/emitter.py:72` | V | sole constructor `nexus/engine/runtime_state.py:192` passes `self.context.config.production_mode` (value from the runtime config: see rows 1, 3, 14) |
| 32 | `intergrax/runtime/registry/agent_registry.py:131` (`is_routable`) | V | in-tree callers `agent_router.py:87` and `agent_engine.py:145` pass the posture |
| 33 | `intergrax/runtime/registry/agent_registry.py:135` (`list_routable_agent_ids`) | R | `agent_router.py:153` passes it; `nexus_llm_plan_builder.py:31` and `nexus_plan_bridge.py:100` hard-code `False` (rows 24, 25) |
| 34 | `intergrax/runtime/registry/agent_registry.py:146` (`find_by_capability`) | R | default-using callers reachable from `NexusLoop`: `planning/task_planner.py:73`, `:106`, `:189` (`TaskPlanner()` at `nexus_loop.py:415`), `retry/retry_engine.py:149` (`RetryEngine` at `nexus_loop.py:418`), `task_classifier.py:77`, `:83`, `:94` (`ClassifyingTaskClassifier` at `nexus_loop.py:414`), `handoff/coordinator.py:77` |
| 35 | `intergrax/runtime/registry/agent_registry.py:161` (`find_best_match`) | V | only in-tree caller `agent_router.py:137` passes it |
| 36 | `intergrax/runtime/registry/agent_registry_read.py:35` | V | protocol of row 32 (same callers) |
| 37 | `intergrax/runtime/registry/agent_registry_read.py:38` | R | protocol of row 33 (same default-using callers) |
| 38 | `intergrax/runtime/registry/agent_registry_read.py:45` | R | protocol of row 34 (same default-using callers) |
| 39 | `intergrax/runtime/registry/agent_registry_read.py:53` | V | protocol of row 35 |
| 40 | `intergrax/runtime/registry/agent_registry_read_view.py:41` | V | read view forwarding to the delegate (row 32) |
| 41 | `intergrax/runtime/registry/agent_registry_read_view.py:44` | R | read view forwarding to row 33 |
| 42 | `intergrax/runtime/registry/agent_registry_read_view.py:51` | R | read view forwarding to row 34 |
| 43 | `intergrax/runtime/registry/agent_registry_read_view.py:62` | V | read view forwarding to row 35 |
| 44 | `intergrax/runtime/registry/capability_routing.py:91` | V | sole caller `capability_routing.py:156` (inside row 45) passes it |
| 45 | `intergrax/runtime/registry/capability_routing.py:152` | V | sole caller `agent_router.py:100` passes `self._production_mode` |
| 46 | `intergrax/runtime/task_memory/store.py:54` | R | `NexusLoop` passes it (L322), but `applications/_shared/task_memory_wiring.py:51` (host wiring) calls `resolve_task_memory_persistence(db_path=..., warn_if_disabled=...)` with the default; `debug/store.py:113` is lab |

Totals (script-counted from the table): D 3 (rows 4, 5, 9), L 6 (rows 1, 2, 3, 10, 11, 14), V 20 (rows 6, 7, 12, 13, 15, 17, 18, 23, 26, 27, 28, 31, 32, 35, 36, 39, 40, 43, 44, 45), U 3 (rows 22, 29, 30), R 14 (rows 8, 16, 19, 20, 21, 24, 25, 33, 34, 37, 38, 41, 42, 46); sum 46.

Result of the classification: every one of the 46 hits is classified. The finding is NOT dispositioned CORRECTED or REFUTED, because the P02 oracle requires every hit to be shown lab/test-only, and 14 hits (class R) are reachable from the production composition with the posture not propagated. These are the 14 hits that remain open, grouped by cause into four clusters (not new findings):

1. UAEP executor does not carry the loop posture: rows 16, 19 (`uaep_executor.py:297`), 21 (`uaep_executor.py:385`; pinned in the TRACE-X P4 registry).
2. Graph context assembly hard-codes non-strict: row 20 (pinned in the TRACE-X P4 registry as "Non-strict development assembly").
3. Planner, classifier, retry engine, handoff use the registry default: rows 24, 25, 33, 34, 37, 38, 41, 42 (`task_planner.py`, `retry_engine.py`, `task_classifier.py`, `handoff/coordinator.py`, planner builders).
4. Persistence resolvers called by host wiring with the default: rows 8, 46.

Disposition of EQOA-A4-015: `CLASSIFIED_PARTIAL_CONFIRMED_CANDIDATE` (status stays `UNVERIFIED_HYPOTHESIS` as a defect claim): 32 hits are lab, documentation, unreachable in-tree or propagate the posture explicitly; 14 hits are production-reachable with the posture not propagated. Exact blocker for closure (no product change is made here): for each of the 14 R hits an owner decision "propagate the posture" (a product correction with a negative test) or "accept as a documented non-strict path" with the contract text; a behavioral probe (a production-mode `NexusLoop` run asserting the kernel session and registry queries see `production_mode=True`) is NOT run here and is the missing evidence for a defect verdict. Owner: Execution Engine owner (rows 16, 19, 20, 21, 24, 25, 33, 34, 37, 38, 41, 42) and Governance owner (rows 8, 46 persistence posture; the contract wording).

Flag contract wording (item 1e): the producer's "no such contract or reachability enumeration test was found" is corrected to: a partial contract exists (`intergrax/agents/defaults.py` docstring marking `production_mode=False` as the LAB value, `AGENT_CREATION_GUIDE.md` L544 and `HARNESS_ENVIRONMENT.md` L239 for the lab/scaffold harness, and the TRACE-X P4 composition registry which pins `context_manager.py:239`, `uaep_assemble.py` and `graph_executor.py:261` by path). What was missing was the per-hit reachability classification, now supplied above; no enforced enumeration test exists that fails when a new hard-coded `False` appears.

### 1.4 EQOA-A7-030: SSOT-D2 closed, remaining items with exact blockers

| Item | Disposition | Evidence / exact blocker | Owner |
|---|---|---|---|
| SSOT-D2 | closed | the audit obligation was performed: `docs/project/maintainers/qualification/enterprise_campaign/ECS-S4-02/AUDIT_REPORT.md` (V-AUD, merged `76e3177a9`) audits both TRACE-X rows named in SSOT-D2 (`215f82f855bd6ed5316c1c23f8d35ff076be3526`, `fcfd59e3727163a9e67d61498a293e6002d41159`): row A ACCEPTED, row B ACCEPTED SCOPED (PASS_SCOPED; Redis variants unverified) | n/a |
| DS-3 | exact blocker | TOOL-LIFE-X re-audit is authorised only after correction tickets for C-1 and C-2 land and an exact post-correction SHA is pinned; no pinned SHA, no Operator go (`AR-54` / `PT-Q08`, `EDER_DECISION_MAP.json` Q-07), no auditor session, no performed re-audit | Operator (go and SHA); TOOL-LIFE-X owner |
| SSOT-D3 | exact blocker | scoped operator acceptance (lock `0046075484...`, corrective `ddc8704457...` present); the independent audit obligation is open: no audit record, no owner, no date | Operator; PROD-Q / TOOL-LIFE-X owner |
| F-03 | exact blocker | recorded disposition "ACCEPT as record debt"; the targeted L2 entry is missing; no owner or date | SKILL-X owner |
| F-04 | exact blocker | "roadmap scope note REQUIRED"; the scope note is not written; it is an edit of Operator-governed plan text, so it is not made here | SKILL-X owner; Operator (plan text) |

Disposition of EQOA-A7-030: `PARTIALLY_CLOSED`: SSOT-D2 closed; DS-3, SSOT-D3, F-03, F-04 remain exact blockers (the blanket DIS statement "none ... owner, target SHA or date" is corrected: SSOT-D2 has SHAs, a date and a performed audit; SSOT-D3 has SHAs).

### 1.5 Remaining COR items

- EQOA-A1-021: no COR action. Exact blocker unchanged and accepted by AUD: an audit record for commit `324ad07d6`, or the owner's relabel of the roadmap row as documentation publication (tracked as `EDER-F-0029`). The relabel edits Operator-governed plan text and is not made here. Owner: ARCH-FREEZE program owner.
- Wording corrections made to the producer record (appended to `DIS_RECORD.md`): (1) GR-10 test not removed; (2) SSOT-D2 closed by `ECS-S4-02`; (3) A4-015 "no contract found" overstated; (4) A4-044 Oracle B unfit for the post-fix code shape.
- Product code changes: none. New tests: none (the A4-044 guard already exists and was proven real).

## 2. DRV

Probed paths (from `PREREGISTRATION.md` P01-P05): `agents/`, `intergrax/`, `tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py`, `tests/qualification/governance/strategy/test_gr10_gates.py`, `tests/qualification/governance/gr12/`, `docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`, `docs/project/maintainers/plans/`.

| Check | Command | Result |
|---|---|---|
| probed test and gate paths | `git diff --stat 2409bd441f293d7c7a40f5885a7aee43c1597e66 origin/development -- tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py tests/qualification/governance/strategy/test_gr10_gates.py tests/qualification/governance/gr12 docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md docs/project/maintainers/plans` | empty |
| product tree | `git diff --stat 2409bd441f293d7c7a40f5885a7aee43c1597e66 origin/development -- agents intergrax` | 4 files (66 insertions, 12 deletions): `intergrax/contracts/evaluation_contracts.py`, `intergrax/llm_adapters/providers/ollama_adapter.py`, `intergrax/runtime/architecture/golden_dataset_admission.py`, `intergrax/runtime/events/schema_guard.py`; none touches a `production_mode` line (`git diff ... -- intergrax` filtered for `production_mode`: 0 matches); none is a file named in this record's classification or in the probes |
| P02 re-run at `origin/development` | the preregistered `git grep` | 46 hits (identical count) |
| P01 re-run at `origin/development` | the preregistered `git grep` (outside `enterprise_campaign`) | 8 hits in the same 5 files |
| P05B re-run at `origin/development` | `git grep -l -i re-audit` over qualification and plans | 403 files outside `enterprise_campaign`, same count as at the run revision |

Result: no drift in any probed path; the findings and dispositions are valid at `origin/development` `aac3246c6`. (The instruction named the probed-path diff; the broader product-tree diff is listed for completeness and is unrelated to the findings.)

## 3. CLS

### 3.1 Per-finding final disposition

| Finding | Final disposition | Links |
|---|---|---|
| EQOA-A4-044 | `CORRECTED_VERIFIED`: fix `8d4b5b37f`; guarding negative tests proven real by mutation (section 1.1); AUD CONFIRMED | `V_AUD_INDEPENDENT_VERIFICATION.md` section 4; `tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py` |
| EQOA-A5-003 | closed, `REFUTED_NO_WEAKENING`; producer error corrected; auditor mutation evidence (section 1.2) | `V_AUD_INDEPENDENT_VERIFICATION.md` section 4; `tests/qualification/governance/strategy/test_gr10_gates.py:324` |
| EQOA-A4-015 | `CLASSIFIED_PARTIAL`: 46/46 hits classified; 14 production-reachable with posture not propagated; exact blocker: owner decision plus behavioral probe (section 1.3); not a confirmed defect | section 1.3 |
| EQOA-A7-030 | `PARTIALLY_CLOSED`: SSOT-D2 closed; exact blockers for DS-3, SSOT-D3, F-03, F-04 (section 1.4) | `enterprise_campaign/ECS-S4-02/AUDIT_REPORT.md` |
| EQOA-A1-021 | exact blocker: audit record for `324ad07d6` or owner relabel (`EDER-F-0029`); owner ARCH-FREEZE program owner; AUD CONFIRMED | `V_AUD_INDEPENDENT_VERIFICATION.md` section 4 |

Findings with a closure or verified correction: 2 (A4-044, A5-003). Findings with an exact blocker (owner and missing input named): 3 (A1-021, A4-015, A7-030 partial). Routed product defects confirmed: none at the run revision. The historical area verdict FAIL is preserved: P00 (37 passed, 1 skipped) does not close any finding.

### 3.2 Eight-stage table

| Stage | Artifact | Status |
|---|---|---|
| DES | `PREREGISTRATION.md`, `PREREGISTRATION.sha256` (`59700129f4708b4249b92f9f19c722d3d2a7e985bf15215b9e195acb8d2f3608`), DES commit `aaf35c168` | recorded |
| EXE | `EXE_RECORD.md`, run revision `2409bd441f293d7c7a40f5885a7aee43c1597e66` | recorded |
| EVD | `EVD_MANIFEST.json`, `evidence/` | recorded |
| DIS | `DIS_RECORD.md` (with the appended corrections) | recorded |
| AUD | `V_AUD_INDEPENDENT_VERIFICATION.md`, verdict PASS_SCOPED bound to the run revision | recorded |
| COR | section 1 of this record | recorded (no product change; negative test for the corrected defect proven by mutation) |
| DRV | section 2 of this record | recorded (no drift) |
| CLS | section 3 of this record | recorded |

### 3.3 Acceptance statement

Acceptance of the instance (spec): (1) all eight stages recorded: met (table above); (2) preregistration hash predates the run: met (verified in AUD, DES commit `aaf35c168` precedes the first run output commit `364dcb084`); (3) every routed finding has a disposition or an exact blocker: met (section 3.1); (4) independent verdict bound to the run revision: met (AUD, `2409bd441`); (5) negative tests exist for each corrected defect: met (A4-044 only corrected defect; NT-FC1-01 and NT-FC1-04 proven real). Acceptance: met, scoped. The area is closed as `PASS_SCOPED`: closure does not clear the exact blockers of A1-021, A4-015 and A7-030, which stay open with named owners and are not claimed as closed.
