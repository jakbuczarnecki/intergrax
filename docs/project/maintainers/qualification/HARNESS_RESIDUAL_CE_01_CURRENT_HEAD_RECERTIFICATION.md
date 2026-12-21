# HARNESS-RESIDUAL / CE-01 — Current-HEAD Context Pipeline Ownership Convergence

**Status:** **CLOSED** / independently accepted  
**START_HEAD:** `e9aa0842a28fb792d5cb0baf418f59ca052c75d2` (parent reconciliation baseline before final CE-01-R1-R2-PY helper remediation)  
**FINAL_IMPLEMENTATION_HEAD:** `a8d47a6396c3e5e73a979be74429ed59a93e1551`  
**INDEPENDENTLY_AUDITED_HEAD:** `a8d47a6396c3e5e73a979be74429ed59a93e1551` (`development`)  
**Parent:** Residual Harness convergence before HARNESS-FINAL  
**Qualification package owner:** `tests/qualification/ce_01/` (CE-Q1..CE-Q15 catalog)

## Stage reconciliation

| Workstream | State |
| ---------- | ----- |
| HARNESS-W7 / HOST-01 | CLOSED @ `5d5442dae7769671a7532a973428c8203b492ec6` |
| HARNESS-W8 / BG-01 | CLOSED @ `3a9b58e6fa1e14ddc9786bd9a447a1d76552d196` |
| SCHED-01 | **READY FOR AUDIT** (scoped evidence only) @ `433ff5fb97262c4bad84ea2a4173dc3711d7aa08` |
| **CE-01** | **CLOSED** @ `a8d47a6396c3e5e73a979be74429ed59a93e1551` (independently accepted) |
| CE-02 | NOT ENTERED |
| HARNESS-FINAL | **CURRENT** / MANDATORY (not entered — implementation/audit deferred) |

## Canonical ownership (§1)

```text
CONTEXT_ASSEMBLY_AUTHORITY = CONTEXT_ENGINEERING
```

Separate owners unchanged: UCL, Memory, RAG, Collaborative Work / MP-5 ContextView.

**Nexus:** implementation locus under `intergrax/runtime/nexus/context/**` — not a second semantic owner when consuming `ContextEngine` / `ContextAssemblyRequest` contracts from `intergrax/context/**`.

## Production composition owner (§10)

Exactly one sanctioned EE materialization root for host-backed runs:

```text
ApplicationEnvironmentProfile
  → application_environment_context_composition.py
      resolve_context_engine_from_environment
      resolve_context_orchestrator_from_environment (codebase preset only)
      resolve_context_manager_from_environment
  → host_orchestration_environment_spec_builder.py (resolved_context_manager)
  → materialize_host_orchestration_backend (NexusLoop context_manager=spec)
  → GraphExecutor(context_manager=shared manager)
```

Tier-3 re-export: `intergrax/applications/_shared/context_wiring.py` delegates to EE composition — not a second semantic root.

**Unsanctioned production composition roots (inventory §35):** 0 for certified harness host path (EBH-4-R1 gates: direct `NexusLoop()` outside EE = 0 in production scan).

## Closed-world model-call inventory (§5)

| Surface | Caller | Context owner | Budget owner | Provenance | Preflight | Classification |
| ------- | ------ | ------------- | ------------ | ---------- | --------- | -------------- |
| ACP step | Authoring + `build_acp_assembly_request` → `ContextEngine.assemble` | CE | CE `ContextBudgetSnapshot` / compiler | `AssembledContext.provenance` | CE pre-context policy + compile validation | **CANONICAL CE** |
| Graph agent node | `ContextManager.build_agent_context_async` → `engine.assemble` | CE | `_resolve_context_budget_policy` + engine | graph assembly provenance | CE pipeline | **CANONICAL CE** (when engine+adapter wired) |
| UAEP primary turn | `assemble_uaep_session_messages` | CE | CE via `build_graph_provider_context_bundle` runtime | assembled provenance | CE | **CANONICAL CE** |
| Bounded tool loop | `assemble_iterative_tool_planner_messages` | CE | same | tool blocks → fragments | CE | **CANONICAL CE** |
| Agent retry/replan | Same graph/task Nexus path | CE | shared manager policy | CE events | CE | **CANONICAL CE** |
| Child / delegation | `ExploreChildContextEngine` via composition | CE preset | CE | CE | CE | **LEGAL INTERNAL CE IMPLEMENTATION** |
| Codebase preset | `ContextOrchestrator` + `CodebaseContextEngine` | CE bounded preset | CE | CE | CE | **LEGAL INTERNAL CE IMPLEMENTATION** |
| ContextManager core fallback | `_build_agent_context_core` when `engine is None` or `llm_adapter is None` | CE presentation shim | local `ContextBudgetPolicy` trim only | partial | no full CE assemble | **LEGACY COMPATIBILITY — NON-PRODUCTION** on certified host path (manager always materialized with engine+adapter) |
| NexusLoop default `ContextManager()` | `nexus_loop.py` when `context_manager is None` | same fallback | same | partial | partial | **LEGACY COMPATIBILITY — NON-PRODUCTION** (lab/debug/tests; production uses `spec.context_manager`) |
| GraphExecutor default manager | `context_manager or ContextManager(...)` | fallback if caller omits | default chars | partial | partial | **LEGACY COMPATIBILITY — NON-PRODUCTION** when host injects manager (production materialization always injects) |
| Tool-selection LLM prompt | `hierarchical_tool_selector` (planner adjunct) | not model-facing agent turn | n/a | n/a | n/a | **OUTSIDE CURRENT FROZEN SCOPE — WITH EVIDENCE** (tool metadata selection, not certified primary agent context path) |
| Direct adapter in Tier-0 tests/fixtures | various | n/a | n/a | n/a | n/a | **LEGACY COMPATIBILITY — NON-PRODUCTION** |

**Unclassified certified surfaces:** 0.

### Model call sites outside CE-01 section 5 (AFS-W7-05)

Append-only; no classification above is changed. The table above lists the agent-turn surfaces of this certification. It is not a list of every model call: the closed-world scan of production modules under `intergrax/`, `agents/` and `applications/` (the `intergrax/llm_adapters` package excluded) is the gate `tests/qualification/ce_01/test_ce_01_model_call_site_inventory.py` (PR #2263). Its `EXPECTED_INVENTORY` is the only per-site list; this document does not copy it, so that two lists cannot diverge. `test_model_call_site_inventory_is_exact` turns red on a new, moved, renamed or removed call site.

Operator ruling OD-AF-42 (3, 2026-12-21; [record](arch_freeze_program/operator_decisions/OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md)): INV-17 covers the agent-turn surfaces of the table above; every other model call is listed in the gate inventory. The ruling narrows the requirement; it is not evidence and certifies nothing.

Counts in the inventory at the time of this note (47 entries): 25 `NOT_CE_ASSEMBLED` (own prompt, no `ContextEngine.assemble` in the path), 14 `NON_PRODUCTION` (qualification jobs, benchmarks, proofs), 6 `TRANSPORT_WRAPPER` (forward messages assembled by the caller; chain asserted statically only), 2 `INPUT_ORIGIN_NOT_DETERMINED` (`intergrax/runtime/nexus/tools/tool_planning_service.py`: `plan_native_round`, `plan_tools`), 0 `CE_ASSEMBLED`. The tool-planning turn is therefore not shown by this gate to cross Context Engineering; the table row "Bounded tool loop" above rests on the earlier evidence of this document, not on the gate. The inventory records facts and does not decide scope per site.

#### Correction note (OD-AF-44, 2026-12-21)

Append-only; the paragraph above and the table row "Bounded tool loop" stay as written. The row covers the multi-round loop (`max_tool_iterations > 1`, `run_ce_bounded_tool_loop`) and the single round with pinned skill instructions (`assemble_iterative_tool_planner_messages` in `run_bounded_tool_loop_async`, `intergrax/runtime/nexus/tools/tool_loop.py`) only. It does not cover the default single-round tool-planner turn (`max_tool_iterations = 1`, no pinned skill instructions): there `planner_input` goes straight to the planner and `require_context_engine_for_iterative_bounded_tool_loop` returns at once (`if max_iterations <= 1: return`). That turn is **NOT CE-ASSEMBLED - ACCEPTED EXCEPTION TO INV-17** by Operator decision OD-AF-44 ([record](arch_freeze_program/operator_decisions/OD-AF-44-INV-17-SINGLE-ROUND-EXCEPTION-AND-OD-AF-40-ERRATUM-2026-12-21.md)); the earlier statement that the row "rests on the earlier evidence of this document" holds for the multi-round and pinned-skill rounds only. The default scope `CURRENT_MESSAGE_ONLY` sends only the current user message; with `CONVERSATION` or `FULL` a host would send history, which would also bypass CE (recorded limit; reopen when a shipped host sets another scope with one round). The exception is an acceptance, not evidence, and certifies nothing.

## Context construction inventory — production (§35)

| Symbol | Production call sites | Classification |
| ------ | --------------------- | -------------- |
| `resolve_context_manager_from_environment` | `host_orchestration_environment_spec_builder.py` | **Sanctioned owner** |
| `resolve_context_engine_from_environment` | composition + graph delegation helper | **Sanctioned owner** |
| `ContextManager(` | composition only (production) | **A — CE semantics materialization** |
| `ContextManager(` | `nexus_loop.py`, `graph_executor.py` defaults | **B avoided in production** via injected manager |
| `DefaultNexusContextEngine(` | composition presets | **LEGAL INTERNAL** |
| `CodebaseContextEngine(` | `engine_preset=codebase` | **LEGAL INTERNAL** |
| `ContextOrchestrator(` | codebase preset only | **Bounded preset — not second runtime** |
| `ContextCompiler(` | inside `DefaultNexusContextEngine` | **Same semantic budget contract** |

## Ownership graph (§E)

```text
Memory / RAG / UCL / ContextView
  → typed fragments / plans / reads
  → CONTEXT_ENGINEERING (ContextEngine.assemble)
  → model-facing messages + provenance
  → Execution / Nexus (UAEP, GraphExecutor, ACP bridge) consumer
```

## Nexus vs CE (§F)

Nexus modules implement CE contracts; they do not define parallel `ContextAssemblyRequest` semantics. Tier-3 configures `ContextProfile`; it does not privately concatenate prompts on certified paths (CE-Q15 gate + application legacy RAG import scan).

## Budget / preflight matrix (§G)

Certified paths: adapter window → `ContextBudgetPolicy` / `ContextBudgetSnapshot` → allocation/degradation in `DefaultNexusContextEngine` → `ContextCompiler` → preflight validation. No independent graph-only or UCL-only model-input budget owner on wired paths.

## Direct assembly bypass (§H)

Production private prompt assembly bypass count on certified paths: **0** (mechanical CE-Q15 + EBH-4 composition).  
Legacy string builders removed from hot-path modules under gate scan.

## Tool-loop path (§I)

`IterativeToolOutputBlock` → CE assembly scope `acp_step` / iterative assembler → `engine.assemble` — not raw `ToolResult.content` append (see `test_mem_xint4_single_context_composition`).

## Boundary matrix (§J)

| Boundary | Verdict | Evidence |
| -------- | ------- | -------- |
| CE / Memory | PASS | CE-Q4, mem_xint4 LTM once |
| CE / RAG | PASS | CE-Q5, staged chunks |
| CE / UCL | PASS | `resolve_ucl_context_plan` inside engine; UCL not second budget owner |
| CE / ContextView | PASS | no CE ownership of principal visibility in runtime scan |

## Provider / engine replaceability (§K)

CE-Q9 custom provider; CE-Q11 custom engine via `engine_preset=custom` + `load_context_engine`; registry pinning tests in P1.9 catalog refs.

## Tenant 16Q (§L)

**Verdict: PASS** (local CE contribution — not TENANT-X promotion)

Adversarial: CE-Q3 foreign tenant fragment; `test_scope_isolation_rejects_foreign_tenant`; assembly request carries explicit `tenant_id`; fail-closed on scope mismatch.

## Typing / reflection (§M)

CE-Q2 typed contracts; CE-Q14 maintenance scripts + forbidden tokens scan; semantic `handles.get("messages")` removed from engine core (gate assertion).

## CE-Q1..CE-Q15 (catalog)

| Q | Verdict | Primary evidence |
| --- | ------- | ---------------- |
| CE-Q1 | PASS | `test_ce_q1_*`, integration graph CONTEXT_ASSEMBLED |
| CE-Q2 | PASS | typed ABI gate |
| CE-Q3 | PASS | tenant isolation |
| CE-Q4..Q6 | PASS | catalog integration/unit refs |
| CE-Q7..Q8 | PASS | policy authority / dedup |
| CE-Q9..Q11 | PASS | plugin + vendor gate |
| CE-Q12..Q15 | PASS | LLMAdapter boundary, provenance, tier0 imports, prompt injection scan |

**Package:** `uv run pytest tests/qualification/ce_01/ -p no:xdist` → **15 passed** @ HEAD.

## Test runs (§N)

| Run | Scope | Result |
| --- | ----- | ------ |
| #1 | `tests/unit/context/` | **309 passed, 21 failed** — `ContextProviderContext.runtime is required` (legacy handles-only tests) |
| #2–#4 | nexus context + wiring + integration paths + ce_01 + EBH-4-R1 | **225 passed, 18 failed** — same runtime requirement + `test_context_wiring` harness attribute + plan integration regex |
| CE-01 package alone | `tests/qualification/ce_01/` | **15/15 passed** |

Logs: `.tmp/session/ce-01/`.

## Pyright (§O)

```text
uv run pyright intergrax/context intergrax/contracts/context_assembly.py intergrax/runtime/nexus/context intergrax/runtime/execution/application_environment_context_composition.py
```

**82 errors** on baseline HEAD (pre-existing; no new CE semantic typing gate run in this session). Treat as baseline — exit criterion “0 new semantic errors” requires diff vs recorded baseline (not established here).

## FRZ contribution (§Q)

**global FRZ PASS delta = 0**  
**new FRZ-TEN PASS delta = 0**

Scoped evidence only: FRZ-OWN-01..03, FRZ-BND-01/02/04/05, FRZ-CTR-01/04/05/06, FRZ-TYP-01..04/06, FRZ-PLG-01/02, FRZ-RPL-01..03, FRZ-TRC-05 (local), FRZ-REG-01/02/03/09, FRZ-TEN-01/02/05/07/10/11/12 where CE tests apply.

## Non-uniform surfaces (§32)

| Item | Classification |
| ---- | -------------- |
| ContextManager fallback | **DOES NOT BLOCK CE-01** — gated off certified host wiring |
| ContextOrchestrator codebase | **DOES NOT BLOCK** — bounded preset |
| TOKEN-CE-1B / TOKEN-CE-2 | **OUTSIDE FROZEN CE-01 SCOPE** — planned optimization |
| Durable compaction runtime | **CE-02** — not CE-01 |
| Optional OTel completeness | **FUTURE NON-FROZEN CAPABILITY** |

## Unresolved findings (§S) — superseded by parent reconciliation @ `e9aa0842`

Historical pre-R1 blockers below are **closed on current HEAD**; see **CE-01 — Parent Current-HEAD Reconciliation**.

| ID | Class | Summary |
| -- | ----- | ------- |
| CE-01-R1 | *(historical)* | Resolved by R1 + test/helper convergence — see reconciliation section |
| HARNESS-WIRING-01 | *(historical)* | Resolved — `test_context_wiring` green @ `e9aa0842` |

**Current parent reconciliation:** **IN-SCOPE BLOCKER = 0** · **unclassified findings = 0**

## Enterprise matrix (§48) — summary

Semantic owner, Nexus locus-only, single composition owner, certified paths CE semantics, single budget authority, boundaries, typing, pluginability, tenant local PASS, preflight on engine path: **PASS on architecture/code audit @ `e9aa0842`**.

Regression protection for full CE unit suites: **PASS** (R1 + R1-R1 + R1-R2 + parent matrix).

## CE-01-R1 — Typed assembly runtime boundary (2026-10-02)

**START_HEAD:** `2df207b8012514c20ccb8e0f6fc2ede38e0d501c`  
**R1-A:** `ContextProviderContext.runtime` was semantic `Any` in `intergrax/context/contracts.py`.  
**R1-B:** Unit/integration tests used legacy `handles` (`runtime_config`, `messages`, …) without explicit `runtime` for `DefaultNexusContextEngine.assemble`.

**After type graph:** `intergrax/context/assembly_runtime.py` (`ContextAssemblyRuntime` / `ContextEngineRuntimeConfig` Protocols) ← structural ← `ContextAssemblyRuntimeDependencies` (Nexus) ← `ContextProviderContext.runtime` ← `DefaultNexusContextEngine`. No Tier-0 import of Nexus implementation types.

**Helpers:** `testing_support/context_assembly_test_runtime.py` (`build_test_assembly_runtime`, `provider_context_for_engine_assembly`, `provider_context_from_legacy_style_handles`).

**Gates:** `check_ce_canonical_semantic_handles.py` extended — forbidden `runtime: Any|object|dict|Mapping`; production legacy bridge call scan = 0.

| Run | Command | Result |
| --- | ------- | ------ |
| CE core | `uv run pytest -p no:xdist tests/unit/context/` | **330 passed** |
| Nexus context | `tests/unit/runtime/nexus/context/` | **228 passed** |
| CE-Q + wiring + integration | `ce_01/`, `test_context_wiring.py`, `test_context_engine_paths.py` | **566 passed** (combined batch) |
| Pyright (R1 slice) | `contracts.py`, `assembly_runtime.py`, `assembly_runtime_deps.py`, test helper | **0 errors** |

**Harness wiring:** `test_context_wiring` uses `resolve_context_manager_from_environment` (no `_orchestration_backend`).

**IN-SCOPE BLOCKER (R1 closure):** **0**

## Recommendation (§T)

```text
CE-01-R1 = READY FOR AUDIT
CE-01 = READY FOR AUDIT
CE-02 = NEXT / NOT ENTERED
PLUG-01 = NOT ENTERED
HARNESS-FINAL = NOT ENTERED
```

Independent audit must re-run CE-Q catalog + full CE unit/nexus context suites green before CLOSED.

## CE-01-R1-R1 — Structural runtime dependency contracts (2026-10-02)

**START_HEAD:** `a043e60bedda2f9616185ac4c65c9c700a6b9b76`

**Root causes:** R1-R1-A concrete types on CE Protocol; R1-R1-B Nexus `isinstance` on UCL; R1-R1-C `RuntimeEventBus`-only event seam.

**After graph:** CE `ContextAssemblyRuntime` → `RuntimeEventRecorderPort` + `ContextAssemblyUCLRuntime` → `MessageSequenceArtifactExecutionPort` / `OptimizationArtifactRepository`; Nexus implementations structurally satisfy contracts; `ContextEngine` uses `validate_context_assembly_*` only.

**New contracts:** `intergrax/contracts/runtime_event_recording.py`; `intergrax/runtime/context_lifecycle/message_sequence_execution_port.py`.

**Tests:** `tests/unit/context/test_ce_r1_r1_structural_runtime_boundary.py`. **Gate:** extended `check_ce_canonical_semantic_handles.py`.

| Run | Result |
| --- | ------ |
| CE-Q | 22 passed |
| context + nexus context | 551 passed |
| EBH-4 encapsulation gate | 8 passed |

**IN-SCOPE BLOCKER:** 0. **FRZ PASS delta:** 0. **FRZ-TEN PASS delta:** 0.

```text
CE-01-R1-R1 = READY FOR AUDIT
CE-01-R1 = READY FOR AUDIT
CE-01 = READY FOR AUDIT
```

## CE-01-R1-R2 — Message sequence execution contract extraction (2026-10-02)

**START_HEAD:** `63e18ae9291c3c53fd2e13d4662ba36366143e81`

**Root cause:** `MessageSequenceArtifactExecutionPort` (and ABI consumers) depended on DTO types defined in `intergrax/runtime/token_optimization/message_sequence_artifact.py` (including `TYPE_CHECKING` imports) — contract → implementation leak.

**DTO inventory (§4):**

| Type | Port ABI? | Semantic contract? | Implementation? | Action |
| --- | ---: | ---: | ---: | --- |
| `MessageSequenceArtifactSourceGroupProof` | yes | yes | no | moved to contract |
| `MessageSequenceArtifactExecutionRequest` | yes | yes | no | moved to contract |
| `MessageSequenceArtifactExecutionReceipt` | yes | yes | no | moved to contract |
| `MessageSequenceArtifactExecutionResult` | yes | yes | no | moved to contract |
| `InternalMessageSequenceModelCall` | no | no | yes | stay in executor module |
| `MessageSequenceArtifactExecutionReason` | no | no | yes | stay (reference executor failures) |
| `MessageSequenceArtifactExecutionError` | no | no | yes | stay (reference executor failures) |
| `MessageSequenceArtifactExecutor` | no | no | yes | stay in token_optimization |

**Before:** Port → DTO types in `message_sequence_artifact.py` → executor module.

**After:** `message_sequence_execution_contract.py` (DTOs + Port) ← `message_sequence_artifact.py` (executor + re-export aliases).

**Canonical owner:** `intergrax/runtime/context_lifecycle/message_sequence_execution_contract.py`. **Compatibility:** `message_sequence_execution_port.py` re-exports; `token_optimization.message_sequence_artifact` and `token_optimization.__init__` re-export DTOs (same class objects).

**Gate:** `check_ce_canonical_semantic_handles.py` — contract/port modules must not import `message_sequence_artifact`; single class definition per ABI type; executor imports contract.

**Tests:** CE-Q + structural 25 passed; context+nexus 554 passed; mandatory MS/compaction/public-claims slice 234 passed (2 LKW doc link tests fail — doc path drift, not R2 ABI); EBH-4 encapsulation 8 passed.

**Pyright (R2 slice):** 1 pre-existing error in `durable_compaction_candidate.py:504` (return path); 0 new contract-boundary errors.

**HEAD unblockers (same session):** `contracts.py` — restore `@dataclass` on `DurableCompactionSourceIdentity`, add missing `_require_sha256_hex` / `_require_non_empty_source_refs`, import durable lossiness constants; test helpers updated for `workspace_id` / `context_scope_id` / `artifact_ownership` / repository `ownership` (HEAD drift, not R2 semantics).

**FRZ PASS delta:** 0. **FRZ-TEN PASS delta:** 0.

```text
CE-01-R1-R2 = READY FOR AUDIT
CE-01-R1-R1 = READY FOR AUDIT
CE-01-R1 = READY FOR AUDIT
CE-01 = READY FOR AUDIT
CE-02 = NEXT / NOT ENTERED
PLUG-01 = NOT ENTERED
HARNESS-FINAL = NOT ENTERED
```

## CE-01 — Parent Current-HEAD Reconciliation (2026-10-02)

**Parent task:** HARNESS-RESIDUAL / CE-01 — current-HEAD parent reconciliation (not a new architecture wave).  
**START_HEAD / FINAL_COMMIT baseline:** `e9aa0842a28fb792d5cb0baf418f59ca052c75d2` (`fix(context): extract message sequence execution contract`).  
**origin/development @ audit:** `e9aa0842a28fb792d5cb0baf418f59ca052c75d2` (matches pre-audit pin).

### Original blocker → child remediations → current status

| Track | Issue | Current HEAD |
| ----- | ----- | ------------ |
| **CE-01 (pre-R1)** | Legacy `handles`-only `ContextProviderContext`; 39 CE/Nexus test failures | **0 failures** — typed `runtime` required (`context_engine.py:193-198`); helpers in `testing_support/context_assembly_test_runtime.py` |
| **R1** | `runtime: Any` on CE contract | `ContextAssemblyRuntime` Protocol + `ContextProviderContext.runtime: ContextAssemblyRuntime \| None` |
| **R1-R1** | Concrete Nexus/UCL/event-bus coupling on CE boundary | `RuntimeEventRecorderPort`, `ContextAssemblyUCLRuntime`, `MessageSequenceArtifactExecutionPort` + `validate_context_assembly_*` |
| **R1-R2** | Port ABI DTOs in `message_sequence_artifact.py` | Canonical DTOs + Port in `message_sequence_execution_contract.py`; implementation imports contract |
| **Parent CE-01-R1-R2-PY** | Pyright H: `object` ucl_runtime in test helper | **Child remediation:** `isinstance(..., ContextAssemblyUCLRuntime)` before validate/pass-through |

### Closed-world inventory (dependency surfaces)

| Surface | Role | Owner | Contract vs impl | Callers / notes |
| ------- | ---- | ----- | ---------------- | --------------- |
| `intergrax/context/contracts.py` | CE request/fragment/provider ctx | CE | Contract | Engine, providers, gates |
| `intergrax/context/assembly_runtime.py` | Assembly + UCL runtime Protocols | CE | Contract | Nexus deps, tests |
| `intergrax/context/registry.py` | Provider registry | CE | Contract | `DefaultNexusContextEngine` |
| `intergrax/contracts/context_assembly.py` | Cross-tier assembly contract | CE | Contract | Composition |
| `intergrax/contracts/runtime_event_recording.py` | Event recorder port | Platform | Contract | Assembly runtime validation |
| `intergrax/runtime/context_lifecycle/message_sequence_execution_contract.py` | UCL execution ABI + Port | UCL/CE boundary | Contract | Port, Nexus UCL, token_opt executor |
| `intergrax/runtime/context_lifecycle/message_sequence_execution_port.py` | Re-export shim | UCL | Contract | Consumers |
| `intergrax/runtime/token_optimization/message_sequence_artifact.py` | Reference executor | Token opt | Implementation | Imports contract DTOs |
| `intergrax/runtime/nexus/context/context_engine.py` | CE engine implementation | Nexus locus | Impl satisfies CE | Graph, UAEP, ACP |
| `intergrax/runtime/nexus/context/assembly_runtime_deps.py` | Typed runtime bundle | Nexus locus | Impl | `build_graph_provider_context_bundle` |
| `intergrax/runtime/nexus/context/ucl_orchestration.py` | UCL wiring | Nexus locus | Impl | UCL runtime struct |
| `intergrax/runtime/nexus/context/legacy_assembly_runtime_bridge.py` | Deprecated bridge | Nexus | Test/migration only | **0 production call sites** (maintenance gate) |

### Current dependency + ownership graph

```text
CONTEXT_ENGINEERING (contracts, registry, assembly semantics)
        ↓
ContextAssemblyRuntime / ContextAssemblyUCLRuntime (Protocols)
        ↓
MessageSequenceArtifactExecutionPort + canonical execution DTOs (context_lifecycle)
        ↑ structural satisfaction
Nexus DefaultNexusContextEngine + assembly_runtime_deps + ucl_orchestration
        ↑
Token Optimization MessageSequenceArtifactExecutor (reference impl)
```

Tier-0 `intergrax/context/**` does **not** import Nexus implementation modules for CE semantics.

### Parent test / gate matrix (@ `e9aa0842` + pyright fix commit)

| ID | Command | Result |
| -- | ------- | ------ |
| A | `uv run pytest -p no:xdist tests/qualification/ce_01/` | **15 passed** |
| B | `uv run pytest -p no:xdist tests/unit/context/` | **340 passed** |
| C | `uv run pytest -p no:xdist tests/unit/runtime/nexus/context/` | **214 passed** |
| D | `uv run pytest -p no:xdist tests/unit/applications/test_context_wiring.py` | **5 passed** (HARNESS-WIRING-01 absent) |
| E | `uv run pytest -p no:xdist tests/integration/runtime/test_context_engine_paths.py` | **2 passed** |
| F | `uv run pytest -p no:xdist tests/unit/context/test_ce_r1_r1_structural_runtime_boundary.py` | **10 passed** |
| G | `check_context_tier0_import_boundary.py` + `check_ce_canonical_semantic_handles.py` | **exit 0** |
| H | Pyright CE assembly slice (incl. `testing_support/context_assembly_test_runtime.py`) | **0 errors** (after CE-01-R1-R2-PY) |
| I | Pyright UCL execution slice | **0 errors** |

Log: `.tmp/session/ce-01-r1-r2/pytest-matrix.log`

### Tenant Isolation Audit (CE-01 local)

**Verdict: PASS**

- `ContextAssemblyRequest.tenant_id` / `ContextFragmentScopeRef.tenant_id` enforced on assembly path (`contracts.py`).
- CE-Q3 / scope isolation gates in `tests/qualification/ce_01/` (**green**).
- Cross-tenant fragment rejection is fail-closed (no silent global scope).
- Full tenant storage/credential/adversarial matrices remain **TENANT-X** global owners where not exercised by CE path.

### FRZ scoped evidence (no PASS promotion)

Contributions only for listed FRZ IDs in parent prompt (OWN, BND, CTR, TYP, PLG, RPL, TRC-05, REG, TEN) — evidence = green CE-Q + unit/nexus suites + maintenance gates + structural boundary tests + local tenant gates. **Global checklist unchanged.**

### Unresolved (@ parent reconciliation)

| Class | Count |
| ----- | ----- |
| IN-SCOPE BLOCKER | 0 |
| TRACKED FREEZE DEBT | Durable compaction / TOKEN-CE-* / optional OTel — prior § classifications unchanged |
| ENVIRONMENT/TEST ISSUE | 0 |

### Parent recommendation

```text
HARNESS-RESIDUAL / CE-01 = READY FOR AUDIT
HARNESS-FINAL = NEXT / NOT ENTERED
global FRZ PASS delta = 0
new FRZ-TEN PASS delta = 0
```

**Not set by this record:** roadmap `CE-01 = CLOSED`, global `FRZ-* = PASS`, checklist promotion — independent exact-SHA GitHub audit only.

## Independent exact-SHA closure audit

**AUDITED_SHA:** `a8d47a6396c3e5e73a979be74429ed59a93e1551`  
**RESULT:** **ACCEPTED** / **CLOSED**

Independent exact-SHA audit (GitHub, outside Cursor AI) consumed parent reconciliation evidence including accepted parent test matrix on audited commit (see § CE-01 — Parent Current-HEAD Reconciliation — Parent test / gate matrix).

| Outcome | Result |
| ------- | ------ |
| CE-01-R1-R2 | **CLOSED** |
| CE-01-R1-R1 | **CLOSED** |
| CE-01-R1 | **CLOSED** |
| HARNESS-RESIDUAL / CE-01 | **CLOSED** |
| IN-SCOPE BLOCKER | **0** |
| unclassified findings | **0** |
| Tenant Isolation Audit (local CE scope) | **PASS** |
| global FRZ PASS delta | **0** |
| new FRZ-TEN PASS delta | **0** |
| HARNESS-FINAL | **NEXT** / **MANDATORY** |

**Not granted by this audit:** global `FRZ-* = PASS`, global **TENANT-X** certification, HARNESS-FINAL implementation or closure.


## Note (2026-12-12): SCHED-01 row in the stage reconciliation

The original table above shows SCHED-01 as **CLOSED** (independently accepted @ `433ff5fb97262c4bad84ea2a4173dc3711d7aa08`). That wording is not supported at that pin: [`HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md`](HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md) still reads READY FOR AUDIT, and the roadmap ledger row for HARNESS-RESIDUAL / SCHED-01 (`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, line 2074) records SCOPED EVIDENCE ONLY with no independent acceptance stamp at the pin. Read the SCHED-01 row as scoped evidence only. The CE-01 status above is not changed by this note.

## AFS-W7-05 note at M3 (2026-12-21, append-only)

Pin: M3 = `026479a835588a281517cf302e390e6770b725bc`. The counts above ("15 passed" and the combined batches) are the earlier text and are history. At M3 the package `tests/qualification/ce_01/` ran locally with an explicit path as the run `ce_01_0`: 20 passed, 0 failed, 0 errors, 0 skipped (JUnit sha256 `6b1bc9adde7262f67766d99ff80682421502b037754de1dfbce85afed8fe8b32`). It includes `test_model_call_site_inventory_is_exact` (INV-17; the OD-AF-44 single-round exception stands) and `test_ce_q13_assembled_context_carries_provenance_fields`. The related package `tests/qualification/ce_02/` ran as `ce_02_0`: 21 passed (digest `28821bf5543a39acb02e7294ab099198533443b1bc3d53728efde5d09d0d73ac`). `tests/unit/agents/test_uaep_executor_context_assembly_posture.py` ran in a clean checkout: 4 passed. The unit batches (`tests/unit/context/`, nexus context, wiring) were not re-run for this record, so the earlier counts for them are not verified at M3. This note changes no verdict.
