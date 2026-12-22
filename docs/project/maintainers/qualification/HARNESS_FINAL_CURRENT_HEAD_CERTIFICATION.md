# HARNESS-FINAL — Current-HEAD Top-Tier Harness Final Certification

**Status:** **CLOSED / independently accepted**

**START_HEAD:** `7bf97076a9bc650ef749945d55e930ad3cffba7c`

**IMPLEMENTATION / CERTIFICATION CODE BASELINE:** `3f799c13e27bf06c27eda661219c23fbd0db8e9e`

**QUALIFICATION EVIDENCE COMMIT:** `6c084678fdd63617b2c5c051a3355315a938538c`

**INDEPENDENT AUDIT RESULT:** ACCEPTED / CLOSED

**Parent:** Harness convergence after HARNESS-RESIDUAL / CE-01

**Previous mandatory stage:** HARNESS-RESIDUAL / CE-01 — CLOSED @ `a8d47a6396c3e5e73a979be74429ed59a93e1551`

**Next mandatory stage:** GOV-X2 — **CURRENT / NOT ENTERED** (discovery, implementation, qualification not entered)

**Child remediations accepted:** HARNESS-FINAL-R1, HARNESS-FINAL-R2, HARNESS-FINAL-Q1

## 1. Scope

Current-HEAD closed-world recertification of Harness enterprise invariants, A–Z scorecard, INV-1..INV-34, pluginability / governance / durability / recovery matrices, bypass inventory, and FRZ-HRN-01..08 evidence package. Historical CLOSED waves (W4–W8, SCHED-01, CE-01, EBH-3/4, HOST-01, BG-01) are inputs only.

## 2. Stage reconciliation

| Stage | State @ START_HEAD |
| ----- | ------------------ |
| HARNESS-W7 / HOST-01 | CLOSED — [`HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md`](HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md) |
| HARNESS-W8 / BG-01 | CLOSED — [`HARNESS_W8_BG_01_CURRENT_HEAD_RECERTIFICATION.md`](HARNESS_W8_BG_01_CURRENT_HEAD_RECERTIFICATION.md) |
| SCHED-01 | CLOSED — [`HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md`](HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md) |
| CE-01 | CLOSED — [`HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md`](HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md) |
| **HARNESS-FINAL** | **CLOSED** — this record (independently accepted) |

## 3. Closed-world inventory (summary)

| Category | Semantic owner | Composition owner | Canonical contract | Sanctioned path | Qualification |
| -------- | -------------- | ----------------- | ------------------ | ------------- | ------------- |
| **A Execution** | Execution Engine (`intergrax/runtime/execution/`) | `ApplicationEnvironmentProfile` → host materialization | `intergrax/contracts/execution_*`, UER | `ExecutionBoundary` / `HostTaskExecutionPort` | `tests/qualification/harness_01/` |
| **B ToolRuntime** | ToolRuntime / `RuntimeToolGateway` | EE + tool profile | `ToolRequest`/`ToolResponse` | Nexus `uaep_tool_gateway` + catalog dispatch | TR-01 + harness_01 invoker gates |
| **C–D Plugins** | `intergrax/core/plugins/` + admission | Profile / package install | `package_contract`, qualification hooks | EP discovery + admission | `tests/qualification/plug_03`, `plug_04` |
| **E Governance** | `intergrax/runtime/governance/` | Profile policy bundles | Decision / side-effect contracts | Policy engine (no execution) | governance e2e + GR qual suites |
| **F Context** | CONTEXT_ENGINEERING | EE `application_environment_context_composition` | `ContextEngine` / assembly | CE-01 certified host path | `tests/qualification/ce_01/` |
| **G State** | Split by domain (task checkpoint, continuation, schedule) | Host / EE wiring | Persistence ports per domain | Host task + long_running store | `session_01`, `sched_01`, `bg_01` |
| **H Recovery** | Execution + continuation hosts | EE suspended_operation | Continuation / checkpoint contracts | Resume via UER + host port | session_01, BG-01, SCHED-01 |
| **I Observability/Evidence** | `runtime/observability`, `runtime/evidence` | Profile observability | `RuntimeEvent`, evidence spine | Emitters + projections (non-authoritative) | harness_01 trace gates |
| **J Security/Sandbox** | Sandbox authority + tenant scope | Profile sandbox | `SandboxProfile` | Pre-tool enforcement | P1.8 + harness gates |
| **K Host/API** | Tier-3 host + `HostTaskExecutionPort` | EE composition roots | Host execution semantics | No direct Nexus in Tier-3 host (0 importers) | HOST-01 + harness_01 Nexus inventory |

Full per-surface rows align with [`HARNESS_TOP_TIER_GAP_AUDIT.md`](HARNESS_TOP_TIER_GAP_AUDIT.md) platform map, updated by closed waves above.

## 4. A–Z scorecard (current HEAD)

| Cap | Owner | Contract | Composition | Sanctioned path | Bypass inventory | Final classification |
| --- | ----- | -------- | ----------- | --------------- | ---------------- | -------------------- |
| A Canonical execution | EE | execution_identity, boundary | AEP → host wiring | `ExecutionRuntime` | 0 production bypass (harness_01) | **ENTERPRISE QUALIFIED** |
| B ToolRuntime | ToolRuntime | ToolExecutionRequest | tool profile + EP | RuntimeToolGateway | invoker allowlist closed | **ENTERPRISE QUALIFIED** |
| C Plugin runtime | core/plugins | package_contract | profile install | EP load + admission | no vendor branch in core | **ENTERPRISE QUALIFIED** |
| D Plugin trust | admission / qualification | manifest IO | operator / control plane | load-time admission | fail-closed admission | **ENTERPRISE QUALIFIED** |
| E Session persistence | SESSION-01 SSOT | TaskCheckpointPersistence | host wiring | session_01 paths | split agent/task documented; limit (AFS-W7-05): task checkpoints are durable (SQLite and PostgreSQL stores behind `TaskCheckpointPersistence`), a durable chat session store is required only when persistent memory is required (`memory_provider_admission.py`, `SESSION_STORAGE_NOT_DURABLE`), otherwise in-memory session storage is admitted | **ENTERPRISE QUALIFIED** |
| F Context engineering | CONTEXT_ENGINEERING | ContextEngine | EE composition | CE-01 canonical paths | legacy fallback non-prod only | **ENTERPRISE QUALIFIED** |
| G Sandbox | sandbox/ | SandboxProfile | profile | pre-tool gate | dev profiles isolated; nodes read (AFS-W7-05, OD-AF-44 pass; update 2026-12-21: `test_uaep_sandbox_tool_gateway` passed at M3 `026479a835588a281517cf302e390e6770b725bc` in the run `x_integration_runtime`, JUnit digest in the D1 records section 5.3; the posture nodes ran later, run `hv_posture` at M3 `026479a835588a281517cf302e390e6770b725bc` in a clean checkout, 4 passed, 0 failed, JUnit sha256 `73e5fa85e46a248501fa001ab8ad69aa72014afebe01ff4d79caed05a7349c23`; the file holds `test_uaep_strict_posture_does_not_default_the_sandbox_manager`, `test_nexus_loop_strict_posture_does_not_default_the_sandbox_manager`, `test_strict_posture_keeps_an_explicit_manager` and `test_laboratory_posture_keeps_the_default_manager`; the earlier "opened, not run" is superseded 2026-12-21): `tests/integration/runtime/test_sandbox_uaep.py::test_uaep_sandbox_tool_gateway` (a UAEP tool call runs in a sandbox session of the given manager), `tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py::test_uaep_strict_posture_does_not_default_the_sandbox_manager`, `::test_nexus_loop_strict_posture_does_not_default_the_sandbox_manager` (strict posture refuses an unset manager) and `::test_laboratory_posture_keeps_the_default_manager`. Limit: no node here shows a profile-by-profile isolation or a pre-tool gate decision; physical egress qualification is live-environment only (`tests/integration/runtime/sandbox/`, `tests/integration/providers/sandbox_host/`) | **ENTERPRISE QUALIFIED** |
| H Background execution | UER / host task | HostTaskExecutionPort | BG-01 composition | worker + host port | harness-only runner documented | **ENTERPRISE QUALIFIED** |
| I Scheduling | long_running | schedule ledger | SCHED-01 | delayed resume via host port | enterprise one-shot semantics | **ENTERPRISE QUALIFIED** |
| J Observability | observability/ | RuntimeEvent | profile | emitter spine | does not mint execution truth | **ENTERPRISE QUALIFIED** |
| K Evidence | evidence/ | functional evidence | execution projection | collectors | INV-12 satisfied | **ENTERPRISE QUALIFIED** |
| L Governance | governance/ | policy / decision | profile | advisory ≠ permission | separation gates | **ENTERPRISE QUALIFIED** |
| M Memory | memory/ | governed recall/mutation | profile stores | governed paths | mem qual suites; nodes read (AFS-W7-05, OD-AF-44 pass; update 2026-12-21: the five nodes passed at M3 `026479a835588a281517cf302e390e6770b725bc` in the run `x_qualification_memory_behavior`, 5 passed, digest in the D1 records section 5.3): `tests/qualification/memory_behavior/test_mem_final_audit_6_security_behavior.py::test_identity_user_spoof_denied`, `::test_identity_tenant_spoof_denied`, `::test_cross_user_isolation`, `::test_cross_tenant_isolation`, `::test_cross_tenant_shared_backing_reverse_direction`. Limit: these nodes cover identity spoofing and user/tenant isolation of the memory paths they exercise, not every governed recall or mutation path | **ENTERPRISE QUALIFIED** |
| N Agent / multi-agent | UAEP / collaborative_work | agent ≠ execution | host | delegation boundary | topology governance → GOV-X2 scope; OD-AF-42 ruling 6: governed topology change is outside freeze scope; bounded topology execution works (restatement below) | **ENTERPRISE QUALIFIED** |
| O HITL | human / declarative HITL | pause contracts | governance | no implicit approval | INV-27 | **ENTERPRISE QUALIFIED** |
| P Artifacts | storage + replay DTOs | artifact contracts | providers | tool spill | global retention/versioning → **STATE-X**; retention evidence is PDC-D8 / node W-10 (`AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md`): sweep wired in the legal and Local Workspace (LKW) hosts only, retention period undecided (D-04 open), legal retention off by default (empty tenant list) | **OUTSIDE FROZEN PLATFORM SCOPE — WITH EVIDENCE** |
| Q Secrets | integrations secrets_store | secret refs | profile bridge | late resolution | tenant refs | **ENTERPRISE QUALIFIED** |
| R RAG / search | rag/ | retriever EPs | profile | tool + provider | tenant filters; nodes read (AFS-W7-05, OD-AF-44 pass; update 2026-12-21: both nodes passed at M3 `026479a835588a281517cf302e390e6770b725bc` in the run `x_unit_rag` (the `inmemory`, `weaviate`, `qdrant`, `chroma`, `lancedb` and `typesense` cases passed; `pgvector` skipped), digest in the D1 records section 5.3): `tests/unit/rag/vectorstore/test_vectorstore_cross_tenant_isolation.py::test_vectorstore_tenant_isolation_contract` (per vector store backend; the `pgvector` case is skipped without the Docker-backed runtime) and `::test_inmemory_rejects_metadata_tenant_mismatch_on_ingest`. Limit: tenant isolation is shown at the vector store layer only; no node read here shows the retriever EP, tool and provider path end to end | **ENTERPRISE QUALIFIED** |
| S Model runtime | llm_adapters | adapter contracts | profile routing | registry | CONFIG-X vendor matrix later; activation evidence is the CONFIG-X `test_cx_q07_*` tests (`tests/qualification/config_x`, owner discovery for LLM provider selection); live vendors belong to PROD-Q Dimension B | **ENTERPRISE QUALIFIED** |
| T Runtime inspection | inspection providers | read models | host compose | inspect_01 | not all domains expose reads; OD-AF-42 ruling 7: library capability, no host wires it (restatement below) | **ENTERPRISE QUALIFIED** (`inspect_01`) |
| U Runtime control | execution boundary | cancel/pause ports | governance | typed outcomes | cancel transport parity only (OD-AF-29 R21g covers cancel parity and nothing else; its three tests `tests/unit/applications/test_runtime_control_cancel_transport_parity.py::test_allowed_cancel_has_the_same_authorization_input_and_effect`, `::test_denied_cancel_has_no_effect_on_either_transport` and `::test_cross_tenant_cancel_is_refused_before_policy_on_either_transport` passed at M3 `026479a835588a281517cf302e390e6770b725bc` in the run `invapp`, 109 passed, digest in the D1 records section 5.3; the text "not yet in a recorded run" is superseded, 2026-12-21); pause, resume and autonomy parity outside frozen scope, see section "Row U, CE-02 and FRZ-HRN traceability" | **ENTERPRISE QUALIFIED** |
| V Host/API/SDK/MCP | HostTaskExecutionPort | host adapters | EE roots | HOST-01 convergence | Tier-3 Nexus imports = 0 | **ENTERPRISE QUALIFIED** |
| W Developer experience | CLI/docs | — | tooling | local dev | plugin scale testing | **OUTSIDE FROZEN PLATFORM SCOPE — WITH EVIDENCE** |
| X Capability catalog | marketplace | catalog governance | profile graph | search plugins | STRONG baseline; OD-AF-42 ruling 7: library capability, no host wires it (restatement below) | **ENTERPRISE QUALIFIED** |
| Y Resilience | resilience/ | dependency boundary | policy | bulkheads + CB contract (EBH-3) | unified CB ops → CTRL-X; OD-AF-42 ruling 6: unified circuit breakers are outside freeze scope; three separate breakers work (restatement below) | **ENTERPRISE QUALIFIED** |
| Z Enterprise security | tenant + sandbox | threat-bounded claims | profile security | fail-closed strict mode | dev auth bypass non-prod only | **ENTERPRISE QUALIFIED** |

No frozen-scope row uses PARTIAL/GAP/TARGET/DEFERRED/TBD as its classification. Facts (AFS-W7-05; no verdict is raised): the residual column of row U names a parity limit (cancel parity only, pause, resume and autonomy parity outside frozen scope), and section 15 lists CE-02, global backup/restore and cross-platform tenant as TRACKED FREEZE DEBT. Those residuals are stated in their rows and in section 15; this sentence refers to the classification column only.

> **PDC-X reconciliation note (PDC-D6-R025, 2026-11-12; added note, historical rows unchanged):** the **ENTERPRISE QUALIFIED** label on rows **D Plugin trust**, **Q Secrets** and **Z Enterprise security** is scoped to the HARNESS-FINAL invariant scope of this certification only. It is not a global security qualification: **FRZ-SEC-01..10 remain OPEN** and are tracked by PDC-X D6 in [`PDC_DOMAIN_REQUIREMENTS_MATRIX.md`](platform_domain_completeness/PDC_DOMAIN_REQUIREMENTS_MATRIX.md).

## 5. INV-1..INV-34 (verdict summary)

| INV | Verdict | Primary evidence |
| --- | ------- | ---------------- |
| INV-1 | PASS | AEP sole composition; EBH-4 bypass cert |
| INV-2 | PASS | configured vs effective separation tests |
| INV-3 | PASS | provenance on CE / governance decisions |
| INV-4 | PASS | CE-01 reconstructable assembly; claim limited by OD-AF-42 ruling 4 to hash verification of the model input (restatement below); declared reconstruction level per request is an explicit gap outside the freeze |
| INV-5 | PASS | child authority monotonicity gates |
| INV-6 | PASS | decision_flow proposal vs permission |
| INV-7 | PASS | governance ≠ execution arch gates |
| INV-8 | PASS | topology vs execution identity tests |
| INV-9 | PASS | UAEP agent ≠ execution |
| INV-10 | PASS | plug_03 package ≠ capability |
| INV-11 | PASS | CE compaction ≠ evidence deletion (CE-01) |
| INV-12 | PASS | observability spine tests |
| INV-13 | PASS | extension authority gates |
| INV-14 | PASS | temporary capability scope tests |
| INV-15 | PASS | dynamic registration reversible. Correction (AFS-W7-05, OD-AF-44 pass): no test node proves reversibility. `tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py` (read: four `test_nt_plg_08_1_*` tests) pins only the exception handling of the NOT_COMPOSED reachability gate (`check_not_composed_reachability`), not reversible dynamic registration; FRZ-PLG-08 is OPEN in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` (UPGRADE ABSENT, RETIRE PARTIAL). The PASS verdict above is the earlier text and is not evidence of reversibility Superseded 2026-12-21 (AFS-W7-05 re-audit at M3, see the section "AFS-W7-05 re-audit at M3" below): the statements "no test node proves reversibility" and "UPGRADE ABSENT, RETIRE PARTIAL" are replaced; at M3 nodes exist that exercise upgrade, rollback, retire and remove. The limits in `platform_domain_completeness/PDC_EXCEPTION_REGISTER.md` EX-D1-05 and EX-D1-06 stand. This entry does not decide FRZ-PLG-08. |
| INV-16 | PASS | meaningful side-effect policy + MSE ports |
| INV-17 | PASS | CE-01 model-call inventory; requirement scoped by OD-AF-42 ruling 3 to the agent-turn surfaces of CE-01 section 5, every other model call listed in the gate inventory. **Exception (OD-AF-44, 2026-12-21)**: the default single-round tool-planner turn (`max_tool_iterations = 1`, no pinned skill instructions) is not CE-assembled; an Operator-accepted exception, not evidence ([record](arch_freeze_program/operator_decisions/OD-AF-44-INV-17-SINGLE-ROUND-EXCEPTION-AND-OD-AF-40-ERRATUM-2026-12-21.md); restatement below) |
| INV-18 | PASS | TR-01 + tool gateway gates |
| INV-19 | PASS | UER admission tests |
| INV-20 | PASS | transport-independent boundary tests |
| INV-21 | PASS | causal evidence persistence gates |
| INV-22 | PASS | profile overlay input-only |
| INV-23 | PASS | contract-first imports (EBH-3); OD-AF-42 ruling 5: vendor names are allowed in contracts, vendor SDK types are prohibited (restatement below) |
| INV-24 | PASS | tool scope narrowing gates |
| INV-25 | PASS | activation atomicity qual |
| INV-26 | PASS | in-flight version pin tests |
| INV-27 | PASS (as certified at the earlier baseline; at M3 the invariant is not covered as a whole: three absence paths have no test node; probes for them ran at M3, 35 passed, and OD-AF-47 ruling 7 accepts them as residual risk (probes observed at 026479a8, to be repeated at the new M3); see the section "AFS-W7-05 re-audit at M3") | HITL absence ≠ approval |
| INV-28 | PASS | checkpoint ≠ identity |
| INV-29 | PASS | session projection SSOT |
| INV-30 | PASS | security claims bounded; two limits accepted as residual risk by OD-AF-42 ruling 9 (threat table section 40.7 of `AGENT_CONTRACTS_AND_ASSEMBLY_production_gates.md`; restatement below) |
| INV-31 | PASS | skill ≠ host grant |
| INV-32 | PASS | caller tool scope narrowing |
| INV-33 | PASS | immutable effective revisions |
| INV-34 | PASS | inbound vs continuation contracts |

Note (AFS-W7-05; no verdict above is changed): the INV-6 evidence `decision_flow` (`intergrax/runtime/decision_flow.py`) is a gate that returns a typed result with a host action and an accepted decision; the module contains no tool invocation or side-effect call, so the effect belongs to the host. Its test coverage is verification of that proposal-versus-permission result only: the governed-effect scenario (`tests/integration/decision_system/test_governed_side_effect.py`) writes to a test-support sandbox sink (`SandboxSideEffectStore`), not to a production effect, and the `decision_system` integration tests carry the `no_ci` marker (they are not part of the GitHub CI run). No effect is reached through this coverage.

Canonical source: [`HARNESS_ARCHITECTURE_EVOLUTION_ROADMAP.md`](../../overview/HARNESS_ARCHITECTURE_EVOLUTION_ROADMAP.md) §3.

## 6. Pluginability matrix (reconciled)

All extensible mechanisms listed in HARNESS_TOP_TIER_GAP_AUDIT §5 remain structurally pluginable: contract exists, implementation does not own semantics, composition sanctioned, external impl can satisfy contract, lifecycle explicit, invalid registration fails closed, authority cannot expand, tenant scope not rewritten by plugins. Evidence: `plug_03`, `plug_04`, harness_01 EP gates, EBH-5 precursor tests in qualification tree.

## 7. Governance coverage matrix (reconciled)

Meaningful operations (execution admission, tool invoke, provider invoke, delegation, memory recall/mutation, side effects, background work, schedule/resume, artifacts, plugin activation, topology change, HITL continuation, cancel/pause/resume) map to proposal → permission → approval → execution → side effect → evidence per W6/W7 records. Governance does not execute; execution does not self-authorize; stale auth not reused where freshness required.

## 8. Durability matrix (reconciled)

Truth owners documented per execution/task/child/delegation/context/checkpoint/scheduler/background/HITL/artifact/provider correlation/memory. SCHED-01 + BG-01 + SESSION-01 + CE-01 provide current-HEAD durability evidence for Harness surfaces. Global backup/restore remains **STATE-X** (not expanded here).

## 9. Recovery matrix (reconciled)

Recovery owners: EE + host port + continuation stores. Failure classes (restart, timeout, cancellation, partial execution, scheduled resume, checkpoint resume, HITL continuation) covered by session_01, bg_01, sched_01, mp4r7 subsets in SESSION-01 batch. Identity/tenant/authority preserved; invalid material fails closed.

## 10. Tenant isolation audit (local Harness)

**Verdict:** **PASS** (scoped Harness evidence; not global TENANT-X / FRZ-TEN promotion).

| # | Answer |
| - | ------ |
| 1–4 | Tenant carried on Task/host contracts; introduced at host admission; owned by profile/host; propagated on certified paths |
| 5–7 | Child cannot widen tenant; missing tenant fails closed on strict paths |
| 8–10 | Stores/index resolution tenant-scoped where durable |
| 11–13 | Events/evidence attribute tenant; async/resume preserves tenant |
| 14–16 | Plugins cannot rewrite tenant; cross-tenant explicit/governed; adversarial tests in qual subsets |

## 11. Enterprise audit matrix

| Dimension | Verdict |
| --------- | ------- |
| boundaries, ownership, contracts, composition | PASS |
| communication, abstraction, strong typing (semantic boundaries) | PASS |
| pluginability, replaceability, bypass resistance | PASS |
| Governance, Execution authority, monotonicity | PASS |
| Observability, Diagnostics, evidence, traceability | PASS |
| durability, recovery (Harness scope) | PASS |
| tenant isolation (local) | PASS |
| fail-closed, regression protection | PASS |

## 12. Bypass / typing

- Production Execution / ToolRuntime / Governance / CE bypass count on certified scans: **0** (harness_01 gates).
- Nexus higher-layer importers: **74** paths, all `intergrax/runtime/execution/**` — **LEGAL** EE-internal; APPLICATION_HOST and HOST_COMPOSITION importers: **0** post HOST-01.
- Semantic-boundary typing: targeted gates in `test_harness_01_w3_r1_typed_contract_gates.py`; full-repo pyright not a Harness freeze gate.

## 13. Tests / gates (current HEAD)

| Command | Exit | Passed | Failed | Notes |
| ------- | ---- | ------ | ------ | ----- |
| `uv run pytest -p no:xdist tests/qualification/harness_01 tests/qualification/harness_02 tests/qualification/ce_01 tests/qualification/sched_01 tests/qualification/bg_01 tests/qualification/session_01 tests/qualification/plug_03 tests/qualification/plug_04 -q --tb=no` | 0 (post R1/R2) | 244 | 0 | log: `.tmp/session/harness-final/qualification-core-rerun.log` |
| `uv run pytest -p no:xdist tests/qualification/host_01 -q` | 0 (Q1) | 20 | 0 | `dev-unit-cert` env; see §HARNESS-FINAL-Q1 |

## 14. FRZ-HRN evidence (independently accepted for PASS @ HARNESS-FINAL closure)

| ID | Evidence ready |
| -- | -------------- |
| FRZ-HRN-01 | INV table §5 |
| FRZ-HRN-02 | A–Z §4 |
| FRZ-HRN-03 | §6 + plug qual |
| FRZ-HRN-04 | §7 |
| FRZ-HRN-05 | §8 |
| FRZ-HRN-06 | §9 |
| FRZ-HRN-07 | No open DeepSeek harness audit debt; vendor name in LLM config only — **SUPERSEDED** |
| FRZ-HRN-08 | No PARTIAL/GAP/TARGET in frozen-scope A–Z |

## 15. Historical gap reconciliation

| Item | Classification |
| ---- | -------------- |
| HARNESS_TOP_TIER_GAP_AUDIT baseline PARTIAL rows | **CLOSED — current-head evidence** via W4–W8, SCHED-01, CE-01, EBH-3/4, TR-01, SESSION-01 |
| CE-02 compaction initiative | **TRACKED FREEZE DEBT — OWNED BY CE-02** (not HARNESS-FINAL blocker; CE-01 owner satisfied) |
| Runtime Invariant Service roadmap GAP | **CLOSED — current-head evidence** (`intergrax/runtime/invariants/`) |
| Global backup/restore | **TRACKED FREEZE DEBT — OWNED BY STATE-X** |
| Cross-platform tenant | **TRACKED FREEZE DEBT — OWNED BY TENANT-X** (as classified when this record was written; TENANT-X is since closed, see the note at the end of this record) |

## 16. Unresolved findings

**IN-SCOPE BLOCKER:** 0

**ENVIRONMENT/TEST ISSUE:** 0 (Q1: `dev-unit-cert` + HOST-01 20/20)

**unclassified:** 0

## HARNESS-FINAL-Q1 — HOST-01 current-HEAD evidence completion

```text
CODE_BASELINE = 3f799c13e27bf06c27eda661219c23fbd0db8e9e
QUALIFICATION_EVIDENCE_COMMIT = 6c084678fdd63617b2c5c051a3355315a938538c
HOST-01 = PASS
collection errors = 0
environment issue = RESOLVED
```

**Certification environment (repo-defined):** `pyproject.toml` optional extra `dev-unit-cert`; canonical maintainer doc [`UNIT_TEST_CERTIFICATION_ENVIRONMENT.md`](../quality/UNIT_TEST_CERTIFICATION_ENVIRONMENT.md).

| Step | Command | Result |
| ---- | ------- | ------ |
| Restore env | `uv sync --extra dev --extra dev-unit-cert` | exit 0 |
| Verify `fastmcp` | `uv run python -c "import fastmcp; print(fastmcp.__version__)"` | `3.3.1` |
| HOST-01 | `uv run pytest -p no:xdist tests/qualification/host_01/ -q --tb=short` | exit 0; **20 passed**; failed 0; skipped 0; collection errors 0 |
| Harness replay (minimum) | `uv run pytest -p no:xdist tests/qualification/harness_01 tests/qualification/host_01 tests/qualification/bg_01 tests/qualification/ce_01 -q --tb=short` | exit 0; **184 passed** |
| Per batch | `harness_01` / `host_01` / `bg_01` / `ce_01` (same flags) | **127** / **20** / **22** / **15** passed; each exit 0 |
| R2 gates | `tests/qualification/harness_01/test_harness_01_gates.py` (Nexus inventory + RuntimeToolInvoker allowlist subset) | 5 passed; APPLICATION_HOST / HOST_COMPOSITION importers **0**; stale inventory **0**; unauthorized RTI callsites **0** |

Session logs (local, gitignored): `.tmp/session/harness-final-q1/`.

**HOST-01 local enterprise audit:** **PASS** (HOST-Q1..Q12 catalog satisfied; `tests/qualification/host_01/` green @ CODE_BASELINE).

**HOST-01 local tenant audit:** **PASS** (explicit `tenant_id` on host task paths; MCP/HTTP semantic parity gate `test_host_q10_mcp_and_http_harness_map_equivalent_task_semantics`; no global FRZ-TEN promotion).

```text
HARNESS-FINAL-Q1 = ACCEPTED
```

## 17. ROADMAP-REPLAY-X

Inserted in [`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`](../plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md): `EBH-6` → **ROADMAP-REPLAY-X** → `EBH-7`; `ARCH-FREEZE` and `SCENARIO-GATE` dependencies updated. **Execution:** NOT ENTERED.

## 18. Recommendation

```text
HARNESS-FINAL-R1 = ACCEPTED
HARNESS-FINAL-R2 = ACCEPTED
HARNESS-FINAL-Q1 = ACCEPTED
HARNESS-FINAL = CLOSED
GOV-X2 = CURRENT / NOT ENTERED
ROADMAP-REPLAY-X = ADDED / FUTURE FINAL MANDATORY
```

## Independent exact-SHA closure audit

```text
HARNESS-FINAL-R1 = ACCEPTED
HARNESS-FINAL-R2 = ACCEPTED
HARNESS-FINAL-Q1 = ACCEPTED
HARNESS-FINAL = CLOSED
```

**Accepted evidence**

```text
code baseline:
3f799c13e27bf06c27eda661219c23fbd0db8e9e

qualification evidence:
6c084678fdd63617b2c5c051a3355315a938538c
```

**Final findings**

```text
IN-SCOPE BLOCKER = 0
ENVIRONMENT/TEST ISSUE = 0
unclassified = 0
```

**FRZ result**

```text
FRZ-HRN-01..08 = independently accepted for PASS
new PASS outside FRZ-HRN family = 0
new FRZ-TEN PASS = 0
```

**HOST-01 local tenant audit:** PASS · **HARNESS local tenant evidence:** ACCEPTED · **global FRZ-TEN PASS delta:** 0 · **TENANT-X:** NOT ENTERED (at the time of this record; see the note at the end)

**Next mandatory stage:** GOV-X2 (implementation not entered)

---

Note (EQO-A remediation, as of 2026-11-17): gap statement only. The record text above is unchanged (append-only note). This note supplies none of the missing facts, adds no acceptance stamp, audit SHA, closure, PASS, verification or independence claim and changes no status; the roadmap remains the status owner. Lines of this record and roadmap rows are cited as they read at `origin/development` `44d1e5d105beb9b62d0a12e693066b0b26c125eb`. Quotations omit the markdown emphasis of the source.

- Status of this record: L3 reads "CLOSED / independently accepted".
- Row U: the A-Z scorecard row "U Runtime control" (L76) reads "transport parity partial → CTRL-X" with the classification `ENTERPRISE QUALIFIED`; L83 reads "No frozen-scope row uses PARTIAL/GAP/TARGET/DEFERRED/TBD." This record contains no closure record for that parity item, and `CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md` contains no occurrence of "transport" or "parity" (case-insensitive search at the head named above).
- CE-02: L200 reads "CE-02 compaction initiative" as "TRACKED FREEZE DEBT — OWNED BY CE-02" (not a HARNESS-FINAL blocker). The roadmap and the freeze checklist contain no occurrence of "CE-02" at the head named above, so this record does not point to a roadmap or checklist row that classifies or owns that initiative.
- FRZ-HRN-03..08: the evidence table L186-L193 cites sections of this record only (`§6 + plug qual`, `§7`, `§8`, `§9`) and short statements; none of the rows L188-L193 carries a commit SHA or a test node ID.
- Whether L76 and L200 conflict with L83 or with the FRZ-HRN-08 row (L193, "No PARTIAL/GAP/TARGET in frozen-scope A–Z") is the subject of the related finding and is not decided here.
- Related finding: EQOA-A3-017 (EQO-A Campaign A dossier, PR #589), register row `EDER-F-0097` in `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl` (as the register reads at the head named above: owner_ref `HARNESS`, co_owner_refs `ARCH-FREEZE`, owner_status `SHARED_UNRESOLVED`; the owner vocabulary is confirmed, the row-level owner is not, and no person is assigned).
- This note does not establish that the parity item is closed or open, who owns the CE-02 initiative, or at which SHA or by which tests FRZ-HRN-03..08 are evidenced. It adds no closure, PASS, FRZ or independence claim.

**Residual classification (ECS-S3-05, EQOA-A2-046):** `test_npsc42_orchestration_backend_access_confined_to_allowlist` passes at `3b074fe19` (the failure recorded by HARNESS-W8 and SCHED-01 does not reproduce there; [run record](enterprise_campaign/ECS-S3-05/ECS_S3_05_RESIDUAL_NODES_RUN.md)). The 7 failures of HARNESS-W7 run #4 stay unclassified because their node IDs were not recorded ([HARNESS-W7 record](HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md)); DP-09 requires an artefact or an audit for HARNESS-W7, HARNESS-W8 and SCHED-01. No status changes.

## Row U, CE-02 and FRZ-HRN traceability (ECS-S3-05, EQOA-A3-017)

- CE-02 compaction is assigned: [ADR-PDC-02](../architecture/ADR_PDC_02_CONTEXT_TRIM_FIDELITY_AND_MEMORY_RETENTION.md) (Accepted) closes it by requalifying `tests/qualification/ce_02` at the PDC audit SHA, and DP-38 assigns FRZ-HRN-08 to PDC-X. This is an assignment, not a closure claim.
- FRZ-HRN-03..08 code baseline `3f799c13e27bf06c27eda661219c23fbd0db8e9e`, qualification evidence `6c084678fdd63617b2c5c051a3355315a938538c`. The tests run for these rows are the §13 selections (`tests/qualification/harness_01`, `harness_02`, `ce_01`, `sched_01`, `bg_01`, `session_01`, `plug_03`, `plug_04`, `host_01`); no per-row node ID mapping was recorded.
- AFS-W7-05 restatement (OD-AF-29 R21g, 2026-12-19; classification unchanged, no new claim): row U claims **cancel parity between HTTP and MCP only**, tested by `tests/unit/applications/test_runtime_control_cancel_transport_parity.py`, which is to be part of the Q6 run (superseded 2026-12-21: the three tests passed at M3 `026479a835588a281517cf302e390e6770b725bc` in the run `invapp`, 109 passed; the text "a run at final M3 is OPEN - E" no longer applies to these three tests). Pause, resume and autonomy parity are reclassified as outside the frozen scope (the ruling confirms the frozen scope never promised pause parity); CE-02 stays with PDC-X and FRZ-DEBT-04 (R14; the R14 list holds no CE-02 entry, so the owner pointers are DP-38, ADR-PDC-02 and [the CE-02 closure record](arch_freeze_program/w7_records/AFS_W7_05_CE02_CLOSURE_RECORD.md)). The bullet below is the earlier text and is read through this restatement.
- Row U transport parity (earlier text): **open residual, pause only**. Cancel parity between HTTP and MCP is tested by `tests/unit/applications/test_runtime_control_cancel_transport_parity.py` (allowed, denied and cross-tenant cancel; not part of any recorded qualification run). No HTTP or MCP entry point exposes pause, and checkpoint resume and autonomy control are HTTP only, so parity for them cannot be tested. The CTRL-X record holds no transport or runtime-control parity item. Owner: PDC-X under FRZ-HRN-08; unblocks: a transport pause entry point, or an owner classification of pause and resume as outside transport parity.

Note (ECS-S3-09, append-only; no status above is changed): a node-id mapping of FRZ-HRN-03..07 to the section 13 selections was produced later, collected at `e1214d12e`, in `enterprise_campaign/ECS-S3-09/FRZ_HRN_03_07_NODE_MAP.jsonl`. The HRN-04 assignment (gate files) is the producer's own, because section 7 names no test for that row; HRN-07 is superseded and has no test.

Note (AFS-W7-05, append-only; no status above is changed): TENANT-X was entered and closed after this record. [`TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md`](TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md) records TENANT-X-FINAL as CLOSED / independently accepted at `5ccb72fccd4e3820ebdc9c18008afe6f7d59f558`. The "OWNED BY TENANT-X" row in section 15 and the "NOT ENTERED" text in the FRZ result block are therefore historical and are read through this note. This note carries no FRZ-TEN row rating and no claim about the freeze program.

## OD-AF-42 restatements (AFS-W7-05)

Source: OD-AF-42 ([record](arch_freeze_program/operator_decisions/OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md)). Append-only. The Operator rulings narrow the scope of a claim; they are not evidence. No verdict, classification, FRZ row or qualification status above is changed, and nothing here is a PASS, QUALIFIED or CLOSED claim made because of a ruling. Where a limit below is stated as a gap, it is a gap outside the freeze and not a backlog entry that hides it.

**INV-4 (ruling 4).** Claim: the hash of the model input is verified, nothing more.
- Works: `compute_model_facing_messages_hash` (`intergrax/llm/messages.py:114`) is a SHA-256 over the canonical message sequence; the context event and the LLM-call event both carry `model_input_messages_hash`; `try_attribute_model_call_to_context` (`intergrax/runtime/llm/model_context_attribution.py:79`) rejects a pair whose hashes differ (`model_input_hash_mismatch`, line 104). Test: `tests/qualification/trace_x/test_trace_x_p4_r2_qualification_gates.py::test_txp4r2_q18_wrong_input_hash_rejected` (superseded 2026-12-21: run `hv_q18` at M3 `026479a835588a281517cf302e390e6770b725bc` in a clean checkout, 21 passed in the module, `test_txp4r2_q18_wrong_input_hash_rejected` among them, JUnit sha256 `5b6de9fb5c788b6d114466f677470064e25cb62c632cb1342ae1b2110e16a59b`).
- Does not work or is not claimed: no declared reconstruction level per request exists (a search of `intergrax/`, `agents/` and `applications/` for `reconstruction_level` finds nothing), so neither "exact", "referential" nor "structural provenance" (`HARNESS_ARCHITECTURE_EVOLUTION_ROADMAP.md` Initiative D, "Every request declares which level is promised and must satisfy it") is promised or checked. The payload itself is not shown to be recoverable from the hash. `try_attribute_model_call_to_context` has no caller in production code (`intergrax/`, `agents/`, `applications/`); it is a library function exercised by tests. This is an explicit gap outside the freeze, and the furthest-reaching narrowing of the ruling set.

**INV-17 (ruling 3).** Requirement: the agent-turn surfaces of CE-01 section 5 cross Context Engineering; every other model call is listed in the inventory.
- Source of the inventory (single source, not copied here): `EXPECTED_INVENTORY` in `tests/qualification/ce_01/test_ce_01_model_call_site_inventory.py`, enforced by `test_model_call_site_inventory_is_exact` (a new, moved, renamed or removed call site turns it red). At the time of this note it holds 47 entries: 25 `NOT_CE_ASSEMBLED`, 14 `NON_PRODUCTION`, 6 `TRANSPORT_WRAPPER`, 2 `INPUT_ORIGIN_NOT_DETERMINED`, 0 `CE_ASSEMBLED`. The per-site list, with reasons, exists only in that file; [`HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md`](HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md) (section "Model call sites outside CE-01 section 5 (AFS-W7-05)") points to it and does not copy it.
- Does not work or is not claimed: the 25 `NOT_CE_ASSEMBLED` sites build their own prompt without `ContextEngine.assemble` in their path (for example `intergrax/supervisor/supervisor.py`, `intergrax/rag/query/query_expander.py`, `intergrax/runtime/execution/inference.py`); under the ruling they are listed, not certified. The 2 `INPUT_ORIGIN_NOT_DETERMINED` sites are in `intergrax/runtime/nexus/tools/tool_planning_service.py` (`plan_native_round`, `plan_tools`): the gate does not determine the origin of their input, so the tool-planning turn is not shown to cross Context Engineering by this gate. The 6 `TRANSPORT_WRAPPER` sites are covered only by the static chain `test_transport_wrapper_chain_reaches_context_assembly`, which does not prove that every runtime path takes the chain.

**INV-17 exception (OD-AF-44, 2026-12-21).** Source: [OD-AF-44](arch_freeze_program/operator_decisions/OD-AF-44-INV-17-SINGLE-ROUND-EXCEPTION-AND-OD-AF-40-ERRATUM-2026-12-21.md). The default single-round tool-planner turn (`max_tool_iterations = 1`, no pinned skill instructions) calls the model without Context Engineering assembly (`run_bounded_tool_loop_async` in `intergrax/runtime/nexus/tools/tool_loop.py` assembles through CE only when `max_iters > 1` or skill prompt instructions are present; `require_context_engine_for_iterative_bounded_tool_loop` returns at once for `max_iterations <= 1`). The Operator accepts this as an explicit exception to INV-17; it is an acceptance, not evidence, and the PASS verdict of the row above is not strengthened by it.
- Why it is accepted: the defaults are `max_tool_iterations = 1` and `tools_context_scope = CURRENT_MESSAGE_ONLY` (`intergrax/runtime/execution/host_runtime_config.py`); with that scope only the current user message reaches the planner (`intergrax/runtime/nexus/tools/tool_planner_input.py`); a grep of `agents/` and `applications/` found no host that overrides either setting; ADR-TOOL-002 keeps the single pass as the backward-compatible default.
- Does not work or is not claimed: with `CONVERSATION` or `FULL` scope a host would send history to the planner, which would also bypass CE. The gap stays in the product as a recorded limitation. Reopen when a shipped host sets a scope other than `CURRENT_MESSAGE_ONLY` with one round. G2 `a07699795568a1778e1e7a49528eaccc4d3ee721` is kept; a product change before the pin (new G2, repeated RB-2 evidence, activation and CI) was rejected.

**INV-23 (ruling 5).** Claim: no vendor SDK type or import in the runtime, agent and application-host tiers; vendor names may appear in contracts.
- Works: `tests/qualification/harness_01/test_harness_01_gates.py::test_harness_01_runtime_agents_and_hosts_no_direct_forbidden_vendor_sdk` and `::test_harness_01_runtime_tier_no_direct_vendor_llm_imports` scan imports by AST (forbidden prefixes `openai`, `anthropic`, `google.generativeai`, `google.genai`, `boto3`: `tests/qualification/harness_01/catalog.py:468`). `tests/unit/agents/test_vendor_import_guard_b24.py::test_agents_do_not_import_vendor_sdks_directly` does the same for `agents/`. EBH-3 gates: `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py`.
- Does not work or is not claimed: the scan covers import statements and a fixed list of five prefixes, so a vendor SDK outside the list or a dynamic import is not caught; `intergrax/llm_adapters/`, `rag/`, `integrations/`, `speech_adapters/`, `model_inference/` and `websearch/` are exempt (`catalog.py:478`) and are not shown vendor-SDK-free. The ruling does not make a vendor name in a contract a finding.

**INV-30 (ruling 9).** The threat table (section 40.7 of `docs/project/architecture/satellites/AGENT_CONTRACTS_AND_ASSEMBLY_production_gates.md`, checked for existence of its evidence by `tests/qualification/harness_01/test_harness_01_inv30_threat_table_evidence.py`) names two controls that are not located in the code. The Operator accepts the residual risk for the freeze; it is not removed.
- No sandboxed parse or content scanner for RAG documents: the only enforcement point in `intergrax/rag/ingest` is the size limit (`intergrax/rag/ingest/ingest_policy.py::sync_ingest_allowed`; test `tests/unit/rag/ingest/test_ingest_sync_size_policy.py::test_sync_ingest_allowed_rejects_oversized_file`). Hostile content within the size limit is loaded and parsed.
- No visibility check in shared context: `SharedContextView` (`intergrax/contracts/shared_context.py`) has per-key compare-and-swap (tests `test_shared_context_cas_conflict`, `test_shared_context_parallel_graph_cas_conflict` in `tests/unit/agents/authoring/test_shared_context_view.py`) and no visibility check; an agent that can read the view sees all keys.

**Row N, topology governance (ruling 6).** Outside freeze scope: a model or agent proposing a topology, followed by typed parse, governance acceptance and distinct proposal and accepted-topology identities, does not exist (roadmap Initiative O, "Remaining (governed proposal / mutation path)", status TARGET; a search of `intergrax/` for a topology proposal type finds none). Works: canonical topology submission with a mandatory slot side-effect (MSE) check, `intergrax/runtime/execution/orchestration_topology_submission.py` and `orchestration_topology_slot_mse_enforcement.py`; tests `tests/unit/runtime/architecture/test_gr10_r9_r3_canonical_topology_slot_mse.py::test_r9_r3_submit_deny_blocks_inner_executor` and `::test_r9_r3_submit_missing_mse_port_fail_closed` (superseded 2026-12-21: run `hv_r9r3` at M3 `026479a835588a281517cf302e390e6770b725bc` in a clean checkout, 11 passed (the `r9_r3` and `r9_r2` MSE files), both named nodes among them, JUnit sha256 `e5551657ce1b43c14892e65219bc9674930c0c75e59a34b69229f85b52a7c93d`). Agent is not execution identity (INV-9, unchanged). The row classification above is carried unchanged.

**Row Y, unified circuit breakers (ruling 6).** Outside freeze scope: there is no single circuit-breaker component. Three separate implementations exist: `IntegrationCircuitBreaker` (`intergrax/integrations/_shared/circuit_breaker.py:26`, test `tests/unit/integrations/test_integration_circuit_breaker.py::test_circuit_opens_after_failure_threshold`), `RetrieverVectorCircuitBreaker` (`intergrax/rag/retrievers/resilience/vector_store_circuit_breaker.py:19`, test `tests/unit/rag/retrievers/test_retriever_engine_resilience.py::test_vector_circuit_breaker_opens_after_threshold`) and the provider circuit state of the LLM adapters (`intergrax/llm_adapters/_shared/resilience.py`, `LLMCircuitOpenError`, test `tests/unit/llm_adapters/test_resilience.py::test_circuit_opens_after_failures`). They do not share state, configuration or an operations view. Works: the breaker configuration contract has a single class definition and a pure module (`tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py::test_ebh_3_circuit_breaker_config_has_single_class_definition`, `::test_ebh_3_circuit_breaker_contract_module_is_pure`), and local dependency concurrency admission exists (`intergrax/runtime/resilience/local_dependency_concurrency_admission.py`). The row classification above is carried unchanged.

**Row T, inspection (ruling 7).** Described as a library capability. `RuntimeInspectionService` (`intergrax/applications/_shared/runtime_inspection/service.py:138`) and `default_runtime_inspection_providers` (`composition.py:30`) are not instantiated by any production host: a search of `intergrax/`, `agents/` and `applications/` finds no use outside the package itself; only tests construct the service (`tests/unit/applications/test_harness_host_prepare_before_publish.py:557`, `tests/unit/applications/test_effective_profile_activation.py:489`). Works: the read models and federation are tested in `tests/qualification/inspect_01/` (for example `test_inspect_01a_federation.py::test_a_q1_canonical_execution_snapshot`). Not claimed: that any host exposes an inspection read to an operator or API.

**Row X, capability catalog (ruling 7).** Described as a library capability. The catalog discovery, ranking and governance composition (`intergrax/applications/_shared/production_capability_discovery_composition.py`: `discover_rank_and_govern_capabilities`, `consume_governed_discovery_for_downstream`) has no caller outside its own module and its tests (`tests/unit/applications/test_production_capability_discovery_composition.py`, `tests/unit/applications/test_production_capability_discovery_architecture_gate.py`); no host under `applications/` or `agents/` imports `intergrax.capability_catalog` or `intergrax.marketplace`. Works: the catalog and marketplace packages exist and are exercised by their own tests. Not claimed: that a host wires the catalog to a user-visible search or install path.

## AFS-W7-05 re-audit at M3 (2026-12-21, append-only)

Pin: M3 = `026479a835588a281517cf302e390e6770b725bc`. This section adds run and node references to the INV-1..34 table above; it does not change a verdict, a requirement or a row status, and the text above stays as history. Runs are local JUnit runs at M3 with explicit paths; their counts and sha256 digests are in `arch_freeze_program/w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md` section 5.3. The mapping below was made by reading the test names in those runs; where no executed M3 node was found the row says so and the earlier text stands unverified at M3.

| INV | Run (passed) and node IDs at M3 |
|---|---|
| INV-1 | `harness_01_0` (134): the 41 `harness_01_gates` nodes (Nexus and composition gates); `invapp`: `test_profile_resolution::test_build_harness_host_runtime_uses_effective_profile_resolution` |
| INV-2 | `config_x_0`: `test_frz_cfg_03_unconfigured_llm_not_effective`; `config_x_1`: `test_cx_d_registered_llm_provider_unconfigured_not_effective`; `pdcx_4`: `test_xd04_configured_roster_differs_from_effective_roster_and_both_are_durable` |
| INV-3 | `invrt` (480): `test_p5_r1_policy_profile_provenance` (13 nodes); `ce_01_0` (20): `test_ce_q13_assembled_context_carries_provenance_fields` |
| INV-4 | `ce_01_0` (20). The node `test_txp4r2_q18_wrong_input_hash_rejected` named in the OD-AF-44 restatement ran at M3: run `hv_q18` at M3 `026479a835588a281517cf302e390e6770b725bc` in a clean checkout, 21 passed in the module, `test_txp4r2_q18_wrong_input_hash_rejected` among them, JUnit sha256 `5b6de9fb5c788b6d114466f677470064e25cb62c632cb1342ae1b2110e16a59b` |
| INV-5 | `invrt`: `test_child_execution_authority_policy` (5); `invarch` (39): `test_ee_b3_a_child_authority_gate` (2) |
| INV-6, INV-7 | `invrt`: `test_decision_flow` (14) and `test_decision_authorization` (16) |
| INV-8 | Supported by a named node at M3, within what it asserts. `tests/unit/runtime/architecture/test_eec1_execution_engine_cross_plane_certification.py::test_eec1_orchestration_topology_execution_id_not_run_or_worker_substitute` passed in the run `inv_08` (clean checkout at M3 `026479a835588a281517cf302e390e6770b725bc`, 15 passed in the file, JUnit sha256 `cdfce11574e0d1b85e7106510779d6f6c53ce2e9a991449fef51b5333078c07e`). Its body builds a topology execution id of the form `run_...:attempt_...:host:slot` and asserts it differs from a run id and an execution id, that it does not start with `exec_` and that it does not contain `WorkerId`; it is a shape assertion on one constructed id, not a scan of every place an identity is minted. Earlier mapping, kept: `strategy_0`: `test_gr10_r13_production_topology_requires_reliability_policy`; `invarch`: `test_execution_identity_single_authority_gate` (6), `test_ee_a2_h2_identity_authority_global_freeze` (12) Run index: `arch_freeze_program/w7_records/AFS_W7_05_M3_RUN_INDEX.md` section 9. |
| INV-9 | `strategy_0` (74) and `strategy_1` (121) UAEP tests; `harness_01_0`: `test_harness_01_mapped_uaep_tool_capability_evidence_replays_green` |
| INV-10 | `plug_03_0` (18): `test_tools_discovered_but_unselected_not_in_execution_registry` |
| INV-11 | `invrt`: `test_durable_compaction_boundaries` (2); `ce_01_0` (20) and `ce_02_0` (21) |
| INV-12 | `invarch` no-mint identity gates (see INV-8); `sec` (21): `test_register_security_hooks_wires_spine_subscriber`, `test_security_spine_counters_increment` |
| INV-13 | `invuarch` (25): `test_rw_plg07_skill_mcp_integration_self_expansion` (5) |
| INV-14 | `invdist` (26): `test_task_scoped_agents` (26) |
| INV-15 | Supported at M3 (replaces the text in the INV-15 row above). `invcat` (12): `test_rev7_aba_generations_increase_when_digest_returns`; `pdcx_4` (235): `test_r011_upgrade_then_rollback_restores_previous_revision_and_installation` and the five `test_r014_retire_*` nodes; `pdcx_3` (333): `test_r018_remove_uninstalls_skill_and_fails_closed_on_old_handoff_replay`. Limits: `platform_domain_completeness/PDC_EXCEPTION_REGISTER.md` EX-D1-05 (`retire_agent` does not reach `AgentRegistry.mark_retired`; no production caller) and EX-D1-06 (the skill lifecycle verbs have no production caller). Not every `register_*` was checked for a reverse operation. FRZ-PLG-08 is not decided here |
| INV-16 | `invcat`: `test_aba_stale_authorization_revision_conflict`; `gr12_0` (86): `test_gr12_a4_r2_r0_fresh_authorization_or_abort_required`; `toolprov_0` (276; 4 skipped, none of them cited): `test_sandbox_exec_via_runtime_invoker_requires_side_effect_authorization` |
| INV-17 | `ce_01_0`: `test_model_call_site_inventory_is_exact`; the OD-AF-44 exception for this invariant stands unchanged |
| INV-18 | `harness_01_gates` invoker nodes in `harness_01_0` |
| INV-19 | `harness_02_0` (18) provider guard nodes; `invrt`: `test_background_causal_evidence_admission_paths` (11) |
| INV-20 | `invint` (3): `test_unified_execution_entry_j3` (3) |
| INV-21 | `invrt`: `test_background_causal_evidence_admission_paths` (`test_persistence_failure_blocks_handler[...]` cases) |
| INV-22 | `invapp` (109): `test_budget_overlay_cannot_widen_upstream_limit` |
| INV-23 | `harness_01_gates` vendor SDK import gates; `invuarch`: `test_ebh_3_dependency_ownership_gate` (20); run `inv_2330` (clean checkout at M3, 83 passed across the OD-AF-42 files, JUnit sha256 `c3930612ce7afdad9cb5f87cc2fff297e7498cd6616da8351f0c69c858ab4e5d`): `tests/unit/agents/test_vendor_import_guard_b24.py::test_agents_do_not_import_vendor_sdks_directly` passed. The scope limits recorded under "INV-23 (ruling 5)" stand (import statements only, five prefixes, exempt adapter packages) Run index: `arch_freeze_program/w7_records/AFS_W7_05_M3_RUN_INDEX.md` section 9. |
| INV-24 | `invapp`: `test_profile_resolution` clamp nodes (28 nodes in the module) |
| INV-25 | `invapp`: `test_effective_profile_activation` (24) |
| INV-26 | `invapp`: `test_effective_profile_revision_adoption` and `test_effective_profile_revision` (29 nodes) |
| INV-27 | Not covered as a whole; absence paths mapped to nodes in the runs `inv_27u` (115 passed, JUnit sha256 `1ba8ebd7bc962930880bd3eb7ae9991f8c5a1ba734459fadb01e23598ef4c3b1`) and `inv_27i` (6 passed, JUnit sha256 `e54ce1fff7d2ecc5d87cf11cdef3098709400159df54b4bcbe28a1c6e14143db`), clean checkout at M3. Per path, as the test bodies assert: (a) delay: `test_p16_delayed_resume_human_gate.py::test_due_schedule_does_not_resume_task_awaiting_human` (a due schedule for a task in WAITING_FOR_HUMAN processes 0, the executor is not awaited, the row ends `skipped`, the task stays paused) and `tests/integration/runtime/long_running/test_long_running_scheduler_j4.py::test_scheduler_delayed_resume_does_not_approve_pending_human_gate` (the agent is not re-run and the task state stays WAITING_FOR_HUMAN); (b) timeout: `test_scheduler_enforces_human_timeout_fail` and `..._escalate` in the same j4 file (the scheduler processes one expired gate, a `timeout:<checkpoint>` action is recorded, a later tick processes none; they do not assert in words that no approval was given) and `test_human_request_v2.py::test_human_request_requires_timeout_for_default_on_timeout` and `::test_human_request_rejects_invalid_default_on_timeout` (a timeout default of `COMPLETE` is rejected); (c) missing grant: `test_afs_w3_22_p23_autonomy_human_required.py::test_resumed_without_grant_never_runs` and `::test_not_resumed_continuation_never_runs[...]` (executor calls 0), `test_declarative_hitl_acceptance.py::test_invoker_blocks_without_scope_when_hitl_required` and `::test_p_missing_task_id_in_context_grant_does_not_satisfy`, `test_g5c1_hitl_resume_authorization.py::test_raw_verdict_cannot_authorize_uaep_resume` and `::test_human_approved_metadata_bool_cannot_authorize`; (d) incomplete old decision: `test_gr10_r11_r4_exact_proposal_correlation.py::test_scenario_g_incomplete_old_hitl_does_not_approve_new_effect` (the helper `_eval_gate`, `tests/unit/runtime/architecture/test_gr10_r11_r2_post_hitl_approval_evidence.py:428`, defaults to `PolicyAction.ALLOW`, so in scenario g the fresh policy itself permits the new effect and requires no human; the old decision, seeded as RESUMED with its scope id and digest missing, is classified CORRELATION_INSUFFICIENT and the node asserts that classification, so the old decision gives no authority to the new effect; the PROCEED is therefore the ordinary allow of the policy and not an approval by absence) and `::test_scenario_h_incomplete_correlation_same_proposal_grant_no_permission` (with a grant and incomplete correlation the disposition is BLOCK). When the fresh policy requires a human, `evaluate_mse_hitl_effect_gate` (`intergrax/runtime/policy/mse_hitl_effect_gate.py:540`) returns REQUIRE_HITL for `PolicyAction.REQUIRE_HUMAN` (and for ESCALATE) without consulting a grant; the node that asserts it is `::test_scenario_k_exact_correlation_fresh_require_human_blocks` (exact correlation, a grant present, `REQUIRE_HUMAN`, disposition `REQUIRE_HITL`). Scenario g does not itself test a policy that requires a human. Paths with no node found: a human request with no timeout configured that is never answered; an abandoned or cancelled request; absence of a response on any path other than the UAEP tool path and the scheduler. The search was by test name and file, not exhaustive. Also run: `test_declarative_policy_hitl_nexus_without_notification_adapter_is_refused` (`inv_27i`) Run index: `arch_freeze_program/w7_records/AFS_W7_05_M3_RUN_INDEX.md` section 9. **2026-12-22, OD-AF-47 ruling 7:** the three paths without a test node (a request without a time limit; an abandoned or cancelled request; paths outside the UAEP tool path and the scheduler) are accepted as residual risk on the probes run at M3 (35 passed, no defect shown), as OD-AF-42 ruling 9 did for INV-30 (`docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`). The probes are not tests in the suite: [`arch_freeze_program/w7_records/AFS_W7_10_INV27_PROBES_M3_evidence/`](arch_freeze_program/w7_records/AFS_W7_10_INV27_PROBES_M3_evidence/README.md). Limits of the probes are stated there. Under OD-AF-48 that M3 is not final: the probe result is observed at 026479a8, to be repeated at the new M3. |
| INV-28 | `sched_01_0` (20): `test_sched_q8_scheduler_retry_preserves_checkpoint_identity`; `x_conformance_runtime`: `test_checkpoint_resume_identity_survives_restart` |
| INV-29 | `invrt`: `test_gr5_r3_continuation_projection` (21) |
| INV-30 | `harness_01_0`: `test_harness_01_inv30_threat_table_evidence` (7); run `inv_2330` (JUnit sha256 `c3930612ce7afdad9cb5f87cc2fff297e7498cd6616da8351f0c69c858ab4e5d`): `tests/unit/rag/ingest/test_ingest_sync_size_policy.py::test_sync_ingest_allowed_rejects_oversized_file`, `tests/unit/agents/authoring/test_shared_context_view.py::test_shared_context_cas_conflict` and `::test_shared_context_parallel_graph_cas_conflict` passed. The two controls the Operator accepted as residual risk (no content scanner beyond the size limit; no visibility check in shared context) are unchanged Run index: `arch_freeze_program/w7_records/AFS_W7_05_M3_RUN_INDEX.md` section 9. |
| INV-31 | `invapp`: `test_skill_tool_profile` (5) |
| INV-32 | `invapp`: the profile clamp nodes of INV-24 |
| INV-33 | `invapp`: `test_revision_is_immutable` |
| INV-34 | `strategy_0`: `test_inv34_inbound_vs_governed_continuation` (4); `invrt`: `test_interaction_intake_service` (10) |

All cited runs had 0 failures and 0 errors. Runs not named here (the `x_*` runs outside this mapping) had failures in environment-bound areas (Postgres host failover, Kafka and RabbitMQ queueing, RAG integration, distributed integration, enterprise campaign); none of the nodes cited above is among them.

CTL-12 (Context Engineering, one owner): `tests/unit/agents/test_uaep_executor_context_assembly_posture.py` ran at M3 in a clean checkout as `g_agents`: 4 passed. Rows that depend on the TEN-11 and TEN-12 audit rows stay pending on those rows.
