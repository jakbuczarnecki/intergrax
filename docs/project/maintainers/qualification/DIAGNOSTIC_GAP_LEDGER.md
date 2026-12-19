# Diagnostic Gap Ledger

**EDER label:** `LIVE`

> **Currency note (EQO-A remediation, as of 2026-11-16).** The DG entries and their `Status` rows are point-in-time and are unchanged. Two entries read open although the domain documents at `258bbf6abb6fdbb92ef0185d058527fbb1e47f04` say otherwise: DG-003 (`Status` L103 "OPEN / architecture review") - `docs/project/architecture/DIAGNOSTICS.md` L441 describes `DiagnosticInvestigationView.operator_story` as a derived Diagnostics read model; DG-005 (`Status` L152 "QUALIFICATION CANDIDATE") - `docs/project/architecture/OBSERVABILITY.md` L954 reads **PROVEN** with `test_obs_dg005_distributed_topology_qualification.py`. The domain documents decide the status. The HARDEN banner below (2026-08-30) concerns the closed qualification program and is unchanged. Line references (L<n>) are to the files at that SHA, before this note was added.

> **HARDEN qualification status (2026-08-30):** Diagnostic hardening **closed**. Matrix M1–M24: **22 PROVEN**, **2 NOT_APPLICABLE** (M21, M22), **0** open P0/P1/P2 qualification gaps. See [`DIAGNOSTIC_HARDENING_CLOSEOUT.md`](DIAGNOSTIC_HARDENING_CLOSEOUT.md) and [`DIAGNOSTIC_E2E_MATRIX_HARDEN_4A.md`](DIAGNOSTIC_E2E_MATRIX_HARDEN_4A.md).
>
> **This ledger** remains the **operational** evidence-driven backlog (DG-xxx entries below) for future platform improvements - distinct from the closed HARDEN qualification program.

**Scope:** platform-wide Diagnostic Engine operational gap backlog
**Owner:** Observability / DIAG maintainers
**Architecture:** [`docs/project/architecture/DIAGNOSTICS.md`](../../architecture/DIAGNOSTICS.md) (canonical) · [`OBSERVABILITY.md`](../../architecture/OBSERVABILITY.md)
**Plan:** [`docs/project/maintainers/plans/OBSERVABILITY.md`](../plans/OBSERVABILITY.md)

This ledger records **proven** diagnostic gaps and **qualification candidates** discovered during real application and proof executions. It is evidence-driven backlog for the central Diagnostic Engine - not an application-specific wish list.

## Qualification taxonomy (documentation only)

| Level | Meaning |
|-------|---------|
| **DQ-0** | No canonical diagnostic visibility |
| **DQ-1** | Execution identity visible |
| **DQ-2** | Timeline reconstructable |
| **DQ-3** | Causal boundary localized |
| **DQ-4** | Primary failure proven |
| **DQ-5** | Full operator-ready diagnostic story |

## Entry contract

Each entry MUST distinguish:

- **PROVEN GAP** - confirmed by real execution evidence
- **QUALIFICATION CANDIDATE** - requires revalidation after a fix or fresh run
- **IDEA** - deferred design exploration only

Required fields per entry: ID, discovered by, failure scenario, terminal symptom, what engine could prove, last proven boundary, first failed/unknown boundary, root cause automatically proven (YES/NO), missing canonical evidence, missing diagnostic capability, manual work required, universal platform improvement, why not application-specific, priority (P0/P1/P2), status (OPEN / FIXED / REVALIDATED / DEFERRED / REQUIRES REVALIDATION / DESIGN REQUIRED / PARTIALLY ADDRESSED / DISPROVEN AS BLOCKER / QUALIFICATION CANDIDATE), related implementation, qualification result after fix.

---

## DG-001 - PRE-EXECUTION / OPERATOR STARTUP FAILURE VISIBILITY

| Field | Value |
|-------|-------|
| **ID** | DG-001 |
| **Discovered by** | LKW File Watcher proof / background worker qualification; LKW public Windows proof bootstrap qualification |
| **Failure scenario** | Critical host/application/worker or public proof bootstrap fails before canonical Task/Run creation |
| **Observed terminal symptom** | Worker container exits before TaskId/RunId; **or** official public `.bat` fails with `ModuleNotFoundError: local_workspace_application` before workload starts |
| **What Diagnostic Engine could prove** | Nothing for execution scope - no TaskId/RunId. Non-execution subject path is structurally available but not emitted by these bootstrap surfaces |
| **Last proven canonical boundary** | N/A (pre-execution) |
| **First failed/unknown boundary** | Host/application worker composition root; public proof launcher Python bootstrap |
| **Root cause automatically proven** | NO |
| **Missing canonical evidence** | Startup/bootstrap failure signal on platform spine before Task/Run exists |
| **Missing diagnostic capability** | Pre-execution host/worker/bootstrap failure representation with operator discovery |
| **Manual work that was required** | Container startup log inspection; manual `PYTHONPATH` workaround before bootstrap fix |
| **Universal platform improvement** | Represent critical host/application/worker/public-proof bootstrap failure before Task/Run/Attempt exists |
| **Why this is not application-specific** | Any queue-enabled Tier-3 host or public proof launcher can fail before execution identity is minted |
| **Priority** | P1 |
| **Status** | PARTIALLY ADDRESSED / ROOT CAUSE LOCALIZED |
| **Related implementation** | HOST-DIAG-2 typed `DiagnosticSubjectRef` + `signal_subjects` on `DiagnosticOrchestrationRequest`; HOST-DIAG-3 `HostedApplicationDiagnosticEventPublisher` for bounded `APPLICATION_FAILED` projection when product composition supplies tenant binding; **R1 audit** — [`DG_001_PRE_EXECUTION_STARTUP_FAILURE_VISIBILITY_AUDIT.md`](DG_001_PRE_EXECUTION_STARTUP_FAILURE_VISIBILITY_AUDIT.md); **DG-001B R1 architecture freeze** — [`DG_001B_WORKER_BOOTSTRAP_TYPED_FAILURE_PRODUCER_ARCHITECTURE.md`](DG_001B_WORKER_BOOTSTRAP_TYPED_FAILURE_PRODUCER_ARCHITECTURE.md); **DG-001B R5 real qualification** — [`DG_001B_REAL_CONTROLLED_BOOTSTRAP_FAILURE_QUALIFICATION_R5.md`](DG_001B_REAL_CONTROLLED_BOOTSTRAP_FAILURE_QUALIFICATION_R5.md); **DG-001B R6 final closure** — [`DG_001B_FINAL_CLOSURE_R6.md`](DG_001B_FINAL_CLOSURE_R6.md); **DG-001D R1 architecture freeze** — [`DG_001D_SUPERVISOR_PRE_ENGINE_FAILURE_ARCHITECTURE_AUDIT_R1.md`](DG_001D_SUPERVISOR_PRE_ENGINE_FAILURE_ARCHITECTURE_AUDIT_R1.md); **DG-001D R3 HOST-DIAG-3 conformance** — [`DG_001D_SUPERVISOR_HOST_DIAG_3_CONFORMANCE_R3.md`](DG_001D_SUPERVISOR_HOST_DIAG_3_CONFORMANCE_R3.md); **DG-001D R4 real qualification** — [`DG_001D_REAL_SUPERVISOR_PRE_ENGINE_FAILURE_QUALIFICATION_R4.md`](DG_001D_REAL_SUPERVISOR_PRE_ENGINE_FAILURE_QUALIFICATION_R4.md); **DG-001D final closure** — [`DG_001D_FINAL_CLOSURE.md`](DG_001D_FINAL_CLOSURE.md); **remaining surfaces prioritization** — [`DG_001_REMAINING_PRE_EXECUTION_SURFACES_PRIORITIZATION.md`](DG_001_REMAINING_PRE_EXECUTION_SURFACES_PRIORITIZATION.md) |
| **Qualification result after fix** | **Partial (DG-001 overall).** **Qualified sub-slice: DG-001B worker bootstrap visibility = CLOSED / QUALIFIED (R6).** Canonical authority: R5-R1-A attempt `dg001b-r5-r1-a-20260907132655` @ `aafeff9569b1270936da0fbc384d783e14fb3a72`. **Qualified sub-slice: DG-001D supervisor pre-engine visibility = CLOSED / QUALIFIED (final closure).** Canonical authority: R4 attempt `dg001d-r4-20260907145456` @ `a4b04eeeb5956408e847864773337cd396f50f68`. R1 PASS; R2 PASS @ `4dff9d136085fe46fbffc342d1bfc690ce7a8d85`; R3 PASS @ `70c342d4ccd0d65299bf433fbf7b74818e9f1b45`; R4 PASS — real supervisor subprocess, proof-owned failing `HostedApplicationEngineFactory`, Elasticsearch observability, Mongo durable persistence, separate-process `DiagnosticReadService`, recurrence `1 Problem / 2 occurrences`. **Qualified sub-slice: DG-001A hosted default wiring coverage = CLOSED / QUALIFIED.** Canonical authority: [`DG_001A_HOSTED_DEFAULT_HOST_DIAG_3_QUALIFICATION.md`](DG_001A_HOSTED_DEFAULT_HOST_DIAG_3_QUALIFICATION.md) @ qualification session on `development`. Platform default `run_hosted_application` is observability-only by design; canonical product `event_publisher_factory` + `build_hosted_application_diagnostic_event_publisher` qualifies Supervisor → HOST-DIAG-3 → Diagnostics without bypass. **Qualified sub-slice: DG-001C public launcher/bootstrap visibility = CLOSED / QUALIFIED (limit identified).** Canonical authority: [`DG_001C_PUBLIC_LAUNCHER_BOOTSTRAP_QUALIFICATION.md`](DG_001C_PUBLIC_LAUNCHER_BOOTSTRAP_QUALIFICATION.md) @ qualification session on `development`. Public transport wrappers delegate via canonical `uv run --project … python`; PRE-PYTHON / PYTHON-BOOTSTRAP failures do not reach Central Diagnostics by design (no identity/tenant/publisher); HOST-DIAG-3 boundary begins at product/host composition. **Remaining DG-001 surfaces (ordered):** **1** B0–B5-only failures before diagnostic prerequisites. LKW background worker is HOST-DIAG-3 wired; generic default foreground runner remains observability-only unless product overrides factory. |

---

## DG-002 - DIAGNOSTIC SCOPE DISCOVERY

| Field | Value |
|-------|-------|
| **ID** | DG-002 |
| **Discovered by** | LKW File Watcher proof / operator diagnostic qualification |
| **Failure scenario** | Operator has transport task reference, problem signal, or EventId but no canonical TaskId/RunId |
| **Observed terminal symptom** | DIAG-7 request requires explicit TaskId + RunId |
| **What Diagnostic Engine could prove** | Execution scope from ProblemId, transport reference, or EventId when canonical persistence is available; not from unstructured correlation alone |
| **Last proven canonical boundary** | ProblemId, transport reference, or EventId (when present) |
| **First failed/unknown boundary** | ~~Enterprise-scale transport causal-evidence lookup (unbounded public persistence read)~~ **removed** — transport bounded read qualified R3 |
| **Root cause automatically proven** | NO |
| **Missing canonical evidence** | ~~Bounded transport causal-evidence lookup contract~~ **addressed** — `page_for_transport_task` + bounded provider scan |
| **Missing diagnostic capability** | ~~Enterprise-qualified transport scope discovery under high fan-out evidence cardinality~~ **addressed** for transport reference path |
| **Manual work that was required** | Manual ID lookup across logs/stores when only unstructured correlation available |
| **Universal platform improvement** | Canonical discovery from **supported core references**: ProblemId, transport task reference (`provider` + `transport_task_id`), EventId |
| **Why this is not application-specific** | Any async or multi-host workload may surface transport/problem/event refs without explicit execution scope |
| **Priority** | P1 |
| **Status** | **CLOSED / QUALIFIED** |
| **Related implementation** | `f2198be56` — ProblemId scope discovery (Slice 1); `causal_transport_scope` — transport reference scope discovery (Slice 2); `runtime_event_scope` — EventId exact RuntimeEvent scope discovery (Slice 3); reassessment R1 — [`DG_002_SCOPE_DISCOVERY_REASSESSMENT.md`](DG_002_SCOPE_DISCOVERY_REASSESSMENT.md); bounded-read audit R1 — [`DG_002_TRANSPORT_BOUNDED_READ_HARDENING_AUDIT.md`](DG_002_TRANSPORT_BOUNDED_READ_HARDENING_AUDIT.md); transport bounded read R3 — [`DG_002_TRANSPORT_BOUNDED_READ_R3_QUALIFICATION.md`](DG_002_TRANSPORT_BOUNDED_READ_R3_QUALIFICATION.md); **final closure R4** — [`DG_002_FINAL_CLOSURE.md`](DG_002_FINAL_CLOSURE.md) |
| **Qualification result after fix** | **CLOSED / QUALIFIED.** Core Diagnostic Scope Discovery is enterprise-qualified for ProblemId, transport task reference, and EventId. Three-provider pluginability qualified; tenant isolation hard; identity minting none; transport bounded read hard max 1000. **Supported core references:** ProblemId, transport task reference (`provider` + `transport_task_id`), EventId. **Deferred extension:** correlation-based discovery. **Deferred / not core:** ExecutionId discovery. DG-004 CLOSED / QUALIFIED. DG-005 UNCHANGED. |

---

## DG-003 - OPERATOR DIAGNOSTIC STORY PROJECTION

| Field | Value |
|-------|-------|
| **ID** | DG-003 |
| **Discovered by** | LKW diagnostic qualification protocol |
| **Failure scenario** | DiagnosticOrchestrator runs ExecutionReconstruction and LifecycleAnalysis internally but bounded public result lacks operator-friendly timeline |
| **Observed terminal symptom** | Operator must interpret internal reconstruction artifacts manually |
| **What Diagnostic Engine could prove** | Internal reconstruction when scope known |
| **Last proven canonical boundary** | Varies by case |
| **First failed/unknown boundary** | Safe public operator projection |
| **Root cause automatically proven** | NO |
| **Missing canonical evidence** | Typed safe operator projection (no raw sensitive payloads) |
| **Missing diagnostic capability** | Last-good / first-failed / evidence story in bounded public API |
| **Manual work that was required** | Manual timeline assembly from partial engine output |
| **Universal platform improvement** | Safe typed operator diagnostic projection on orchestrator result |
| **Why this is not application-specific** | All hosted applications need bounded operator-readable failure stories |
| **Priority** | P2 |
| **Status** | OPEN / architecture review |
| **Related implementation** | - |
| **Qualification result after fix** | Pending |

---

## DG-004 - ASYNC TRANSPORT CAUSAL CONTINUITY IN EXECUTION DIAGNOSIS

| Field | Value |
|-------|-------|
| **ID** | DG-004 |
| **Discovered by** | LKW File Watcher proof (pre- and post DG-A fix) |
| **Failure scenario** | Queue-backed File Watcher → MessageBus → background execution path must be diagnosable as one async continuity story |
| **Observed terminal symptom (pre DG-A)** | No fresh background execution; worker assembly blocked qualification |
| **Observed terminal symptom (post DG-A)** | Fresh background execution exists; RuntimeEvents exist; `DiagnosticOrchestrator` reaches **DQ-2** but `has_transport_evidence=false` |
| **What Diagnostic Engine could prove (post-fix)** | Execution timeline reconstructable; transport causal continuity **absent** from reconstruction/result |
| **Last proven canonical boundary** | Background execution admission + runtime event history (post DG-A) |
| **First failed/unknown boundary** | Transport → execution causal continuity in diagnostic reconstruction (symptom: empty `ExecutionReconstruction.causal_evidence`; upstream producer/persistence cause **not yet proven** — see R1 audit) |
| **Root cause automatically proven** | NO |
| **Missing canonical evidence** | Transport causal evidence visible to `ExecutionReconstructor` / orchestrator result for fresh watcher execution |
| **Missing diagnostic capability** | Async continuity proof across MessageBus and background execution in central diagnosis |
| **Manual work that was required** | Manual correlation across watcher logs, bus, and worker execution |
| **Universal platform improvement** | Prove async causal continuity across MessageBus and background execution |
| **Why this is not application-specific** | Any queue-backed async host path shares this continuity requirement |
| **Priority** | P1 |
| **Status** | **CLOSED / QUALIFIED** |
| **Related implementation** | DG-A fix `24506c3c14e30984d78b7b22c5cd4c42e711d125`; APP-DIAG baseline program (see OBSERVABILITY plan § Phase APP-DIAG); **R1 root-cause audit** — [`DG_004_ASYNC_CAUSAL_CONTINUITY_ROOT_CAUSE_AUDIT.md`](DG_004_ASYNC_CAUSAL_CONTINUITY_ROOT_CAUSE_AUDIT.md); **R2 real qualification** — [`DG_004_REAL_ASYNC_CAUSAL_CONTINUITY_R2_QUALIFICATION.md`](DG_004_REAL_ASYNC_CAUSAL_CONTINUITY_R2_QUALIFICATION.md); **R3 final closure** — [`DG_004_FINAL_CLOSURE.md`](DG_004_FINAL_CLOSURE.md) |
| **Qualification result after fix** | **CLOSED / QUALIFIED.** Canonical async transport causal continuity is qualified end-to-end for the platform background-admission mechanism. Real LKW Kafka E0–E6 qualification proved: transport → execution identity → required causal evidence → durable cross-process persistence → execution read → ExecutionReconstructor → DiagnosticOrchestrator. Exact File Watcher replay is not a core blocker because the File Watcher path conforms to the same canonical admission/evidence mechanism. See R3 closure doc. |

---

## DG-005 - RUNTIME EVENT PERSISTENCE TOPOLOGY QUALIFICATION

| Field | Value |
|-------|-------|
| **ID** | DG-005 |
| **Discovered by** | LKW File Watcher proof observation |
| **Failure scenario** | HTTP host and worker appeared to use different runtime event physical topology |
| **Observed terminal symptom** | Diagnostic reconstruction may not see unified event history |
| **What Diagnostic Engine could prove (post DG-A fresh worker run)** | `runtime_history_completeness=complete`, `has_runtime_events=true` for fresh background execution |
| **Last proven canonical boundary** | Fresh worker execution runtime history complete for diagnosed scope |
| **First failed/unknown boundary** | Cross-topology event visibility for split HTTP-host/worker diagnostics |
| **Root cause automatically proven** | NO |
| **Missing canonical evidence** | Proof that split topology prevents diagnosis across host boundaries |
| **Missing diagnostic capability** | Cross-topology runtime history completeness qualification |
| **Manual work that was required** | Manual store topology comparison |
| **Universal platform improvement** | Ensure diagnostic reconstruction sees complete runtime history across host/worker topologies |
| **Why this is not application-specific** | Split host/worker topologies are common across Tier-3 applications |
| **Priority** | P2 |
| **Status** | QUALIFICATION CANDIDATE |
| **Related implementation** | - |
| **Qualification result after fix** | Suspected topology mismatch **disproven as blocker** for fresh worker execution diagnosis. Remains a qualification candidate for HTTP-host/worker cross-process cases only. |

---

## DG-A - BACKGROUND KAFKA WORKER CAUSAL DEPENDENCY WIRING DEFECT

| Field | Value |
|-------|-------|
| **ID** | DG-A (application/platform composition defect, not Diagnostic Engine feature gap) |
| **Discovered by** | LKW File Watcher proof |
| **Failure scenario** | `background_worker_factory.py` bypassed `resolve_host_queue_execution_dependencies` |
| **Observed terminal symptom** | `TypeError: create_kafka_worker() missing 1 required keyword-only argument: 'causal_evidence_persistence'` |
| **What Diagnostic Engine could prove** | N/A - pre-execution composition failure (see DG-001) |
| **Last proven canonical boundary** | Worker composition root |
| **First failed/unknown boundary** | `create_kafka_worker` assembly |
| **Root cause automatically proven** | YES (static/type surface) |
| **Missing canonical evidence** | N/A |
| **Missing diagnostic capability** | N/A |
| **Manual work that was required** | Container error log inspection |
| **Universal platform improvement** | All queue-enabled hosts must consume `HostQueueExecutionDependencies` |
| **Why this is not application-specific** | Canonical queue-worker contract applies to all Tier-3 queue hosts |
| **Priority** | P0 |
| **Status** | REVALIDATED |
| **Related implementation** | `24506c3c14e30984d78b7b22c5cd4c42e711d125` - `fix(lkw): use canonical queue execution dependencies` |
| **Qualification result after fix** | Old TypeError gone. Worker starts and remains alive. Kafka task consumed. Fresh runtime Task/Run created. RuntimeEvents exist. DiagnosticOrchestrator reaches DQ-2 on fresh execution. |

---

## Platform program - APP-DIAG / SCAFFOLD-DIAG baseline (registered)

**Canonical roadmap:** [`docs/project/maintainers/plans/OBSERVABILITY.md`](../plans/OBSERVABILITY.md) § Phase APP-DIAG

**Proven architectural gap:** APPLICATION DIAGNOSTIC BASELINE NOT GUARANTEED - a Tier-3 application composition root (LKW worker factory before DG-A; public proof launcher before bootstrap fix) can bypass mandatory observability/diagnostics/queue spine wiring. Scaffold generates observability extension templates but does **not** enforce universal diagnostic baseline or conformance gate.

**Target invariant (documentation only):** no Intergrax application is production-valid unless executions are canonically diagnosable; every scaffold-generated application is diagnostics-ready before domain logic is added.

**Implementation:** not in scope of LKW bootstrap / ledger reconciliation task - roadmap slices only.

---

## DG-006

**NOT CREATED.** Transport causal evidence absence in execution diagnosis is the post-fix proven state of **DG-004** - one canonical entry per capability gap.
