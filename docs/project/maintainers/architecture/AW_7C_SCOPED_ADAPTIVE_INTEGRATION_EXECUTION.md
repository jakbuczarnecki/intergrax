# AW-7C-P1-ARCH — Scoped Adaptive Integration Execution Architecture Lock

> **Status owner note (ECS-S3-05, EQOA-A1-023):** the stage status is owned by the `AW-7C` row of the [completion roadmap](../plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md): `[x] CLOSED` @ `2fab207f3e850f1b339523587a19906ea1e9b292`, production mechanism baseline `f8a0af31fa3c9c5320c7dec0df6de8f9f8caf95d`. Status lines below that read `CURRENT`, `READY FOR AUDIT`, `BLOCKED` or similar are the historical state at submission and are superseded. This note repeats no independence claim and changes no status.

## 1. Status and scope

| Field | Value |
| ----- | ----- |
| **Task** | `AW-7C-P1-ARCH` — **CLOSED / independently accepted through R1**; `AW-7C-P1-ARCH-R1` — **CLOSED / independently accepted** @ `fa5853ec009d015cb52c9de15dd7e283932a9b4d` |
| **Parent** | `AW-7C` — **CURRENT** — Scoped Adaptive Integration Execution |
| **Program baseline** | P1 blocked baseline `e055a5bdb3c120b90dad546dc33cc0219824ced7`; accepted R1 architecture anchor `fa5853ec009d015cb52c9de15dd7e283932a9b4d` (`development`) |
| **Source** | Scenario #24 GAP-03; roadmap §3.0.1 |
| **Status** | **CLOSED / independently accepted through R1 remediation** — design lock only; **no A2 production implementation** |
| **Production / tests / contracts in P1 / R1** | **0** |
| **Prerequisites** | AW-7C-P0-3B + AW-7C-P0-3B-PHYSQ **CLOSED / accepted** (egress substrate evidence) |
| **Next implementation** | `AW-7C-P2` + integrated P2 hardening — **READY FOR AUDIT**; `AW-7C-P3` — **READY FOR AUDIT** (reference strategy + replaceability; pending independent SHA audit) |
| **Program** | `AW-7C` — **CURRENT**; `AW-7C-P4` — **READY FOR AUDIT** |

**Scope:** lock reusable platform semantics for **A2 scoped adaptive integration**: from `SCOPED_ADAPTATION_CANDIDATE` through bounded adaptation, qualification, Governance/runtime admission, and **canonical Execution** — without a parallel runtime, AW-owned integration registry, or A1 bypass.

**Explicit non-closure:** this lock does **not** close global `FRZ-*` PASS, `FRZ-TEN-*` PASS, `TENANT-X`, `PROD-Q`, or parent `AW-7C` implementation/certification.

**UCA:** consumer only after public contract certification; UCA must **not** implement GAP-03.

---

## 2. Non-goals

- Production A2 service, executable adapter, provider rollout, or new runtime/registry
- CodeCraft A1 path reuse (`WorkerEphemeralCapabilityExecutionService` / `CodeCraftEphemeralCapabilityExecutionAdapter`) as A2 execution authority
- Second Execution Engine, direct ToolRuntime, direct Nexus import from AW production paths
- AW-owned Integration catalog/registry, provider switch, or global catalog mutation for A2
- AW-owned secret store (`WorkerSecretBroker`, `AWSecretStore`) or duplicate network policy (`A2HostAllowlist`, `WorkerNetworkPolicy`, `AdaptiveIntegrationFirewall`)
- Durable A3 promotion / `CONFIGURE_EXISTING` realization (separate INT-CONFIG-REAL-X path)
- Observability/Diagnostics minting permission or qualification truth
- Collapsing decision, artifact, qualification, Governance admission, and Execution into one boolean

---

## 3. Problem statement (closed-world gap)

**Verified on baseline `88e423109d7321e273a68fcc4be5e950dd29ffba`:**

| Capability | Present? | Owner / location |
| ---------- | -------- | ---------------- |
| A2 acquisition disposition | **YES** | `CapabilityAcquisitionDisposition.SCOPED_ADAPTATION_CANDIDATE`, `WorkerCapabilityCandidateKind.ADAPTIVE_INTEGRATION`, `WorkerAutonomyLevel.A2_SCOPED_ADAPTIVE` — `intergrax/contracts/autonomous_work/capability_acquisition.py`; AW-7A service emits decision only |
| A2 execution orchestration port/service | **NO** | No `ScopedAdaptive*` / `AdaptiveIntegration*Execution*` production surface |
| A1 ephemeral execution | **YES (separate)** | `WorkerEphemeralCapabilityExecutionService` — must not become A2 bypass |
| Canonical worker execution dispatch | **YES** | `WorkerExecutionDispatchService` → `RootExecutionLaunchPort` → `CanonicalExecutionIntakePort` |
| Scoped credentials | **YES** | `CredentialUseGrant`, `CredentialUseScope`, `ScopedCredentialBroker` — Integrations/credentials |
| Network egress + sandbox attestation | **YES** | `NetworkEgressHost` / `NetworkEgressAllowlist`; `SandboxSecurityCapable` / `SandboxSecurityCapabilities` |
| Integration adaptation strategy SPI | **NO** | Analog: `ExistingCapabilityConfigurationRealizationStrategy` (INT-CONFIG) — not adaptation |
| Capability qualification boundary | **YES** | `CapabilityQualificationProvider`, `CapabilityQualificationRequest`, `CapabilityQualificationResult` — UCA-4 contracts |

**Root architecture gap:** eligibility and prerequisites exist; **canonical typed A2 flow** (request → scope → strategy → artifact → qualification → admission → execution) is **designed here**, not implemented.

---

## 4. Canonical ownership matrix

| Concern | Semantic owner | Composition owner | Authority owner |
| ------- | -------------- | ----------------- | --------------- |
| `SCOPED_ADAPTATION_CANDIDATE` / AW-7A decision | Autonomous Work (acquisition) | AW-7A `WorkerCapabilityAcquisitionService` | Upstream policy + acquisition rules (no execution) |
| A2 orchestration (episode correlation, scope enforcement vs upstream decision) | **Autonomous Work** | Future `WorkerScopedAdaptiveIntegrationOrchestrationService` (P2) | None — orchestration only |
| Integration identity & domain adaptation semantics | **Integrations** | Integrations adaptation service (P2) | None |
| `ScopedIntegrationAdaptationScope` (adaptation envelope semantics) | **Integrations** (`intergrax/integrations/contracts/`) | Integrations validates at adaptation-port ingress; AW derives/supplies immutable instance | None |
| Adaptation strategy SPI (`ScopedIntegrationAdaptationStrategy`) | **Integrations contracts** | **Integrations** pure selection (`select_scoped_adaptation_strategy` pattern, mirror INT-CONFIG) | None |
| `CapabilityQualificationSubject` | **Capability Qualification** (`intergrax/contracts/capability_qualification/`) | Qualification coordinator — single provider-selection mechanism | None |
| Strategy/provider implementation | Integrations providers / extensions | Host wiring / plugin composition (Integrations) | None |
| Adaptation artifact immutability & fingerprint | Integrations contract + AW correlation refs | Strategy produces; AW stores correlation IDs only | None |
| Qualification truth | **Capability qualification** domain (`CapabilityQualificationProvider`) | Qualification coordinator (existing UCA-4 seam) | None — evidence only |
| Governance / runtime admission | **Runtime / Governance** | `RootExecutionAuthorityAdmissionPort`, `RuntimeExecutionPolicyAdmissionPort`, `WorkerExecutionAdmissionService` | Governance ALLOW only |
| Trusted execution lifecycle | **Execution** | `ExecutionRuntime` via `CanonicalExecutionIntakePort` | Runtime minted authority |
| Credential material | **Credential domain** | `ScopedCredentialBroker` under matching grant | Grant scope only |
| Network/isolation enforcement | **Sandbox / CodeCraft substrate** | Substrate + `SandboxSecurityCapable` attestation | Attested facts only |
| Integration Catalog | **Integrations** (existing catalog) | Catalog registry — **no AW registry** | Catalog read for identity; **no A2 global mutation** |
| Evidence / trace correlation | Observability consumers | AW links IDs; records do not authorize | **None** |

**Autonomous Work does NOT own:** integration implementation, provider selection logic inside strategies, secret storage, sandbox enforcement, execution lifecycle, authority minting, policy engine, qualification truth, observability truth.

**Integrations does NOT depend on AW concrete adaptation implementations** (no reverse dependency).

---

## 5. Architecture decision — adaptation strategy contract placement

**Question:** Is “how an existing integration is adapted” an Integrations semantic responsibility while AW only orchestrates when bounded adaptation is needed?

**Answer: YES** — consistent with INT-CONFIG-REAL-X (realization strategies owned by Integrations) and closed-world code (no AW adaptation SPI today).

**Preferred direction (locked):**

```text
AW orchestration (Autonomous Work)
  → consumes Integrations public adaptation port
  → Integrations-owned strategy SPI + composition
  → provider/domain strategy implementation
```

**Forbidden:**

- Integrations importing AW orchestration concrete types as authority
- AW registry of integration adapters or vendor branches in AW core
- AW selecting provider by string dispatch (`if provider == "x"`)

If implementation requires reverse layer dependency or AW-owned registry → **STOP — ARCHITECTURE DECISION REQUIRED**.

---

## 6. Before / after dependency graphs

### 6.1 Current path (baseline)

```text
WorkerCapabilityNeed
  → AW-7A discovery/acquisition
  → SCOPED_ADAPTATION_CANDIDATE (decision only)
  → [GAP: no canonical A2 execution orchestration]

Separate (must not merge):
  AW-7A EPHEMERAL_GENERATION_CANDIDATE
    → WorkerEphemeralCapabilityExecutionService (A1)
    → WorkerEphemeralCapabilityExecutionPort / CodeCraft adapter

Worker business execution (non-A2):
  → WorkerExecutionDispatchService
    → WorkerExecutionAdmissionService / budget
    → RootExecutionLaunchPort
    → CanonicalExecutionIntakePort
    → ExecutionRuntime (internal Nexus — not AW import)
```

### 6.2 Proposed A2 path (after P2–P4)

```text
SCOPED_ADAPTATION_CANDIDATE + upstream acquisition evidence
  → ScopedAdaptiveIntegrationExecutionRequest (AW contract)
  → ScopedIntegrationAdaptationScope (Integrations contract; immutable envelope ⊆ upstream authority)
  → ScopedIntegrationAdaptationPort.adapt (Integrations)
       → select exactly one ScopedIntegrationAdaptationStrategy
       → ScopedIntegrationAdaptationArtifact (not permission)
  → CapabilityQualificationSubject (projection from artifact)
  → CapabilityQualificationRequest/Result (Capability Qualification owner)
       → QUALIFIED subject-bound evidence only
  → Runtime/Governance admission (existing ports; scoped payload)
  → WorkerExecutionDispatchService or sanctioned RootExecutionLaunch
       → CanonicalExecutionIntakePort
       → ExecutionRuntime
  → CredentialUseEvidence + execution IDs + adaptation lineage (correlation)
```

**No edge:** artifact → ToolRuntime; AW → Nexus; A2 → A1 ephemeral service as execution authority.

---

## 7. Contract graph (names locked at semantic level; P2 implements)

### 7.1 AW orchestration input — `ScopedAdaptiveIntegrationExecutionRequest`

**Owner:** `intergrax/contracts/autonomous_work/` (P2).

**Carries (typed IDs / value objects only):**

- `WorkerInstanceId`, tenant id, `WorkerCapabilityNeed` correlation
- Recovery decision / episode id, selected `WorkerCapabilityCandidate` id + revision
- Integration identity ref (catalog-backed, not live client)
- Requested operations (typed enum/tuple — not free strings as authority)
- `adaptation_scope: ScopedIntegrationAdaptationScope` (Integrations-owned type; see §7.2)
- Upstream acquisition decision refs / `WorkerCapabilityAcquisitionDecision` snapshot
- Execution correlation (`RunId`, task refs as already used by dispatch)
- Authority **reference** compatible with existing execution admission (not raw ParentExecutionAuthority minting by AW)

**MUST NOT carry:** raw secrets, provider clients, sandbox handles, callables, unstructured bags used as contracts (forbidden patterns listed in §17).

### 7.2 Adaptation scope — `ScopedIntegrationAdaptationScope`

**Semantic owner:** **Integrations** only. **Future contract location:** `intergrax/integrations/contracts/`.

Autonomous Work does **not** own a second adaptation-scope contract. AW owns `ScopedAdaptiveIntegrationExecutionRequest` and constructs or supplies an immutable `ScopedIntegrationAdaptationScope` derived from upstream A2 decision/authority.

**Dependency direction (locked):**

```text
Autonomous Work → consumes Integrations public adaptation contracts
NOT: Integrations → imports AW concrete orchestration implementation
```

**Minimum fields (typed):**

- `tenant_id`
- Integration identity (`integration_category`, `provider_id`, resource/integration ref)
- Permitted operations (bounded set)
- `NetworkEgressAllowlist` (or explicit empty/deny) — **reuse canonical type**
- `credential_use_grant_ref` / grant id binding (reference only)
- Resource scope string (tenant-scoped)
- `expires_at` / lifetime bound
- Candidate id, configuration/adaptation revision constraints

**Responsibility split:**

| Domain | Responsibility |
| ------ | -------------- |
| **Autonomous Work** | Derive maximum permissible scope from upstream acquisition/recovery context; refuse request wider than upstream authority; pass immutable scope to Integrations; preserve tenant/candidate/recovery correlation |
| **Integrations** | Define `ScopedIntegrationAdaptationScope`; validate scope at adaptation-port ingress; ensure strategy output scope ≤ requested scope; reject strategy output widening; preserve integration identity and tenant continuity |
| **Execution** | `execution_scope ≤` qualified adaptation scope |
| **Credential domain** | `credential_use_scope ≤` adaptation scope |
| **Sandbox** | Effective egress ≤ adaptation scope |

No domain may silently broaden another domain's scope.

**Invariants:**

```text
adaptation_scope ⊆ upstream_capability_authority_scope
execution_scope ⊆ adaptation_scope
effective_network_scope = intersection(upstream_network, grant_target, artifact_declared_hosts)
effective_credential_scope = intersection(grant_scope, adaptation_scope) — never union widening
```

#### 7.2.1 Scope fingerprint (`scope_fingerprint`)

Deterministic semantic fingerprint of a `ScopedIntegrationAdaptationScope`. **Contributors (canonical ordered serialization; no raw secrets):** `tenant_id`; integration identity; permitted operations; resource scope; `NetworkEgressAllowlist` (canonical allowlist ordering); credential-grant binding/reference; `expires_at` / lifetime where semantically relevant; candidate/revision constraints.

Recorded on `CapabilityQualificationSubject` and used in qualification result/evidence binding.

#### 7.2.2 Artifact fingerprint (`artifact_fingerprint`)

**Distinct from** `scope_fingerprint`. `artifact_fingerprint` covers the immutable produced artifact/spec. `scope_fingerprint` covers the maximum approved adaptation envelope.

**Invariant:** artifact declares scope `S`; `artifact_fingerprint` binds the artifact to `scope_fingerprint(S)`. An artifact produced under `S1` cannot be re-qualified or reused as if produced under `S2`.

### 7.3 Integrations strategy SPI — `ScopedIntegrationAdaptationStrategy`

**Owner:** `intergrax/integrations/contracts/` (P2).

**Responsibilities:**

- `strategy_id: str` (unique in composition tuple)
- `supports(request, integration_target) -> bool`
- `adapt(...) -> ScopedIntegrationAdaptationArtifact`

**Forbidden responsibilities:** grant authority, execute, hidden ToolRuntime path, resolve secrets except via future explicit broker injection on Integrations side, mutate global catalog/provider state.

**Selection:** Integrations pure function/service — exactly one match; zero → `STRATEGY_UNAVAILABLE`; >1 → `STRATEGY_AMBIGUOUS`; duplicate `strategy_id` → fail closed at composition build.

### 7.4 Adaptation artifact — `ScopedIntegrationAdaptationArtifact`

**Owner:** Integrations contracts.

**Represents:** candidate realization spec **after** strategy success — **not** execution permission.

**Must include:** stable `artifact_fingerprint`, input candidate/integration correlation, typed operation/schema/protocol transformation description (typed structs / enums), required execution/sandbox profile **references**, evidence lineage refs, bounded scope copy ⊆ request scope.

**Must NOT grant:** network access, secret access, Execution authority.

### 7.5 Qualification — single mechanism, subject-oriented model

**Owner:** `intergrax/contracts/capability_qualification/` — `CapabilityQualificationProvider`, `CapabilityQualificationRequest`, `CapabilityQualificationResult`, `CapabilityQualificationEvidence`.

**Composition owner:** Capability Qualification domain only (existing UCA-4 coordinator). **Forbidden:** qualification provider registry in Integrations; `AWQualificationProviderRegistry`; separate A2 qualification engine.

#### 7.5.1 `CapabilityQualificationSubject` (canonical semantic subject)

Capability Qualification qualifies a canonical typed **subject**, not intrinsically a `CapabilityAcquisitionResult`.

| Concept | Owner |
| ------- | ----- |
| `CapabilityQualificationSubject` | **Capability Qualification** — identity/integrity envelope only; **no domain-specific adaptation semantics**; **no authority** |

**Required information (strongly typed fields / enums / value objects only):**

- `subject_kind` (enum)
- stable `subject_id`
- `subject_integrity_fingerprint`
- `tenant_id` when tenant-scoped (**mandatory** for A2 adaptation subjects)
- `scope_fingerprint` (see §7.2.1)
- typed `source_reference` / domain reference
- lineage/correlation references sufficient to prove the subject qualified is the subject later consumed (artifact id, integration identity ref, recovery/acquisition lineage ids as applicable)

**Forbidden at this boundary:** `dict[str, Any]`, `Mapping[str, Any]`, generic `object`, untyped metadata bags.

#### 7.5.2 Domain artifact vs qualification subject

| Type | Role |
| ---- | ---- |
| `ScopedIntegrationAdaptationArtifact` | Integrations-owned domain artifact |
| `CapabilityQualificationSubject` | CQ-owned immutable identity/integrity **projection** — does **not** replace the artifact |

**Deterministic projections (locked):**

```text
ScopedIntegrationAdaptationArtifact
  → project_adaptation_qualification_subject()
  → CapabilityQualificationSubject

CapabilityAcquisitionResult (outcome SUCCEEDED only — existing acquisition path)
  → project_acquisition_qualification_subject()
  → CapabilityQualificationSubject
```

Projection for A2 binds at minimum: artifact identity; `artifact_fingerprint`; tenant; integration identity/reference; `scope_fingerprint`; strategy identity; relevant lineage/correlation.

Qualification must be unable to qualify artifact A and later present evidence for artifact B.

**Explicitly forbidden:**

- Fabricating `CapabilityAcquisitionResult(outcome=SUCCEEDED)` for an A2 adaptation artifact
- `qualified=True` (or equivalent) on `ScopedIntegrationAdaptationArtifact`
- `A2QualificationEngine`, `ScopedAdaptationQualificationEngine`, or any second permanent qualification mechanism parallel to UCA-4

#### 7.5.3 `CapabilityQualificationRequest` — V1 legacy vs canonical target

**Baseline V1 (acquisition-specific legacy shape):** `CapabilityQualificationRequest` carries `acquisition_request_id`, `gap_id`, `strategy_id`, and `acquisition_result: CapabilityAcquisitionResult` with `requires acquisition_result.outcome == SUCCEEDED`. The acquisition result is the **legacy semantic subject** — adequate for acquisition-only handoff, **not** for A2 artifacts.

**Canonical target shape (locked for P2 contract evolution):** request qualifies `subject: CapabilityQualificationSubject`. Acquisition-specific ids may remain as **lineage** fields during controlled migration but must **not** remain the universal semantic authority defining what is qualified.

**Single-mechanism migration (locked):**

```text
V1 acquisition-specific request
  → deterministic subject projection (acquisition path)
  → canonical qualification path (same provider selection, same lifecycle policy)

A2 adaptation artifact
  → deterministic subject projection (adaptation path)
  → same canonical qualification path
```

**Forbidden:** permanent fork where providers select unrelated mechanisms; `if request.is_a2: new_engine else: old_engine`; two provider registries; two lifecycle policies; legacy fallback provider path when projection fails (F27).

P2 **implements** contracts and projection functions per this lock; P2 does **not** invent scope ownership, subject model, request semantic authority, result/evidence continuity, or migration direction.

#### 7.5.4 Result and evidence continuity (target semantics)

Target `CapabilityQualificationResult` and `CapabilityQualificationEvidence` bind:

- `qualification_request_id`
- subject identity + `subject_integrity_fingerprint` (and `subject_kind`)
- `tenant_id` where applicable
- `scope_fingerprint`
- `provider_id`
- qualification outcome
- evidence integrity chain

Acquisition identifiers may be retained as **lineage** for acquisition subjects; they are **not** mandatory universal identity for A2.

A2 evidence is **unusable** if any differ: tenant; artifact id; `artifact_fingerprint`; integration identity; `scope_fingerprint`; strategy/adaptation revision where applicable.

`CapabilityQualificationOutcome.QUALIFIED` ≠ Governance ALLOW ≠ Execution admission ≠ Execution success. Subject, provider, and evidence contain **no** authority and must not mint `ParentExecutionAuthority`, credential scope, network scope, or integration provider authority.

#### 7.5.5 Integrity chain (fail closed)

```text
request.subject
  == provider-evaluated subject
  == result subject identity/fingerprint
  == evidence subject identity/fingerprint
  == artifact identity bound for subsequent A2 orchestration
```

Stale subject fingerprint, missing subject, subject-kind mismatch, tenant mismatch, scope-fingerprint mismatch → fail closed.

#### 7.5.6 Semantic distinction (mandatory)

| State | Meaning |
| ----- | ------- |
| Artifact exists | Strategy returned `ScopedIntegrationAdaptationArtifact` |
| Artifact qualified | `CapabilityQualificationOutcome.QUALIFIED` with integrity-valid evidence bound to `CapabilityQualificationSubject` |
| Artifact authorized | Governance/runtime admission ALLOW for concrete execution |
| Executed | `CanonicalExecutionIntakePort` completed successfully |

### 7.6 Execution handoff — `ScopedAdaptiveIntegrationExecutionHandoff` (conceptual)

**Owner:** AW orchestration composes; Execution owns runtime.

**Path (locked):**

1. Qualified artifact + admission evidence + narrowed scope snapshot
2. `WorkerExecutionDispatchRequest` / `RootExecutionLaunchRequest` payload prepared by AW (typed execution intent — mirror existing dispatch patterns)
3. `RootExecutionLaunchPort.launch` → `CanonicalExecutionIntakePort.invoke`
4. `ExecutionRuntime` — sole side-effect engine

**Forbidden:** AW calling ToolRuntime, provider HTTP clients, or sandbox execute directly for business outcome.

### 7.7 Orchestration ports (P2 sketch)

| Contract | Owner | Consumer |
| -------- | ----- | -------- |
| `ScopedIntegrationAdaptationPort` | Integrations | AW orchestration |
| `WorkerScopedAdaptiveIntegrationOrchestrationPort` | AW | Recovery/worker runtime composition |
| `ScopedAdaptiveIntegrationOrchestrationOutcome` | AW | Callers (typed enum + reason codes) |

---

## 8. Semantic state distinctions (no collapse)

1. **SCOPED_ADAPTATION_CANDIDATE** — AW-7A acquisition/classification only  
2. **Adaptation request** — bounded proposal to produce artifact  
3. **Adaptation artifact** — strategy output spec  
4. **Qualification result** — evidence that rules satisfied  
5. **Governance/runtime admission** — permission for this execution attempt  
6. **Canonical Execution** — runtime side effects  

Forbidden: `candidate → execute`; `artifact → permission`; `qualification → permission`; Governance ALLOW executed outside Execution; absence of DENY treated as ALLOW.

---

## 9. Lifecycle model

Lifecycle values may be **contract outcomes / evidence statuses** without mandatory durable AW state machine (Execution/evidence may own durability).

**Happy path:**

```text
REQUESTED
  → STRATEGY_SELECTED
  → ARTIFACT_PRODUCED
  → QUALIFICATION_PENDING
  → QUALIFIED
  → EXECUTION_ADMITTED
  → EXECUTED
```

**Failure exits (typed reason codes — `ScopedAdaptiveIntegrationFailureReason` P2):**

`REJECTED`, `STRATEGY_UNAVAILABLE`, `STRATEGY_AMBIGUOUS`, `ARTIFACT_INVALID`, `QUALIFICATION_FAILED`, `AUTHORITY_DENIED`, `EGRESS_UNAVAILABLE`, `CREDENTIAL_SCOPE_DENIED`, `EXECUTION_DENIED`, `EXECUTION_FAILED`, plus matrix §10 codes.

---

## 10. Failure-mode matrix (F1–F30)

| ID | Condition | Resolution |
| -- | --------- | ---------- |
| F1 | No strategy supports request | Fail closed; `STRATEGY_UNAVAILABLE` |
| F2 | >1 equally valid strategy | Fail closed; `STRATEGY_AMBIGUOUS` — no first-wins |
| F3 | Artifact scope exceeds request | Reject; `ARTIFACT_INVALID` |
| F4 | Artifact host ∉ allowed allowlist / grant intersection | Reject before execution |
| F5 | Credential need outside `CredentialUseGrant` | Reject; `CREDENTIAL_SCOPE_DENIED` |
| F6 | Grant expired | Reject; broker raises / orchestration maps to denied |
| F7 | Tenant mismatch anywhere in chain | Reject; `TENANT_MISMATCH` |
| F8 | Integration identity mismatch | Reject; `IDENTITY_MISMATCH` |
| F9 | Candidate id/version mismatch | Reject |
| F10 | Qualification coordinator unavailable | No execution |
| F11 | Qualification negative | No execution |
| F12 | Governance admission unavailable/denied | No execution |
| F13 | Canonical Execution unavailable | Fail; **no** direct provider fallback |
| F14 | Sandbox attestation missing / allowlist not attested | Fail closed (`SandboxSecurityCapabilities` insufficient) |
| F15 | Provider/strategy unavailable | Fail closed |
| F16 | Strategy timeout/OSError/system failure | Typed failure; no alternate authority path |
| F17 | Partial artifact then failure | No reachable executable authority from partial output |
| F18 | Retry | Must not widen scope or silently pick broader strategy |
| F19 | Stale artifact/evidence vs request fingerprint | Reject |
| F20 | Duplicate invocation | Idempotency via deterministic request/artifact ids + execution correlation; duplicate qualified handoff must not double-mint authority (P4) |
| F21 | Cleanup failure | Substrate/provider that created resource owns cleanup; AW must not report success if physical cleanup failed |
| F22 | Qualification subject missing | Fail closed |
| F23 | Subject kind unsupported | Fail closed |
| F24 | Artifact fingerprint mismatch (subject vs artifact / evidence) | Fail closed |
| F25 | Scope fingerprint mismatch (subject vs scope / evidence / artifact binding) | Fail closed |
| F26 | Tenant mismatch across subject / artifact / qualification evidence | Fail closed |
| F27 | Legacy acquisition projection cannot produce valid canonical subject | Fail closed; no fallback legacy-only provider path |
| F28 | Qualification provider returns evidence for different subject than requested | Contract error; fail closed |
| F29 | Stale subject or artifact revision vs current fingerprint | Reject |
| F30 | Duplicate qualification request with conflicting subject identity/fingerprint | Reject deterministically |

---

## 11. Authority propagation

| Layer | What is carried | Widening allowed? |
| ----- | --------------- | ----------------- |
| Upstream acquisition / recovery authority | Max envelope for A2 candidacy | N/A |
| `ScopedIntegrationAdaptationScope` | Adaptation envelope | **No** — ⊆ upstream |
| `CredentialUseGrant` + scope validation | Secret use targets | **No** — intersection with adaptation/network |
| `NetworkEgressAllowlist` | Egress hosts | **No** — ⊆ upstream approved + attested |
| Execution dispatch payload | Runtime operation scope | **No** — ⊆ qualified artifact + admission |

AW must not mint `ParentExecutionAuthority` or trusted runtime roots.

---

## 12. Tenant propagation and isolation audit

**Verdict:** **PASS AT DESIGN INVARIANT LEVEL** — tenant is mandatory across A2; platform-wide **FRZ-TEN PASS is not claimed**.

**Invariant:**

```text
tenant_request == tenant_candidate == tenant_integration == tenant_credential_grant
  == tenant_qualification_evidence == tenant_execution
tenant_child_scope ⊆ tenant_parent_scope
```

Tenant A material must never authorize tenant B execution.

### Roadmap tenant questions (§1.2 items 1–16) — design answers

| # | Question | A2 design answer |
| - | -------- | ---------------- |
| 1 | Carry tenant identity? | **Yes** — required on request, scope, artifact, grant ref, qualification, dispatch |
| 2 | Where introduced? | Worker/recovery context at orchestration ingress |
| 3 | Who owns? | AW carries correlation; Integrations validates on adaptation port; Execution on dispatch |
| 4 | Propagated through boundaries? | **Yes** — explicit fields each hop; validated fail-closed |
| 5 | Child widen tenant? | **No** — strategy output continuity checks (mirror INT-CONFIG `_verify_strategy_output_continuity`) |
| 6 | Tenant disappear? | **No** — missing tenant fails closed |
| 7 | Missing → global/default? | **No** |
| 8 | State/cache scoped? | A2 default: no cross-tenant durable adaptation registry in AW |
| 9 | Provider/config scoped? | Integration target resolved under request tenant |
| 10 | Credentials scoped? | Grant must match tenant + integration + targets |
| 11 | Evidence preserves tenant? | Qualification evidence carries tenant; no cross-tenant truth |
| 12 | Retry/resume preserve tenant? | Episode correlation must re-validate same tenant |
| 13 | Recovery wrong tenant? | Reject |
| 14 | Plugins rewrite tenant? | Forbidden; mismatch → reject |
| 15 | Cross-tenant explicit? | Out of A2 scope unless future governed contract — not implicit |
| 16 | Adversarial A→B tested? | **Planned** in AW-7C-CERT (not executed in P1) |

**Adversarial test plan (CERT):** A candidate + B execution; A grant + B request; A qualification + B dispatch; missing tenant; strategy output tenant rewrite; host/credential widening.

---

## 13. Credential model

- Contracts carry **grant references / grant ids** only.
- Material resolution **only** through `ScopedCredentialBroker.resolve(..., grant=CredentialUseGrant)` with `assert_grant_matches_scope` and network intersection in `integrations/credentials/scope_validation.py`.
- Target host must satisfy **both** `NetworkEgressAllowlist` and grant target scope — effective scope = **intersection**, never union.
- Forbidden: raw secrets on AW public contracts; AW secret broker.

---

## 14. Egress model

Reuse **`NetworkEgressHost`**, **`NetworkEgressAllowlist`**, **`SandboxSecurityConfigurable`**, **`SandboxSecurityCapable`**, **`SandboxSecurityCapabilities`** — no duplicate A2 firewall types.

Execution requires substrate attestation matching declared allowlist (`network_egress_allowlist_enforced`, `enforced_network_hosts`). Missing attestation → fail closed (F14).

A2 network scope ⊆ upstream approved scope ⊆ attested enforcement.

---

## 15. Qualification boundary

**Owner:** Capability Qualification domain (`CapabilityQualificationProvider`); **composition owner** for provider selection — exactly one mechanism (see §7.5).

Integrations/AW **submit** qualification requests carrying `CapabilityQualificationSubject` (directly or via deterministic projection from artifact or successful acquisition result); provider **evaluates** subject facts; Governance **admits**; Execution **runs**.

Flow for A2:

```text
ScopedIntegrationAdaptationArtifact
  → project_adaptation_qualification_subject()
  → CapabilityQualificationRequest (canonical subject-oriented shape)
  → CapabilityQualificationProvider
  → CapabilityQualificationResult / Evidence
```

If qualification provider unavailable → orchestration stops at F10 (no execution).

---

## 16. CodeCraft / A1 boundary

CodeCraft may participate in **future** artifact synthesis as a **capability**, not as A2 execution authority.

Any synthesized output still flows: scope → qualification → Governance → `CanonicalExecutionIntakePort`.

**Explicit:** do not route A2 through `WorkerEphemeralCapabilityExecutionService`.

---

## 17. Integration Catalog boundary

A2 = **temporary scoped adapted use**. Default: **no** durable global integration registration.

Durable catalog/provider mutation → **A3 / INT-CONFIG / control-plane mutation** paths — not broadened A2.

---

## 18. Strong typing rules

Public semantic boundaries **must use** frozen dataclasses, typed Protocols, enums, existing typed IDs.

**Explicitly forbidden at boundaries (including P2 intent):**

- Untyped `object` as contract carrier
- `dict[str, Any]` / `Mapping[str, Any]` as pseudo-contract
- Reflection (`getattr`, `hasattr`) for semantic dispatch
- String-based strategy/provider selection in AW core
- Provider client objects or `Callable` as adapter contract
- `# type: ignore` / cast as design workaround

Document mentions of the above are **normative prohibitions**, not API shapes.

---

## 19. Pluginability / composition

| Element | Lock |
| ------- | ---- |
| Strategy SPI | `ScopedIntegrationAdaptationStrategy` in Integrations |
| Composition owner | Integrations adaptation service (strategy tuple injection at host) |
| AW core vendor branches | **Forbidden** |
| Duplicate strategy id | Fail closed at startup/composition |
| Ambiguous match | Fail closed |
| Global AW registry | **Forbidden** — reuse Integrations composition mechanisms; if insufficient, gap documented in P2 (do not invent in P1) |

Structural replaceability: alternate strategy implementation behind SPI without AW code changes.

---

## 20. Resource / cleanup ownership

| Phase | Owner |
| ----- | ----- |
| Request/candidate correlation | AW |
| Temporary strategy-internal resources | Creating strategy/provider/substrate |
| Immutable artifact | Integrations contract value; AW holds refs |
| Qualification evidence | Qualification domain |
| Execution lifecycle | Execution runtime |
| Sandbox/session | Substrate provider |

AW orchestration **does not** become physical resource owner because it initiated adaptation. Cleanup failure (F21) reported by owning domain.

---

## 21. Evidence / traceability lineage

Correlate across (typed ids):

`WorkerCapabilityNeed` → `WorkerCapabilityCandidate` → acquisition decision ref → `ScopedAdaptiveIntegrationExecutionRequest` → strategy/artifact ids → `CapabilityQualificationEvidence` → `CredentialUseEvidence` → `ExecutionId` / `RunId` / dispatch result.

Evidence **records truth only** — does not authorize, widen scope, or substitute Governance.

Post-effect evidence cannot retroactively justify pre-effect execution.

---

## 22. Forbidden bypasses (summary)

| Bypass | Status |
| ------ | ------ |
| Second Execution Engine | **Forbidden** |
| Direct ToolRuntime from AW | **Forbidden** |
| Direct Nexus import in AW production | **Forbidden** (existing gate) |
| A1 ephemeral service as A2 runtime | **Forbidden** |
| AW Integration registry | **Forbidden** |
| AW secret broker | **Forbidden** |
| Duplicate network policy model | **Forbidden** |
| Hidden qualification boolean on artifact | **Forbidden** |

---

## 23. Closed-world inventory (≤15 production files)

| # | File | Role |
| - | ---- | ---- |
| 1 | `intergrax/contracts/autonomous_work/capability_acquisition.py` | A2 disposition + candidate kinds |
| 2 | `intergrax/autonomous_work/capability_acquisition_service.py` | Emits `SCOPED_ADAPTATION_CANDIDATE` |
| 3 | `intergrax/autonomous_work/capability_acquisition_ports.py` | Discovery ports |
| 4 | `intergrax/autonomous_work/ephemeral_capability_execution.py` | A1 only — anti-pattern for A2 |
| 5 | `intergrax/autonomous_work/worker_execution_dispatch.py` | Canonical dispatch orchestration |
| 6 | `intergrax/contracts/autonomous_work/execution_dispatch.py` | Dispatch contracts |
| 7 | `intergrax/contracts/execution_intake.py` | `CanonicalExecutionIntakePort` |
| 8 | `intergrax/integrations/contracts/credential.py` | Grant/scope types |
| 9 | `intergrax/integrations/credentials/broker.py` | `ScopedCredentialBroker` |
| 10 | `intergrax/contracts/sandbox_network_egress.py` | Allowlist types |
| 11 | `intergrax/runtime/sandbox/contracts.py` | `SandboxSecurityCapabilities` |
| 12 | `intergrax/contracts/capability_qualification/provider.py` | Qualification SPI |
| 13 | `intergrax/contracts/capability_qualification/qualification_result.py` | Qualification outcomes |
| 14 | `intergrax/integrations/contracts/existing_capability_configuration.py` | Precedent for Integrations strategy SPI |
| 15 | `intergrax/integrations/existing_capability_configuration_service.py` | Precedent for strategy composition |

**Semantic role mapping (search terms):**

| Symbol | Role |
| ------ | ---- |
| `SCOPED_ADAPTATION_CANDIDATE` | AW-7A decision output |
| `ADAPTIVE_INTEGRATION` | Candidate kind |
| `A2_SCOPED_ADAPTIVE` | Autonomy level gate |
| `WorkerEphemeralCapabilityExecutionService` | A1 execution — not A2 |
| `CanonicalExecutionIntakePort` | Execution handoff sink |
| `ScopedCredentialBroker` | Secret material resolution |
| `NetworkEgressAllowlist` | Egress scope type |
| `SandboxSecurityCapabilities` | Attestation evidence |

---

## 24. Proposed implementation children

| ID | Scope |
| -- | ----- |
| **AW-7C-P2** | Typed AW orchestration request; Integrations `ScopedIntegrationAdaptationScope` + `ScopedIntegrationAdaptationStrategy` SPI + adaptation service; CQ `CapabilityQualificationSubject` + subject-oriented request/result/evidence evolution and V1→subject migration seam; deterministic acquisition/adaptation projections; scope/artifact fingerprints; no provider/sandbox/execution side effects |
| **AW-7C-P3** | One reference adaptation strategy; structural replaceability; tenant continuity; scope narrowing proofs |
| **AW-7C-P4** | Qualification coordinator wiring using canonical subject path; Governance/runtime admission; canonical Execution composition; broker + egress attestation; evidence correlation |
| **AW-7C-CERT** | Adversarial certification: authority non-amplification, tenant A→B, grant/expiry mismatch, host widening, ambiguity, stale qualification, bypass attempts, attestation gaps, provider failures, architecture regression gates |

---

## 25. FRZ evidence mapping (future — no PASS in P1)

| Family | Applicability |
| ------ | ------------- |
| FRZ-GOV-* | Governance admission on A2 handoff |
| FRZ-EXE-* | Canonical Execution path only |
| FRZ-CTR-* | Contract graph P2+ |
| FRZ-PLG-* / FRZ-RPL-* | Strategy SPI replaceability |
| FRZ-TEN-* | Tenant invariants + CERT adversarial proofs |
| FRZ-TYP-* / FRZ-TRC-* | Strong typing + lineage |
| FRZ-SEC-05/07 | Sandbox egress attestation consumption |
| FRZ-REG-02/03/08/09 | Architecture gates + qualification tests |

**new global FRZ PASS = 0; new FRZ-TEN PASS = 0**

---

## 26. STOP conditions

Stop and escalate **ARCHITECTURE DECISION REQUIRED** if implementation needs:

- Second Execution Engine or direct ToolRuntime from AW
- AW Integration registry or secret broker
- Duplicate network policy model
- Canonical Execution cannot express scoped work
- Widening `ParentExecutionAuthority`
- Tenant cannot traverse boundaries with strong types
- Integrations↔AW ownership conflict or reverse dependency
- Qualification owner unavailable without safe reuse
- Weak dict/Any contracts as only representation
- Change to frozen owner authority from prior accepted stages

P1-ARCH-R1 encountered **none** of the above.

---

## 27. Governance ≠ Execution (preserved)

Proposal (adaptation request) ≠ artifact ≠ qualification evidence ≠ Governance ALLOW ≠ Execution completion. AW orchestrates; Governance admits; Execution runs.

---

## 28. Ownership matrix (R1 closure — exactly-one semantic owner)

| Concern | Semantic owner |
| ------- | -------------- |
| A2 orchestration request semantics (`ScopedAdaptiveIntegrationExecutionRequest`) | **Autonomous Work** |
| `ScopedIntegrationAdaptationScope` | **Integrations** |
| `ScopedIntegrationAdaptationStrategy` | **Integrations** |
| `ScopedIntegrationAdaptationArtifact` | **Integrations** |
| Adaptation strategy composition | **Integrations** |
| `CapabilityQualificationSubject` | **Capability Qualification** |
| Qualification provider selection / composition | **Capability Qualification** |
| Governance admission | **Runtime / Governance** |
| Execution lifecycle | **Execution** |
| Credential material / use enforcement | **Credential domain** |
| Network / isolation enforcement | **Sandbox** |
| Evidence recording | **Evidence / observability consumers only** (no authority) |

No row uses shared, joint, or dual semantic ownership.

---

## 29. Dependency graph (R1 closure)

```text
AW
  → Integrations public adaptation contracts (ScopedIntegrationAdaptationScope, port, strategy SPI)
      → strategy implementations (Integrations providers / extensions)

AW
  → Capability Qualification public contracts (subject, request, provider)

Integrations adaptation artifact
  → deterministic qualification-subject projection
  → Capability Qualification

AW
  → canonical Governance / Execution boundary (existing ports)
```

**Forbidden reverse dependencies:**

- Integrations core → AW concrete orchestration implementation
- Capability Qualification core → AW concrete implementation
- Capability Qualification core → concrete Integration provider implementation
- Execution → AW-specific provider implementation

---

*End of AW-7C-P1-ARCH / P1-ARCH-R1 architecture lock.*

---

## AW-7C-P2 implementation record (READY FOR AUDIT)

| Item | Detail |
| ---- | ------ |
| **Baseline** | `9b89941ff695c7a01513e71d4e03fa7232883e98` |
| **Status** | READY FOR AUDIT — not CLOSED |
| **CQ** | `CapabilityQualificationSubject`, acquisition/adaptation projections, subject-oriented request/result/evidence/integrity/audit; `build_acquisition_qualification_request`; single `CapabilityQualificationService` |
| **Integrations** | `scoped_integration_adaptation.py`, `ScopedIntegrationAdaptationService`, scope/artifact fingerprints, strategy SPI |
| **AW** | `scoped_adaptive_integration.py` contracts + `WorkerScopedAdaptiveIntegrationOrchestrationService` → `QUALIFICATION_PENDING` |
| **Tests** | `test_aw_7c_p2_qualification_subject.py`, `test_scoped_integration_adaptation_service.py`, `test_scoped_adaptive_integration_service.py`, `test_aw_7c_p2_architecture_gates.py` |
| **Deferred** | P4 `qualify()` + Governance/Execution; CERT adversarial tenant global close |

## AW-7C-P2 carry-over hardening + AW-7C-P3 (READY FOR AUDIT)

| Item | Detail |
| ---- | ------ |
| **P2 baseline** | `d5e0b4b7dcfc0bd82d746f491c405cc73f8d73de` |
| **Status** | **READY FOR AUDIT** — not CLOSED (independent GitHub SHA audit required) |
| **Port ownership** | `WorkerScopedAdaptiveIntegrationOrchestrationPort.prepare(...)` (AW) ≠ `ScopedIntegrationAdaptationPort.adapt(...)` (Integrations); orchestration service consumes Integrations port only |
| **Target truth** | `ScopedIntegrationAdaptationTargetSource` + `SourceBackedScopedIntegrationAdaptationTargetResolver`; reference catalog `reference_scoped_integration_adaptation_target_source.py`; request-echo resolver removed in P4 |
| **Identity continuity** | Mandatory equality across request / scope / resolved target / artifact / artifact.scope (tenant, category, provider, resource_scope, candidate id/revision) |
| **Revision** | Exact `candidate_revision` continuity; **no** lexical `min_candidate_revision` / string ordering |
| **Operations** | `ScopedIntegrationAdaptationOperationId` extensible value object (no closed platform enum at SPI boundary) |
| **Reference strategy** | `intergrax/integrations/qualification/reference_scoped_integration_adaptation.py` — explicit DI only; **not** production default |
| **Replaceability proof** | Reference strategy A + alternate test strategy B; 0 → `STRATEGY_UNAVAILABLE`; >1 → `STRATEGY_AMBIGUOUS`; duplicate `strategy_id` → fail closed |
| **CQ legacy tests** | All direct `CapabilityQualificationRequest(` constructors migrated to `build_acquisition_qualification_request` / `build_subject_qualification_request` |
| **Tests (targeted)** | `test_scoped_integration_adaptation_service.py`, `test_scoped_adaptive_integration_service.py`, `test_aw_7c_p3_scoped_adaptive_integration.py`, `test_aw_7c_p3_architecture_gates.py`, CQ suites + migrated UCA consumers |
| **Remaining** | Independent SHA audit; CERT adversarial global close |

## AW-7C-P4 (READY FOR AUDIT)

| Item | Detail |
| ---- | ------ |
| **Baseline** | `7245bb1d6f2ce6b340cea5df43324672b4765974` |
| **Status** | **READY FOR AUDIT** — not CLOSED |
| **P3 carry-over** | Independent `ScopedIntegrationAdaptationTargetSource`; artifact ↔ resolved target continuity in adaptation service |
| **AW** | `WorkerScopedAdaptiveIntegrationExecutionCoordinator`, `scoped_adaptive_integration_execution.py` contracts (`ScopedAdaptiveIntegrationExecutionHandoff`, typed outcomes) |
| **CQ** | Revalidation before `CapabilityQualificationService.qualify()`; only `QUALIFIED` + lifecycle `ACCEPT` continues |
| **Governance / Execution** | `WorkerExecutionDispatchService` → `RootExecutionLaunchPort` → `CanonicalExecutionIntakePort` (no AW authority minting) |
| **Credential / Sandbox** | Execution-bound reference path: `ScopedCredentialBroker` after active `ExecutionId`; `validate_qualified_allowlist_attestation` on `SandboxSecurityCapabilities` |
| **Tests** | `test_aw_7c_p4_scoped_adaptive_integration_execution.py`, `test_aw_7c_p4_architecture_gates.py`, `test_aw_7c_p4_sandbox_attestation.py`, target-truth cases in `test_scoped_integration_adaptation_service.py` |
| **Next** | `AW-7C-CERT` — adversarial certification / global FRZ-TEN close |
| **P4 exact-SHA audit blockers (resolved in CERT)** | (A) `CapabilityQualificationDecision` bound on `ScopedAdaptiveIntegrationExecutionHandoff.accepted_qualification` + `validate_execution_bound_qualification_proof` at execution delegate; (B) `validate_handoff_credential_grant_identity` before `ScopedCredentialBroker.resolve_scoped`; (C) explicit `requested_operation`; (D) typed `ScopedAdaptiveIntegrationExecutionRuntimeEnvelope` (`CREDENTIAL_DENIED` ≠ `SANDBOX_SECURITY_UNSATISFIED`); (E) strong `ScopedIntegrationAdaptationArtifact` on operation port; (F) removed coordinator `_seen_idempotency_keys` — `execution_idempotency_key` is correlation intent only |

## AW-7C-CERT (READY FOR AUDIT)

| Item | Detail |
| ---- | ------ |
| **Baseline** | `6fda62ca792255e482895a574250af547cb18cba` |
| **Status** | **READY FOR AUDIT** — not CLOSED |
| **Integrated E2E** | `WorkerScopedAdaptiveIntegrationExecutionCoordinator` → CQ → `WorkerExecutionDispatchService` → root Governance → `ScopedAdaptiveIntegrationReferenceExecutionIntake` → execution-bound delegate → sandbox attestation → broker → adapted operation → `ScopedAdaptiveIntegrationExecutionRuntimeEnvelope` |
| **Idempotency** | No AW-local duplicate truth; no durable exactly-once claim; replay uses new canonical execution identity unless a future canonical execution owner supplies idempotency |
| **Tests** | `test_aw_7c_cert_scoped_adaptive_integration_execution.py` + P4/CQ/credential/sandbox targeted suites |
| **Tenant** | Local AW-7C chain adversarial cases in CERT tests; global `FRZ-TEN` PASS unchanged without checklist owner |
| **Remaining** | Independent GitHub SHA audit; roadmap/checklist global closure |

## AW-7C-CLOSURE (READY FOR AUDIT)

| Item | Detail |
| ---- | ------ |
| **Parent baseline** | `6971095e2db558459e5c7f90cdc212149bb12186` (CERT) → closure candidate on `development` after cohesive commit |
| **Status** | **READY FOR AUDIT** — not CLOSED |
| **CERT audit blockers remediated** | (A) removed alternate intake identity minting — `ScopedAdaptiveIntegrationExecutionRuntimeDelegate` inside `ExecutionRuntime` via `CanonicalExecutionRuntimeAdapter`; (B) `ScopedAdaptedIntegrationOperationPort.execute(..., requested_operation=...)` + `executed_operation` evidence; (C) `ExecutionBoundCredentialGrantProvider` replaces `Callable` grant seam; (D) `SandboxSecurityCapable.security_capabilities()` from `ReferenceScopedAdaptiveIntegrationSandboxSession` — no naked construction-time capability truth |
| **Canonical E2E** | `WorkerScopedAdaptiveIntegrationExecutionCoordinator` → CQ → `WorkerExecutionDispatchService` → `DefaultRootExecutionLauncher` → Governance → `CanonicalExecutionRuntimeAdapter` → `ExecutionRuntime` → AW-7C delegate → sandbox session → grant provider → `ScopedCredentialBroker` → operation port → envelope |
| **Composition** | `build_scoped_adaptive_integration_canonical_execution_intake` — not a second `CanonicalExecutionIntakePort` owner |
| **Tests** | `test_aw_7c_closure_scoped_adaptive_integration_execution.py`, `test_aw_7c_closure_architecture_gates.py`, CERT/P4 suites retained |
| **P0-PHYSQ** | Physical substrate evidence unchanged; runtime binding claim is separate (session attestation before operation) |
| **Next program stage** | Independent parent-closure SHA audit; **EBH-3** **NOT ENTERED** |
| **Enterprise blocker (post-closure audit)** | Sanctioned physical effect path + credential authority — **AW-7C-CLOSURE-R1-ARCH** (rejected @ `618164a5…`) → **AW-7C-CLOSURE-R1-ARCH-R1** (preparer/executor split accepted; credential ordering rejected @ `88d61eb5…`) → **AW-7C-CLOSURE-R1-ARCH-R1-R1** (late-resolution ordering — **READY FOR AUDIT**) |
| **Parent status** | **CURRENT / NOT CLOSED** — pending R1-ARCH-R1-R1 audit + R1 runtime implementation |

---

## AW-7C-CLOSURE-R1-ARCH — Execution-bound adapted operation security contract lock

| Field | Value |
| ----- | ----- |
| **Task** | `AW-7C-CLOSURE-R1-ARCH` |
| **Parent** | `AW-7C` — **CURRENT / NOT CLOSED** |
| **Program baseline** | `8235f84749b5d0038b04d39bec4c9d479a7f93ac` (`development`) |
| **Status** | **AUDIT REJECTED** @ `618164a5c666e9854441890e6233f605ece8a9ee` — blockers A/B; **authoritative remediation:** **AW-7C-CLOSURE-R1-ARCH-R1** below |
| **Blocker addressed (intent)** | Security resources are verified upstream, but `ScopedAdaptedIntegrationOperationPort` can still perform the meaningful side effect outside those resources |
| **Supersession** | R1-ARCH **after graph**, **single-use credential**, and **“plugin cannot bypass via context”** claims are **historical / rejected** — do not implement without R1-ARCH-R1 |
| **New authority introduced** | **NO** |
| **Next mandatory program stage after parent closes** | `EBH-3` — **NOT ENTERED** until `AW-7C` closes |

**Scope:** lock the single Integrations-owned, execution-bound **operation execution context** that composes canonical `ExecutionId`, tenant, qualified requested operation, attested sandbox session resource, and broker-authorized credential-use resource — without a second Execution Engine, AW-local broker/sandbox, or ToolRuntime path.

### R1-ARCH — Root cause (precise)

On closure baseline `8235f84749b5d0038b04d39bec4c9d479a7f93ac`, `execute_reference_scoped_adaptive_integration` correctly sequences:

```text
validate qualification proof
→ SandboxSecurityCapable.security_capabilities() + allowlist attestation
→ ExecutionBoundCredentialGrantProvider.resolve_grant(...)
→ ScopedCredentialBroker.resolve_scoped(...)  # yields ScopedCredentialResolutionResult
→ del resolved  # material discarded before operation
→ ScopedAdaptedIntegrationOperationPort.execute(artifact, requested_operation, execution_id, tenant_id)
```

The operation seam receives **only** correlation identity and artifact facts. It does **not** receive:

- the admitting `SandboxSecurityCapable` session object or any sandbox-bound effect channel;
- `ScopedCredentialResolutionResult`, `CredentialUseEvidence`, or a single-use credential-use capability.

Therefore a conforming `ScopedAdaptedIntegrationOperationPort` implementation can return plausible `ScopedAdaptedIntegrationOperationEvidence` while performing the real integration side effect via its own HTTP client, process, or credential store. Post-hoc evidence checks on tenant/operation/execution_id do not prevent an unauthorized side effect that already occurred. This violates parent AW-7C invariants: **all meaningful adapted work must consume the same execution-bound sandbox and credential resources that Governance/admission authorized for that canonical execution attempt.**

### R1-ARCH — Owner matrix (unchanged canonical owners)

| Concern | Semantic owner | Composition owner | Authority owner |
| ------- | -------------- | ----------------- | --------------- |
| AW orchestration / handoff | Autonomous Work | `WorkerScopedAdaptiveIntegrationExecutionCoordinator` + dispatch | None |
| Adaptation artifact / operation SPI | Integrations | Integrations contracts + strategies | None |
| **Execution-bound operation context (NEW contract surface)** | **Integrations** (`scoped_integration_adaptation.py` + credential adjunct types) | **Integrations runtime composer** on canonical Execution delegate path (`execute_reference_scoped_adaptive_integration` → production equivalent) | **None** — binds existing authorities; does not mint permission |
| Qualification proof on handoff | Capability Qualification | CQ coordinator; `validate_execution_bound_qualification_proof` at delegate ingress | None |
| Governance admission | Runtime / Governance | `WorkerExecutionAdmissionService` / root launch | Governance ALLOW only |
| Execution identity / lifecycle | Canonical Execution | `ExecutionRuntime` + `peek_active_execution_id` | Runtime minted `ExecutionId` only |
| Credential grant + material resolution | Credential domain | `ExecutionBoundCredentialGrantProvider` + `ScopedCredentialBroker` | Grant scope + broker admission only |
| Sandbox isolation + attestation | Sandbox | Admitted session implementing `SandboxSecurityCapable` | Attested substrate facts only |
| Integration catalog | Integrations | Existing catalog | Read-only for A2 identity |
| Evidence / observability | Recording only | Envelope + operation evidence refs | **None** |

### R1-ARCH — Before graph (closure baseline)

```text
Canonical Execution (active ExecutionId)
  → ScopedAdaptiveIntegrationExecutionRuntimeDelegate
  → execute_reference_scoped_adaptive_integration
        ├─ validate_execution_bound_qualification_proof(handoff)
        ├─ sandbox_security_source.security_capabilities()  [attestation only]
        ├─ validate_qualified_allowlist_attestation(...)
        ├─ credential_grant_provider.resolve_grant(...) → CredentialUseGrant
        ├─ credential_broker.resolve_scoped(...) → ScopedCredentialResolutionResult
        ├─ [resolved material discarded]
        └─ operation_port.execute(artifact, requested_operation, execution_id, tenant_id)
              └─ [unconstrained side-effect path — BLOCKER]
```

### R1-ARCH — After graph (**REJECTED at audit** — retained for diff only)

```text
Canonical Execution (active ExecutionId) — authority owner: Execution
  ↓
Integrations execution composer (same delegate entrypoint; no AW-local executor)
  ├─ … prechecks …
  └─ materialize ScopedAdaptedIntegrationOperationExecutionContext
        ├── sandbox + credential resources
        ↓
ScopedAdaptedIntegrationOperationPort.execute(context) → evidence
        ↓
[REJECTED CLAIM] effect only via context — external Python can still ignore context and use host I/O
```

**Authoritative corrected model:** **AW-7C-CLOSURE-R1-ARCH-R1** — preparer produces typed effect request; **canonical Integrations effect executor** alone performs physical side effects.

**Composition owner:** Integrations qualification/production composer inside the canonical Execution delegate (`execute_reference_scoped_adaptive_integration` today; same ownership when promoted). **Autonomous Work does not construct or hold sandbox/credential resources.**

### R1-ARCH — Contract decision

| Item | Decision |
| ---- | -------- |
| **Reused** | `ScopedIntegrationAdaptationArtifact`, `ScopedIntegrationAdaptationOperationId`, `ScopedAdaptedIntegrationOperationEvidence`, `SandboxSecurityCapable`, `SandboxSecurityCapabilities`, `CredentialUseGrant`, `CredentialUseScope`, `ScopedCredentialResolutionResult`, `CredentialUseEvidence`, `ExecutionBoundCredentialGrantProvider`, `ScopedCredentialBroker`, `validate_execution_bound_qualification_proof`, `validate_handoff_credential_grant_identity`, `validate_qualified_allowlist_attestation` |
| **Additive (required)** | `ScopedAdaptedIntegrationOperationExecutionContext` — frozen dataclass carrying identity + artifact + two resource handles |
| **Additive (required)** | `ScopedAdaptedIntegrationSandboxExecutionResource` — Integrations Protocol: same object identity as attested session; exposes attestation read + **only** Integrations-typed adapted-effect execution surface for this A2 operation class |
| **Additive (required)** | `ScopedAdaptedIntegrationCredentialUseResource` — **superseded semantics in R1-ARCH-R1:** execution/scope/expiry-bound broker consumption at **executor**; **not** single-use (see R1-ARCH-R1) |
| **Port evolution** | **REJECTED as sole fix** — see R1-ARCH-R1 preparer + `ScopedAdaptedIntegrationEffectExecutor` |
| **Materialization** | `build_scoped_adapted_integration_operation_execution_context(...)` — Integrations-owned factory; **only** callable from Integrations execution composer after all prechecks; validates session fingerprint + grant/use_evidence alignment with handoff |
| **Visibility** | Types on `intergrax/integrations/contracts/` — **public Integrations contracts** (same tier as existing AW-7C adaptation contracts) |
| **Second authority?** | **NO** — context is a capability **bundle**, not a broker, sandbox, or Execution mint |

#### Why `SandboxExecCapable` is not reused as the AW-7C authority

| Criterion | `SandboxExecCapable` | AW-7C need |
| --------- | -------------------- | ---------- |
| Typing | `operation: str`, `payload: dict \| None` | Strong `ScopedIntegrationAdaptationOperationId` + artifact-bound semantics |
| Authority home | `sandbox.exec` catalog tool / ToolRuntime gateway | Integrations adapted-operation SPI under canonical Execution |
| Responsibility | Generic sandbox command dispatch | Tenant/integration/operation-scoped adapted effect with credential coupling |
| Risk | Promoting it widens catalog tool semantics into A2; second pseudo-execution API | Dedicated `ScopedAdaptedIntegrationSandboxExecutionResource` keeps Sandbox ownership narrow |

Reuse is limited to **session identity** (`session_id` where present) and **attestation types** already on `SandboxSecurityCapable`.

#### Why attestation-only `SandboxSecurityCapabilities` is insufficient alone

`SandboxSecurityCapable.security_capabilities()` proves substrate properties; it does not force the adapted operation to emit side effects through that session. The sandbox resource handle must be the **same object** (or provably same `session_binding_fingerprint`) used for attestation and for effect execution.

#### Why passing `ResolvedCredential` alone is insufficient

Raw material must not reach the **preparer**. The broker remains the sole resolver; the **canonical effect executor** applies `ScopedCredentialResolutionResult` at the transport boundary under scope/expiry binding (R1-ARCH-R1 — no unowned single-use claim).

### R1-ARCH — Credential trust model (`ReferenceExecutionBoundCredentialGrantProvider` + canonical rule)

**Trust rule (locked):** caller request/intention **≠** provider-owned authoritative grant facts.

| Field / input | Classification | Rule |
| ------------- | -------------- | ---- |
| `grant_id`, `credential_ref`, `tenant_id`, `provider_id`, `integration_id`, `target_scope`, `expires_at` on provider | **Provider-owned authoritative facts** | Must be sourced from provider configuration/registry, not copied blindly from handoff |
| `credential_grant_ref`, `execution_id`, `requested_operation`, caller `tenant_id` / `provider_id` / `integration_id` | **Caller binding keys** | Used to **select** and **verify** a grant; must match authoritative facts or fail closed |
| `CredentialUseGrant` emitted | **Derived admission artifact** | Must satisfy `validate_handoff_credential_grant_identity`, `assert_grant_matches_scope`, broker admission |

**Reference provider remediation (implementation task):** `resolve_grant` must:

1. Reject when `credential_grant_ref != self.grant_id`.
2. Reject when caller `tenant_id`, `provider_id`, or `integration_id` ≠ provider-owned fields.
3. Bind `execution_id` from active canonical execution (already required at call site).
4. Set `operation` from `requested_operation` only after verifying it is permitted for the grant (reference: single operation; production: grant policy).
5. Never construct a grant whose `tenant_id`/`provider_id`/`integration_id` come **only** from caller kwargs without equality check against provider-owned state.

No second grant model — continue `CredentialUseGrant` + `CredentialUseScope` + `ScopedCredentialBroker`.

**Credential-use lifecycle (locked):**

```text
ExecutionBoundCredentialGrantProvider.resolve_grant (secret-free grant)
  → validate_handoff_credential_grant_identity
  → CredentialUseScope (tenant, provider, integration, operation, execution_id, target_scope)
  → ScopedCredentialBroker.resolve_scoped → ScopedCredentialResolutionResult
  → executor-bound credential application (R1-ARCH-R1; not preparer; not single-use without lifecycle owner)
  → physical effect only through canonical effect executor
  → evidence: CredentialUseEvidence fields + operation evidence (no secret in logs)
```

### R1-ARCH — Sandbox / session binding model

| Question | Answer |
| -------- | ------ |
| What represents admitted session? | The live object implementing `SandboxSecurityCapable` (and resource Protocol) admitted for this execution attempt — e.g. `ReferenceScopedAdaptiveIntegrationSandboxSession` in qualification |
| Who creates/owns it? | Sandbox substrate / host wiring; Integrations composer **holds reference** for attempt duration only |
| How is operation bound? | `ScopedAdaptedIntegrationSandboxExecutionResource` is built from **that same instance**; `session_binding_fingerprint()` hashes `session_id` (if any) + attestation fingerprint + provider_id |
| Attestation vs effect | Attestation reads `security_capabilities()` on resource; effects call resource's Integrations-typed executor; composer rejects if fingerprint used at attestation ≠ fingerprint in context |
| Session A attest + session B execute | **Structurally prevented** — one resource object; alternate session cannot be substituted without factory access (composer-internal) |

### R1-ARCH — ExecutionId, tenant, requested-operation binding

| Binding | Enforcement layer |
| ------- | ------------------- |
| `ExecutionId` | Active canonical context at delegate; context carries `str(execution_id)`; grant + `CredentialUseScope.execution_id` + evidence must match |
| Tenant | Composer checks handoff, artifact, grant, scope, context, evidence; see tenant audit below |
| Requested operation | Handoff `requested_operation` ⊆ artifact.scope.permitted_operations; grant.operation + scope.operation + context.requested_operation + evidence.executed_operation must match |

### R1-ARCH — Evidence produced (no secrets)

| Artifact | Contents |
| -------- | -------- |
| `CredentialUseEvidence` | refs, fingerprints, grant_id, execution_id, operation, tenant — **no** `value` |
| `ScopedAdaptedIntegrationOperationEvidence` | evidence_ref, tenant_id, execution_id, artifact_id, executed_operation |
| Runtime envelope | Existing typed outcomes; credential vs sandbox vs execution failures remain distinct |

Optional future: `sandbox_binding_fingerprint` / `credential_use_evidence.grant_id` echoed in operation evidence — implementation may add non-secret correlation fields on evidence **only** if needed for audit; not retrospective permission.

### R1-ARCH — Fail-closed matrix

| Condition | Mechanism |
| --------- | --------- |
| Wrong `ExecutionId` | Composer vs `peek_active_execution_id`; grant/scope mismatch; evidence mismatch → `EXECUTION_FAILED` / `CREDENTIAL_DENIED` **before** operation |
| Wrong tenant | Handoff/artifact/grant/scope/context/evidence chain → fail before operation |
| Wrong requested operation | Grant/scope/permitted_operations → `CREDENTIAL_DENIED` or `EXECUTION_FAILED` before operation |
| Wrong artifact | Qualification proof + artifact typing on handoff → early reject |
| Wrong sandbox session | Resource factory requires same instance as attestation; fingerprint mismatch → `SANDBOX_SECURITY_UNSATISFIED` |
| Attest A, execute B | Single resource object + fingerprint bind → **structurally impossible** without composer bypass |
| Missing sandbox execution capability | No resource materialized → no `execute(context)` call |
| Wrong credential grant | `validate_handoff_credential_grant_identity` + broker scope asserts |
| Grant for another tenant/operation | `assert_grant_matches_scope` + provider equality rules |
| Credential resolved outside admitted scope | Broker only invoked inside composer with constructed scope |
| Expired grant | `assert_grant_not_expired` |
| Plugin ignores context / uses host I/O | **R1-ARCH-R1:** preparer must not be physical executor; sanctioned path tests + gates; hostile containment = §10.2 |
| Plugin own credential source | Preparer receives no material; executor-only broker output |
| Plugin own host/network path | **Forbidden on sanctioned preparer path**; physical I/O only in canonical executor |
| Evidence claims wrong tenant/execution/operation | Post-operation validation retains fail (defense in depth) — **not** sole control |

### R1-ARCH — Forbidden bypasses (explicit)

Second Execution Engine; AW-local executor/broker/sandbox; ToolRuntime/direct Nexus from AW; dict/`Any` context; reflection dispatch; retrospective evidence-as-permission; adding `execute()` to `SandboxSecurityCapable`; promoting `SandboxExecCapable` without closed-world match; passing standalone `SandboxSecurityCapabilities` or `ResolvedCredential` into operation port as sufficient binding.

### R1-ARCH — Structural replaceability (locked)

**Superseded by R1-ARCH-R1:** replaceability at **preparer** SPI; physical effects only via canonical **effect executor** (see R1-ARCH-R1 replaceability proof shape).

### R1-ARCH — Tenant Isolation Audit (task-local)

**Classification:** TENANT RELEVANT

**Verdict:** `PASS` (architecture invariants fully specified; **not** global `FRZ-TEN-*` PASS)

| Invariant | Locked |
| --------- | ------ |
| `operation_context.tenant == handoff.tenant == artifact.tenant == grant.tenant == scope.tenant == evidence.tenant` | Composer equality checks before `execute(context)` |
| Plugin cannot rewrite tenant | Context frozen at materialization; evidence tenant mismatch fails |
| Missing tenant ≠ global tenant | Empty/missing tenant rejected at contract validation (existing scope/grant validators) |
| Tenant A credential unusable for tenant B operation | Broker `assert_tenant_consistency` + grant provider authoritative `tenant_id` |

### R1-ARCH — FRZ evidence contribution (architecture-only)

| Family | Contribution | Global status change |
| ------ | ------------ | -------------------- |
| FRZ-GOV-* | Admission before composer; no context minting governance | **NONE** |
| FRZ-EXE-* | All adapted work still under canonical Execution; context carries ExecutionId only | **NONE** |
| FRZ-CTR-* | New typed Integrations contracts; narrow responsibility | **NONE** |
| FRZ-PLG-* / FRZ-RPL-* | Plugins constrained to resource bundle; replaceability preserved | **NONE** |
| FRZ-TEN-* (local) | Tenant continuity table above | **NONE** (checklist owner only) |

### R1-ARCH — Implementation exit criteria (next task: runtime closure)

1. `ScopedAdaptedIntegrationOperationPort.execute` accepts `ScopedAdaptedIntegrationOperationExecutionContext` only.
2. Composer materializes context only after qualification, sandbox attestation, and successful `resolve_scoped`.
3. `del resolved` / discard-before-operation pattern **removed** — credential use flows through `ScopedAdaptedIntegrationCredentialUseResource`.
4. Reference operation uses resource APIs (qualification proof).
5. Adversarial tests: wrong sandbox fingerprint, bypass port ignoring resources, cross-tenant grant, wrong operation — all fail **before** `EXECUTED`.
6. `ReferenceExecutionBoundCredentialGrantProvider` enforces provider-owned vs caller binding rules.
7. Architecture gates updated for new forbidden patterns (e.g. restored loose `execute(artifact=..., tenant_id=...)` without context).
8. Parent `AW-7C` remains **NOT CLOSED** until independent audit of implementation SHA.

### R1-ARCH — Bounded files for next implementation task (maximum neighborhood)

| Path | Allowed change |
| ---- | -------------- |
| `intergrax/integrations/contracts/scoped_integration_adaptation.py` | Context, resource Protocols, port signature |
| `intergrax/integrations/contracts/credential.py` | Only if credential-use resource types fit credential contract ownership |
| `intergrax/integrations/qualification/reference_scoped_adaptive_integration_execution.py` | Composer, reference provider, reference operation |
| `intergrax/integrations/qualification/scoped_adaptive_integration_execution_runtime_delegate.py` | Wiring only if needed |
| `intergrax/integrations/qualification/scoped_adaptive_integration_execution_intake.py` | Composition wiring |
| `tests/unit/autonomous_work/test_aw_7c_closure_scoped_adaptive_integration_execution.py` | Adversarial + binding proofs |
| `tests/unit/autonomous_work/test_aw_7c_closure_architecture_gates.py` | Static gates |
| `tests/unit/autonomous_work/test_aw_7c_cert_scoped_adaptive_integration_execution.py` | If invariants overlap |
| AW-7C architecture/qualification docs | Evidence text only |

**Out of scope without STOP — ARCHITECTURE DECISION REQUIRED:** Sandbox substrate ownership changes, new broker, AW-owned session manager, Nexus/ToolRuntime shortcuts.

### R1-ARCH — Exit questionnaire (audit checklist)

| # | Question | Locked answer |
| - | -------- | ------------- |
| 1 | Sanctioned contract for execution-bound resources? | `ScopedAdaptedIntegrationOperationExecutionContext` + sandbox/credential resource Protocols |
| 2 | Owner? | Integrations contracts |
| 3 | Composer? | Integrations execution composer on canonical delegate path |
| 4 | ExecutionId owner? | Canonical Execution |
| 5 | Sandbox session truth? | Sandbox admitted session (`SandboxSecurityCapable` + resource binding) |
| 6 | Credential resolution owner? | `ExecutionBoundCredentialGrantProvider` + `ScopedCredentialBroker` |
| 7 | Same attested session for effect? | Single resource object + `session_binding_fingerprint` |
| 8 | Credential tied to execution/tenant/operation? | **R1-ARCH-R1:** grant + scope + expiry; **not** single-use without lifecycle owner |
| 9 | Why no unsanctioned plugin path? | **R1-ARCH-R1:** preparer ≠ physical executor; sanctioned path 10.1 |
| 10 | Structural replaceability? | Same context contract for all port implementations |
| 11 | Tenant/operation identity? | Frozen context + multi-point equality |
| 12 | Fail closed before work? | Composer gating + resource design |
| 13 | Production files list? | See bounded table above |
| 14 | Tests? | Closure + CERT adversarial extensions listed above |
| 15 | New authority? | **NO** |

---

## AW-7C-CLOSURE-R1-ARCH-R1 — Sanctioned effect execution & credential authority remediation

| Field | Value |
| ----- | ----- |
| **Task** | `AW-7C-CLOSURE-R1-ARCH-R1` |
| **Parent** | `AW-7C-CLOSURE-R1-ARCH` → `AW-7C` — **CURRENT / NOT CLOSED** |
| **Program baseline** | `618164a5c666e9854441890e6233f605ece8a9ee` (`development`) |
| **Status** | **AUDIT REJECTED / SUPERSEDED FOR CREDENTIAL ORDERING** @ `88d61eb51b0673433dce5f1bdc7c8365cd328323` — preparer vs canonical executor split **accepted**; `ScopedCredentialBroker.resolve_scoped()` **before** final `ScopedAdaptedIntegrationEffectRequest` validation **rejected**; **authoritative remediation:** **AW-7C-CLOSURE-R1-ARCH-R1-R1** below |
| **Never** | `CLOSED`; **EBH-3** **NOT ENTERED** |
| **Global FRZ delta** | **NONE** |

### R1-ARCH-R1 — Independent-audit blockers remediated

| Blocker | Root cause | Remediation |
| ------- | ---------- | ----------- |
| **A — plugin bypass** | R1-ARCH placed physical I/O inside replaceable `ScopedAdaptedIntegrationOperationPort.execute(context)`; Protocol cannot stop host-process sockets/HTTP | Split: **effect-request preparer** (extensible SPI, no physical I/O) → **canonical Integrations effect executor** (sole sanctioned physical boundary) |
| **B — single-use credential** | R1-ARCH claimed `single-use` without concurrency-safe canonical lifecycle owner (P0-2 removed unenforced `max_uses`) | Credential remains **execution/tenant/provider/integration/operation/target/expiry-bound**; **no** `single-use` guarantee unless a future explicit lifecycle authority is ADR-approved |

### R1-ARCH-R1 — Locked principle

> External replaceable adaptation/operation logic may define **what sanctioned effect is requested**, but it must **not** be the sanctioned owner of physical provider/network I/O.

Proposal ≠ permission ≠ execution unchanged. Effect request ≠ authority.

### R1-ARCH-R1 — Before graph (rejected R1-ARCH)

```text
Canonical Execution
  ↓
composer
  ↓
context(sandbox + credential)
  ↓
arbitrary external operation implementation
  ↓
possible direct host I/O   ← still bypassable
```

### R1-ARCH-R1 — After graph (**AUDIT REJECTED / SUPERSEDED FOR CREDENTIAL ORDERING** @ `88d61eb5…` — retained for diff only)

Independent exact-SHA audit @ `88d61eb51b0673433dce5f1bdc7c8365cd328323` accepted the preparer → typed `EffectRequest` → single canonical effect executor direction, but **rejected** credential resolution **before** effect-request preparation and final validation. **Do not implement this ordering.**

```text
Canonical Execution (active ExecutionId) — authority: Execution only
  ↓
AW-7C delegate / Integrations execution composer (no AW-local executor; no second intake)
  ├─ fail-closed: handoff / artifact / tenant / active ExecutionId
  ├─ validate_execution_bound_qualification_proof
  ├─ admit SandboxSecurityCapable session (single instance per attempt)
  ├─ security_capabilities() → validate_qualified_allowlist_attestation (same session)
  ├─ ExecutionBoundCredentialGrantProvider → validate_handoff_credential_grant_identity
  ├─ ScopedCredentialBroker.resolve_scoped → ScopedCredentialResolutionResult (+ CredentialUseEvidence)   ← INVALID: secret before EffectRequest
  ↓
external / provider-specific typed effect PREPARER (Integrations SPI)
  → ScopedAdaptedIntegrationEffectRequest  [immutable; no secrets; no callable]
  ↓
canonical Integrations ScopedAdaptedIntegrationEffectExecutor (platform contract; not plugin business code)
  ├─ validate execution / tenant / artifact / operation continuity vs request + handoff
  ├─ reject effect-request scope widening (operation, target/network, provider, tenant)
  ├─ attested sandbox/session (same binding fingerprint as admission)
  ├─ apply broker-authorized credential only at provider/sandbox transport boundary
  └─ physical integration side effect
  ↓
ScopedAdaptedIntegrationOperationEvidence
```

**Authoritative corrected credential ordering:** **AW-7C-CLOSURE-R1-ARCH-R1-R1** — late resolution after validated `ScopedAdaptedIntegrationEffectRequest`; immediate handoff to executor.

**Position (unchanged):** effect executor is **below** canonical Execution, **does not** mint `ExecutionId` or Governance permission; it materializes already-admitted work.

### R1-ARCH-R1 — Responsibility split

| Role | May | Must NOT (sanctioned AW-7C contract) |
| ---- | --- | -------------------------------------- |
| **External effect preparer** (`ScopedAdaptedIntegrationEffectRequestPort` or equivalent SPI) | Interpret artifact; validate support; emit immutable typed `ScopedAdaptedIntegrationEffectRequest`; domain transformation via contracts | Network I/O; credential resolve; raw credential material; alternate sandbox; shell/process effects; ToolRuntime; Nexus; Execution/Governance authority |
| **Integrations effect executor** (`ScopedAdaptedIntegrationEffectExecutor`) | Consume request + admitted context; validate bindings; use admitted sandbox resource; apply scoped credential at boundary; physical effect; evidence | Mint execution; mint governance; second broker; alternate sandbox authority |
| **Sandbox** | Isolation, session substrate, `SandboxSecurityCapable` truth | — (Integrations may adapt sanctioned sandbox contract only) |
| **Credential domain** | Grant, scope, `ScopedCredentialBroker.resolve_scoped`, `CredentialUseEvidence` | — (executor consumes broker result; no new broker) |

### R1-ARCH-R1 — Contract matrix (semantic; names finalized at implementation against `scoped_integration_adaptation.py`)

| Contract | Public | Owner | Input → Output | Authority | Extensible |
| -------- | ------ | ----- | -------------- | --------- | ---------- |
| `ScopedAdaptedIntegrationEffectRequest` | Integrations contracts | Integrations | Strong fields: artifact fingerprint/id, tenant, provider/integration, requested operation, resource scope, required target/network scope, execution correlation, domain operation spec — **no** `Any`/`dict`/callable/secrets | **NO** (description only) | N/A (value) |
| `ScopedAdaptedIntegrationEffectRequestPort.prepare(...)` | Integrations SPI | Integrations | artifact + requested_operation + admission facts → `EffectRequest` | **NO** | **YES** (replaceable preparer) |
| `ScopedAdaptedIntegrationEffectExecutor.execute(admitted_effect_context)` | Integrations contracts | Integrations | validated request + execution id + sandbox resource + broker resolution → `ScopedAdaptedIntegrationOperationEvidence` | **NO** (executes admitted work) | **NO** (single canonical implementation family) |
| `ScopedAdaptedIntegrationSandboxExecutionResource` | Integrations | Integrations | Same session as attestation; Integrations-typed transport surface | **NO** | **NO** |
| `ScopedAdaptedIntegrationCredentialUseResource` (or executor-internal binding) | Integrations / credential adjunct | Credential + Integrations composition | Broker `ScopedCredentialResolutionResult`; **execution/tenant/operation/target/expiry-bound** — **not** single-use | **NO** | **NO** |
| `ScopedAdaptedIntegrationOperationExecutionContext` | If retained | Integrations | Composer bundle for **executor ingress** (request + resources), not handed to preparer with secrets | **NO** | N/A |

**Migration:** `ScopedAdaptedIntegrationOperationPort` **physical** responsibility **superseded**. Preferred runtime outcome: `prepare` SPI + single `EffectExecutor`; **no** parallel legacy `execute(artifact, …)` physical path unless STOP — active production consumer proven.

Current code baseline (`618164a5…`): `ScopedAdaptedIntegrationOperationPort.execute(artifact, requested_operation, execution_id, tenant_id)` — implementation task retires physical semantics from this port or splits into preparer + executor ports.

### R1-ARCH-R1 — Ownership matrix

| Concern | Semantic owner | Composition owner | Authority owner |
| ------- | -------------- | ----------------- | --------------- |
| Adaptation semantics | Integrations | Integrations services | None |
| Effect-request contract | Integrations | Integrations contracts | None |
| Extensible preparer | Integrations SPI | Registry/strategy wiring | None |
| **Physical AW-7C effect** | Integrations | **Single** `ScopedAdaptedIntegrationEffectExecutor` on delegate path | None |
| Execution identity | Canonical Execution | `ExecutionRuntime` | Execution |
| Governance permission | Governance | Admission services | Governance |
| Credentials | Credential domain | Grant provider + broker | Grant scope |
| Sandbox | Sandbox | Admitted session | Attested substrate |
| Qualification truth | Capability Qualification | CQ coordinator | None |
| Evidence | Observability path | Envelope + typed evidence | None |

Exactly **one** sanctioned physical-effect executor for AW-7C. No plugin-local executor; no compatibility fallback dispatcher.

### R1-ARCH-R1 — Bypass resistance (two concepts)

| Class | Claim | Evidence shape |
| ----- | ----- | -------------- |
| **10.1 Sanctioned platform bypass resistance** | Exactly **one** supported contract path for AW-7C physical adapted effects; no sanctioned API for preparer HTTP, own credential resolver, direct provider client, ToolRuntime, Nexus, alternate sandbox/executor | Architecture gates + static import boundaries + runtime tests on **platform** code paths |
| **10.2 Hostile arbitrary-code containment** | Malicious Python in **unrestricted** host process may still open sockets unless substrate isolates capabilities | **Not** proven by Protocol alone; requires physical sandbox/capability enforcement if mandated — classify gap explicitly; do not conflate with 10.1 |

Removed false claim: *“operation plugin receives resources, therefore bypass is structurally impossible.”*

### R1-ARCH-R1 — Credential lifecycle (no unowned single-use)

**Ordering note:** grant/scope phases below remain valid; **broker resolution placement** in this subsection reflected the **superseded** R1-ARCH-R1 graph (resolve before preparer). **Authoritative order:** § AW-7C-CLOSURE-R1-ARCH-R1-R1.

```text
ExecutionBoundCredentialGrantProvider
  → provider-owned authoritative grant facts validated (secret-free CredentialUseGrant)
  → CredentialUseScope constructed from validated EffectRequest + grant (R1-R1)
  → ScopedCredentialBroker.resolve_scoped   ← only after final EffectRequest accepted (R1-R1)
  → ScopedCredentialResolutionResult + CredentialUseEvidence (no secret in evidence)
  → immediate canonical Integrations effect executor
  → credential material applied only at provider/sandbox operation boundary
  → material lifetime minimized
```

Bindings locked: **execution-bound + tenant-bound + provider/integration-bound + operation-bound + target-scope-bound + expiry-bound**.

Forbidden as credential authority: `single-use` without lifecycle owner; `_consumed`; process-local `set`/`dict`/boolean flags; `max_uses`; new durable lifecycle store.

**Preparer does not receive resolved credential material.** **AW coordinator does not receive raw credential material.**

### R1-ARCH-R1 — Replaceability (structural proof shape)

```text
custom external preparer
  → platform-defined typed contract
  → same ScopedAdaptedIntegrationEffectRequest shape
  → same canonical effect executor
  → same sandbox + credential boundary
```

Replacing preparer **must not** create a new I/O path.

### R1-ARCH-R1 — Tenant Isolation Audit

**Classification:** TENANT RELEVANT

**Verdict:** `PASS` (architecture invariants specified; **not** global `FRZ-TEN-*` PASS)

| Invariant | Rule |
| --------- | ---- |
| `handoff.tenant == artifact.tenant == effect_request.tenant == grant.tenant == scope.tenant == executor.tenant == evidence.tenant` | Composer + executor reject mismatch **before** `resolve_scoped` and **before** physical effect |
| Preparer cannot change tenant | Request materialized under admission facts; tenant mismatch → fail closed |
| Tenant A credential → tenant B effect | Broker `assert_tenant_consistency` + executor rejection |
| Missing tenant | Fail closed — no default/global tenant |
| Evidence for A cannot complete B | Evidence tenant must match chain |

### R1-ARCH-R1 — Fail-closed matrix

| Condition | Outcome |
| --------- | ------- |
| Wrong execution id | Rejected before physical effect (composer/executor) |
| Wrong tenant | Rejected before physical effect |
| Wrong artifact / operation | Rejected before physical effect |
| Effect request widens operation / target / network / provider / tenant | Rejected before physical effect |
| Credential grant / tenant / operation / target mismatch | Rejected before physical effect |
| Expired grant | Rejected before physical effect |
| Sandbox/session mismatch | `SANDBOX_SECURITY_UNSATISFIED` / fail before effect |
| Missing sandbox execution capability | No physical effect |
| Preparer returns callable / untyped payload | Contract rejection — structurally impossible for typed SPI |
| Alternate effect executor / legacy direct operation physical path | Architecture-gate forbidden; tests must fail |
| Direct provider HTTP / credential resolver from **sanctioned platform** preparer path | Architecture-gate forbidden |
| ToolRuntime / Nexus bypass from AW-7C chain | Forbidden |
| Evidence mismatch | Fail closed (defense in depth; not sole control) |
| Malicious preparer ignores contract and uses host sockets | **10.2** — outside Protocol proof unless substrate isolates |

### R1-ARCH-R1 — FRZ contribution (architecture-only; checklist statuses unchanged)

| Criterion | R1-ARCH-R1 contribution |
| --------- | ------------------------ |
| FRZ-EXE-01, -02, -06, -07 | Single execution authority; work enters canonical boundary; identity on chain; no alternate scheduler |
| FRZ-GOV-01..05, -07, -09 | Governance ≠ execution; proposal ≠ permission; narrowing; evidence before work; extensions cannot expand authority |
| FRZ-CTR-* / FRZ-PLG-* / FRZ-RPL-* | Typed contracts; preparer replaceable without alternate physical path |
| FRZ-SEC-02, -03, -05, -07 | Credential/sandbox binding; no preparer secrets; sanctioned path only — **late resolution contribution:** § R1-ARCH-R1-R1 |
| FRZ-TEN-* (local) | Tenant table above |

**Global FRZ PASS delta = 0**

### R1-ARCH-R1 — Exit questionnaire (audit)

| # | Question | Answer |
| - | -------- | ------ |
| 1 | Who defines provider/domain operation semantics? | Integrations — via **preparer** SPI |
| 2 | Who performs physical network/provider side effects? | **Canonical Integrations effect executor** only |
| 3 | Can preparer perform sanctioned physical I/O? | **NO** |
| 4 | Exactly one sanctioned physical-effect executor? | **YES** |
| 5 | Executor below canonical Execution? | **YES** |
| 6 | Mints Execution authority? | **NO** |
| 7 | Mints Governance permission? | **NO** |
| 8 | Preparer receives raw credential material? | **NO** |
| 9 | Credential use execution/tenant/operation/scope/expiry bound? | **YES** |
| 10 | `single-use` without lifecycle owner? | **NO** |
| 11 | Sandbox attestation tied to resource performing effect? | **YES** |
| 12 | Structural replaceability without alternate I/O? | **YES** |
| 13 | Second Execution/registry/broker/sandbox authority? | **NO** |
| 14 | Hostile-code vs sanctioned-path claims separated? | **YES** |
| 15 | Next runtime scope closed? | **YES** (bounded files below) |

### R1-ARCH-R1 — Bounded implementation neighborhood (next task; not this task)

| Path | Change |
| ---- | ------ |
| `intergrax/integrations/contracts/scoped_integration_adaptation.py` | `EffectRequest`, preparer port, effect executor; supersede physical `OperationPort` semantics |
| `intergrax/integrations/qualification/reference_scoped_adaptive_integration_execution.py` | Composer: preparer → executor; credential/sandbox binding |
| `intergrax/integrations/qualification/scoped_adaptive_integration_execution_runtime_delegate.py` | Wiring if needed |
| `intergrax/integrations/qualification/scoped_adaptive_integration_execution_intake.py` | Composition |
| `intergrax/integrations/contracts/credential.py` | Only if ownership-correct adjunct types |
| `tests/unit/autonomous_work/test_aw_7c_closure_scoped_adaptive_integration_execution.py` | Positive + adversarial |
| `tests/unit/autonomous_work/test_aw_7c_closure_architecture_gates.py` | Forbidden paths |
| `tests/unit/autonomous_work/test_aw_7c_cert_scoped_adaptive_integration_execution.py` | Overlap invariants |
| AW-7C architecture/qualification docs | Evidence |

### R1-ARCH-R1 — Runtime test obligations (next task)

**Superseded call-order obligations:** § **R1-ARCH-R1-R1 — Future runtime test obligations** (mandatory `resolve_scoped` call count == 0 negatives + ordering proof).

**Positive (shape only; order locked in R1-R1):** qualification/handoff → sandbox attestation → preparer → validated effect request → grant/scope → `resolve_scoped` → immediate executor → physical effect → evidence.

**Negative:** wrong execution/tenant/operation/artifact/sandbox/credential; effect-request scope widening; custom preparer attempting alternate executor; legacy direct operation path; alternate credential/sandbox/effect paths.

**Structural:** custom preparer + no core patch + same canonical executor + same security resources.

### R1-ARCH-R1 — Forbidden (recap)

Second Execution Engine; AW-owned broker/sandbox/executor root; ToolRuntime/Nexus bypass; preparer credential resolution; **broker `resolve_scoped` before validated EffectRequest**; callable-as-effect; `Any`/`dict[str, Any]` effect payloads; local single-use/`max_uses`; parallel legacy physical `OperationPort` path for compatibility without STOP.

---

## AW-7C-CLOSURE-R1-ARCH-R1-R1 — Late credential resolution ordering closure

| Field | Value |
| ----- | ----- |
| **Task** | `AW-7C-CLOSURE-R1-ARCH-R1-R1` |
| **Parent** | `AW-7C-CLOSURE-R1-ARCH-R1` → `AW-7C-CLOSURE-R1-ARCH` → `AW-7C` — **CURRENT / NOT CLOSED** |
| **Audit baseline (rejection)** | `88d61eb51b0673433dce5f1bdc7c8365cd328323` (`development`) |
| **Status** | **READY FOR AUDIT** (docs-only — **0** production/runtime changes) |
| **Never** | `CLOSED`; **EBH-3** **NOT ENTERED** |
| **Global FRZ delta** | **NONE** (checklist statuses unchanged) |

### R1-ARCH-R1-R1 — Independent-audit rejection (credential ordering)

| Item | Detail |
| ---- | ------ |
| **Accepted from R1-ARCH-R1 @ `88d61eb5…`** | External typed effect preparer → immutable `ScopedAdaptedIntegrationEffectRequest` → one canonical Integrations effect executor → sanctioned sandbox + credential boundary → physical effect |
| **Rejected** | `ScopedCredentialBroker.resolve_scoped()` depicted **before** external preparer and **before** final `EffectRequest` validation |
| **Invariant violated** | Canonical late-resolution rule (`intergrax/integrations/contracts/credential.py`): resolved secret material is obtained **only after** the final typed effect request is produced and accepted, **immediately before** the sanctioned executor needs it |
| **Provenance** | R1-ARCH rejected @ `618164a5…`; R1-ARCH-R1 direction accepted except ordering @ `88d61eb5…`; R1-ARCH-R1-R1 = ordering remediation awaiting audit |

### R1-ARCH-R1-R1 — Root cause (precise)

The preparer does **not** need a secret, **must not** receive a secret, may fail, may return an invalid `EffectRequest`, or widen scope. Resolving `ScopedCredentialResolutionResult` before preparation/validation means secret material can exist when no sanctioned physical effect will run — forbidden.

Forbidden patterns:

```text
resolve secret → prepare
resolve secret → unrelated validation/composition → maybe execute later
```

Required pattern:

```text
prepare → validate → authorize/bind exact scope → resolve secret → execute effect
```

### R1-ARCH-R1-R1 — After graph (locked — authoritative)

```text
Canonical Execution
    ↓
AW-7C delegate / Integrations composer

    ↓
validate:
- active canonical ExecutionId
- handoff identity
- artifact
- accepted qualification proof
- tenant continuity
- requested operation is within qualified artifact scope

    ↓
sandbox/session admission + security attestation
(no credential material yet)

    ↓
external typed effect PREPARER

    ↓
ScopedAdaptedIntegrationEffectRequest
(no secret)

    ↓
validate EffectRequest against admitted parent facts:
- ExecutionId/correlation where applicable
- tenant
- artifact identity/fingerprint
- provider/integration
- requested operation
- resource scope
- target scope
- network scope
- expiry / parent bounds where applicable
(NO downstream widening permitted)

    ↓
ExecutionBoundCredentialGrantProvider.resolve_grant(...)
(secret-free)

    ↓
validate authoritative grant against:
- handoff
- validated EffectRequest
- ExecutionId
- tenant
- provider/integration
- operation
- target scope
- expiry

    ↓
construct exact CredentialUseScope
from validated, authoritative facts

    ↓
ScopedCredentialBroker.resolve_scoped(...)
        → ScopedCredentialResolutionResult
        → secret material exists for first time

    ↓
IMMEDIATE HANDOFF
to canonical ScopedAdaptedIntegrationEffectExecutor

    ↓
executor applies credential only at provider/sandbox transport boundary

    ↓
physical integration effect

    ↓
typed evidence
```

### R1-ARCH-R1-R1 — Grant ≠ secret (classification)

| Phase | Type | Secret material |
| ----- | ---- | --------------- |
| **Grant** | `CredentialUseGrant` | **NO** — authority/scope metadata only |
| **Scope** | `CredentialUseScope` | **NO** — binding facts only |
| **Resolution** | `ScopedCredentialResolutionResult` / `ResolvedCredential` | **YES** — first appearance of raw material |
| **Evidence** | `CredentialUseEvidence` | **NO** — fingerprints/refs only |

Resolving or validating a **grant** does not violate late resolution **if** no broker resolution occurs yet. Preferred AW-7C order: validated `EffectRequest` → grant resolution/validation → `CredentialUseScope` → `broker.resolve_scoped()` → immediate executor.

### R1-ARCH-R1-R1 — Exact credential binding (continuity)

```text
active ExecutionId == grant.execution_id == credential_scope.execution_id == effect execution identity
```

```text
handoff.tenant == artifact.tenant == effect_request.tenant == grant.tenant == credential_scope.tenant == evidence.tenant
```

Equivalent non-widening for provider, integration, operation, target/resource scope, and network scope where relevant. Final effect request may only preserve or narrow parent authority.

### R1-ARCH-R1-R1 — Failures that MUST NOT call `resolve_scoped`

`ScopedCredentialBroker.resolve_scoped()` **must not run** when:

- preparer raises/fails or is unavailable/ambiguous (where applicable);
- malformed or invalid `EffectRequest`;
- tenant, artifact, provider/integration, or operation mismatch;
- operation, resource, target, or network widening;
- invalid/missing required identity;
- effect request escapes qualified scope;
- any pre-executor fail-closed validation failure.

After successful `resolve_scoped()`, **forbidden** before physical effect: another plugin/strategy call, provider discovery, alternate composition, unrelated policy, long-lived caching, queueing, raw credential storage, passing raw credential to preparer/AW, logging raw credential.

### R1-ARCH-R1-R1 — Secret lifetime

```text
secret does not exist during preparation
↓
broker resolves immediately before executor
↓
executor consumes at transport boundary
↓
secret reference/material must not escape bounded executor path
```

No new credential lifecycle authority; no `single-use` / `max_uses` / `_consumed` / durable use-count store in this remediation.

### R1-ARCH-R1-R1 — Closed-world inventory (credential + R1 contracts)

| Path / contract | Owner | Typical caller | Secret material | Relevance |
| --------------- | ----- | -------------- | --------------- | --------- |
| `CredentialResolver` (`credential.py`) | Credential | Legacy/P1.7 paths | May resolve (non-AW-7C R1 path) | Baseline contract |
| `ExecutionBoundCredentialGrantProvider` | Credential | Integrations composer | **NO** | Grant before scope/broker (secret-free) |
| `CredentialUseGrant` | Credential | Grant provider → composer | **NO** | Authority metadata |
| `CredentialUseScope` | Credential | Composer → broker | **NO** | Exact bind from validated facts |
| `ScopedCredentialBroker` (`broker.py`) | Credential | Integrations composer | **YES** at `resolve_scoped` | Sole AW-7C material resolver |
| `ScopedCredentialResolutionResult` | Credential | Broker output | **YES** | Executor ingress only |
| `CredentialUseEvidence` | Credential / evidence path | Broker + observability | **NO** | Safe audit |
| `ScopedAdaptedIntegrationEffectRequest` | Integrations | Preparer → composer | **NO** | Typed effect description (R1 locked) |
| `ScopedAdaptedIntegrationEffectRequestPort` | Integrations SPI | Composer | **NO** | Replaceable preparer |
| `ScopedAdaptedIntegrationEffectExecutor` | Integrations | Composer immediately after broker | Consumes secret at boundary | Single physical executor |

Ownership unchanged from R1-ARCH-R1 matrix; late resolution does **not** add broker, resolver, or AW credential store.

### R1-ARCH-R1-R1 — Tenant Isolation Audit

**Classification:** TENANT RELEVANT

**Verdict:** `PASS` (architecture invariants; **not** global `FRZ-TEN-*` PASS)

- Tenant mismatch before broker resolution → **zero** secret resolution.
- Tenant A `EffectRequest` cannot use tenant B grant; tenant A grant cannot resolve for tenant B executor.
- Missing tenant → fail closed (no default/global tenant).
- Preparer cannot rewrite tenant; evidence tenant matches execution chain.

### R1-ARCH-R1-R1 — FRZ contribution (architecture-only)

| Criterion | R1-ARCH-R1-R1 contribution |
| --------- | --------------------------- |
| **FRZ-SEC-02** | Resolved secret exists only immediately before sanctioned physical effect |
| **FRZ-SEC-03** | Preparer, AW, and evidence do not receive resolved credential |
| **FRZ-SEC-05** | Sandbox/isolation remains physical effect boundary (unchanged) |
| **FRZ-SEC-07** | Security claims bounded by evidence; no false single-use/zeroization claims |
| FRZ-GOV-*, FRZ-EXE-*, FRZ-CTR/PLG/RPL-* | Same families as R1-ARCH-R1; ordering reinforces fail-closed and single path |

**Global FRZ PASS delta = 0**

### R1-ARCH-R1-R1 — Future runtime implementation order (locked)

```text
validate qualification / handoff
→ sandbox attestation
→ preparer.prepare(...)
→ validate EffectRequest completely
→ resolve/validate secret-free grant
→ construct exact CredentialUseScope
→ broker.resolve_scoped(...)
→ immediately executor.execute(...)
→ physical effect
→ evidence
```

Bounded neighborhood: same as § R1-ARCH-R1 — Bounded implementation neighborhood.

### R1-ARCH-R1-R1 — Future runtime test obligations

**Positive:** valid `EffectRequest` → grant matches → `resolve_scoped` called once → executor called immediately after resolution → physical effect → evidence.

**Mandatory negative call-order (`resolve_scoped` call count == 0):** preparer fails; preparer throws; EffectRequest tenant/operation/provider mismatch; target/resource/network widening; artifact mismatch; execution identity mismatch.

**Secret-boundary:** preparer never receives `ResolvedCredential` or `ScopedCredentialResolutionResult`; AW never receives raw credential; evidence excludes raw credential; AW-7C components do not cache/store raw credential.

**Ordering proof (instrumented reference):** `prepare < validate effect request < resolve_scoped < effect executor`; no plugin/strategy invocation after `resolve_scoped`.

### R1-ARCH-R1-R1 — Exit questionnaire (audit)

| # | Question | Answer |
| - | -------- | ------ |
| 1 | EffectRequest before secret material? | **YES** |
| 2 | EffectRequest fully checked before broker? | **YES** |
| 3 | Preparer failure can trigger resolution? | **NO** |
| 4 | Invalid EffectRequest can trigger resolution? | **NO** |
| 5 | Grant distinguished from secret? | **YES** |
| 6 | `CredentialUseScope` from final admitted facts? | **YES** |
| 7 | `resolve_scoped` immediately before executor consumption? | **YES** |
| 8 | Plugin/strategy after secret resolution? | **NO** |
| 9 | Preparer receives credential material? | **NO** |
| 10 | AW receives credential material? | **NO** |
| 11 | Evidence exposes credential material? | **NO** |
| 12 | Ownership change? | **NO** |
| 13 | New Execution/Governance authority? | **NO** |
| 14 | Tenant/provider/operation/target bounds preserved? | **YES** |
| 15 | Runtime order deterministic for implementation? | **YES** |

