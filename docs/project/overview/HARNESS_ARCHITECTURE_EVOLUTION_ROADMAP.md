# Harness Architecture Evolution Roadmap

## Status and baseline

This document is the canonical cross-domain roadmap for the next stage of Intergrax harness architecture evolution.

It coordinates work across existing semantic domains. It does **not** replace domain architecture documents and it must never become a second semantic authority.

**As-built audit baseline:** `development @ a189282b35e7a4ac549489f0d06b7acd271e9a5b`, re-baselined on 2026-09-14 (task **HARNESS-REBASE-EE1**).

**Top-tier harness gap audit (2026-09-16):** [`HARNESS_TOP_TIER_GAP_AUDIT.md`](../maintainers/qualification/HARNESS_TOP_TIER_GAP_AUDIT.md) — code-first A–Z scorecard, matrices, and ordered workstreams. Audited commit at publish time: `55db3f95f2af61166cedfdb4667fbac97cb075a5` (local `development` ahead of `origin/development`); revalidate HEAD before implementation.

**Execution Engine position (evidence-backed):** the canonical Execution Engine is **enterprise-qualified, frozen, and the sole legal platform execution authority**. Harness evolution work must compose through that boundary or close illegal bypass/adoption gaps — not re-converge or reimplement the engine.

The roadmap is deliberately based on repository reality, not only architecture intent. Before any implementation session, the relevant status labels must be revalidated against the then-current `development` HEAD.

**Qualification evidence (Execution freeze, non-exhaustive):** [`NPSC_3C_EXECUTION_ENGINE_FREEZE_CERTIFICATION.md`](../maintainers/qualification/NPSC_3C_EXECUTION_ENGINE_FREEZE_CERTIFICATION.md), [`EXECUTION_ENGINE_ENTERPRISE_VERIFICATION.md`](../maintainers/qualification/EXECUTION_ENGINE_ENTERPRISE_VERIFICATION.md), [`NPSC_4_1_EXECUTION_BOUNDARY_HARDENING_FINAL_CERTIFICATION.md`](../maintainers/qualification/NPSC_4_1_EXECUTION_BOUNDARY_HARDENING_FINAL_CERTIFICATION.md), [`NPSC_5E_FINAL_RECOVERY_PLANE_QUALIFICATION_AND_FREEZE.md`](../maintainers/qualification/NPSC_5E_FINAL_RECOVERY_PLANE_QUALIFICATION_AND_FREEZE.md), [`EE_FINAL_CROSS_SESSION_ENTERPRISE_EXECUTION_ENGINE_CERTIFICATION.md`](../maintainers/qualification/EE_FINAL_CROSS_SESSION_ENTERPRISE_EXECUTION_ENGINE_CERTIFICATION.md), [`EXECUTION_ENGINE_POST_FREEZE_EXHAUSTIVE_GAP_AUDIT.md`](../maintainers/qualification/EXECUTION_ENGINE_POST_FREEZE_EXHAUSTIVE_GAP_AUDIT.md).

**P0A / as-built companion:** [`HARNESS_ARCHITECTURE_EVOLUTION_P0A_AS_BUILT_AUDIT.md`](../maintainers/plans/HARNESS_ARCHITECTURE_EVOLUTION_P0A_AS_BUILT_AUDIT.md) (includes EE1 re-baseline addendum).

Status labels:

- **FROZEN / ENTERPRISE** — frozen contracts, enterprise qualification, and architecture gates; no fundamental reimplementation in harness roadmap work (consumer adoption and conformance only).
- **CURRENT** — real implementation and/or canonical contract exists and is usable as a foundation.
- **PARTIAL** — substantial implementation exists, but convergence, migration, hardening, proof, or adoption remains.
- **GAP** — materially missing from canonical runtime paths.
- **TARGET** — target architecture is defined but implementation/proof is incomplete.
- **OPTIONAL** — implement only when a Scenario Proof or concrete product need justifies it.
- **CONSOLIDATE** — converge existing surfaces instead of creating a new authority.

Hard rule:

> **ALREADY EXISTS => DO NOT REBUILD.**

When this roadmap and an older CURRENT section in a domain document disagree, implementation must pause until the code reality and canonical documentation are reconciled.

---

# 1. Core architectural position

Intergrax evolves toward one coherent governed execution operating layer without flattening domain semantics.

The following boundaries are intentional and must remain explicit:

```text
Execution != Agent
Memory != RAG != Context Engineering
Tool != Skill != Integration
Orchestration != Nexus != Execution Runtime
Governance != Tool Runtime
Observability != Diagnostics
Proposal != Permission != Execution
Configured State != Effective State
Package/Plugin != Domain Capability
Workspace != Settings != Credentials
Transport Identity != Runtime Identity
Model Context != Durable Evidence
Checkpoint != Runtime Identity Authority
Inbound Interaction != Human Continuation Interaction
```

Target mental model:

```text
ApplicationEnvironmentProfile
        ↓
Profile Resolution
        ↓
Effective Runtime Composition
        ↓
Execution Runtime / Execution Boundary
        ↓
Capabilities + Governance + Context
        ↓
Durable Runtime Facts / Checkpoint / Evidence
        ↓
Inspection + Diagnostics + Evaluation
        ↓
Adaptive, Governed Evolution
```

The goal is not to create a universal god-object. Existing semantic domains remain authoritative and must compose through explicit contracts.

### Frozen Execution invariant (platform)

```text
All executable platform work MUST enter through an approved Execution Engine boundary.
```

No Application, API, SDK, MCP/ACP adapter, Agent, Decision System, Scheduler, background worker, delegation mechanism, provider, integration, plugin, diagnostics remediation path, or orchestration subsystem may establish an alternate legal platform execution path.

**Nexus invariant:**

```text
Nexus = private/internal orchestration implementation inside the Execution Engine strategy layer.
```

Nexus is not a public execution contract, platform execution authority, public provider integration surface, alternative execution engine, or generic application entry point. Cross-domain consumers must bind to Execution-owned stable ports where they exist.

---

# 2. Canonical ownership decisions

## 2.1 Application environment authority

`ApplicationEnvironmentProfile` remains the only Tier-3 environment composition authority.

Do not introduce a peer `HarnessProfile` or any other second environment authority.

Allowed additions:

- `ProfileResolution` typed evidence,
- immutable effective snapshots/revisions,
- typed deltas/overlays as inputs,
- read-only runtime projections,
- provenance and semantic diff,
- inspection and explanation APIs.

An overlay, read model, preset, inspector, or effective view is never an independent configuration authority.

## 2.2 Domain ownership remains distributed

- **Execution Engine (UER)** owns execution lifecycle, execution identity, admission coordination, strategy routing, retry/recovery/checkpoint semantics on canonical paths, and execution-tree runtime semantics (**frozen foundation** — see §1).
- **Nexus** implements private orchestration topology execution **inside** the Execution strategy layer; it does not mint root identity, own public execution contracts, or replace UER admission.
- **Decision System** owns decision semantics and authoritative decision lifecycle outcomes; it is a semantic capability **hosted by** Execution, not a second runtime. Council is a Decision Strategy, not scheduler/runtime authority.
- Governance owns policy, authority, approval, and meaningful-side-effect authorization decisions.
- Budget owns allowance, reservation, consumption, release, and enforcement semantics.
- Tools own executable tool contracts and ToolRuntime semantics.
- Skills own capability composition; instructional skills remain distinct.
- Context Engineering owns model-facing context assembly.
- UCL owns durable context lifecycle coordination where applicable.
- Memory owns persistent memory semantics.
- RAG owns governed retrieval semantics.
- Observability/HOS records canonical platform facts and historical projections.
- **Diagnostics (DIAG)** interprets canonical evidence into `Problem` state; it does not create execution truth or mint execution identity.
- Checkpoint/recovery owns durable restore state, not identity authority.
- Platform Plugins own package/control-plane coordination, not Tool/Skill/RAG/Memory runtime semantics.
- Runtime interaction intake owns inbound interaction normalization; human continuation interaction remains a distinct runtime seam.

## 2.3 No new subsystem without new semantic ownership

Before introducing a new architecture domain, answer:

> Is there a genuinely new responsibility that no existing domain should own?

If not, implement the behavior as a provider, plugin, policy, guard, strategy, hook, adapter, projection, preset, read model, or domain-owned extension.

## 2.4 Provider dependency direction

Canonical dependency direction:

```text
Consumer
  ↓
Domain Contract / Service Definition
  ↓
Provider
```

Consumers must not depend directly on concrete providers when a provider-neutral contract exists or should exist.

## 2.5 Cross-domain ownership matrix (execution-adjacent)

Planning aid only — domain architecture documents remain authoritative.

| Concern | Owner |
| --- | --- |
| execution lifecycle | Execution Engine |
| execution identity | Execution Engine |
| strategy routing | Execution Engine |
| orchestration implementation | private Execution Engine / Nexus |
| decision semantics | Decision System (hosted by Execution) |
| authorization | Governance |
| diagnostic interpretation | Diagnostics |
| canonical execution evidence | Execution / Observability spine (`RuntimeEvent`, HOS) |
| runtime invariant evaluation | **CURRENT (RI-01)** — shared typed runner + domain rule packs (`intergrax/runtime/invariants/`) |
| provider dispatch (delegation) | `DelegatedExecutionProvider` contract under frozen Execution boundary |

---

# 3. Mandatory architectural invariants

These invariants must be reflected in canonical documentation, code, conformance tests, runtime diagnostics, and Scenario Proofs where applicable.

1. **INV-1 — One environment composition authority**  
   `ApplicationEnvironmentProfile` is the only Tier-3 environment composition authority.

2. **INV-2 — Configured is not effective**  
   `CONFIGURED != EFFECTIVE`.

3. **INV-3 — Effective decisions are explainable**  
   Effective values, permissions, capability availability, context decisions, and strategy decisions have attributable provenance.

4. **INV-4 — Model-visible means reconstructable according to evidence policy**  
   `MODEL_VISIBLE => RECONSTRUCTABLE` through an explicit reconstruction level.

5. **INV-5 — Child authority cannot exceed parent authority**  
   `child_authority ⊆ parent_authority`.

6. **INV-6 — Proposal is not permission**.

7. **INV-7 — Permission is not execution**.

8. **INV-8 — Topology identity is not runtime identity**  
   `NodeId != ExecutionId`.

9. **INV-9 — Agent is not Execution**.

10. **INV-10 — Plugin package is not domain capability**.

11. **INV-11 — Model-context compaction is not evidence deletion**.

12. **INV-12 — Observability records truth; it does not invent execution truth**.

13. **INV-13 — Runtime extensions cannot self-expand authority**.

14. **INV-14 — Temporary capability expires with owner scope unless explicitly promoted**.

15. **INV-15 — Dynamic registration is reversible**.

16. **INV-16 — Meaningful side effects cross fresh governed authorization immediately before the effect**.

17. **INV-17 — Every canonical model call crosses Context Engineering**.

18. **INV-18 — Every canonical tool call crosses ToolRuntime**.

19. **INV-19 — Independently meaningful child work is admitted by UER**.

20. **INV-20 — Canonical runtime boundaries are transport-independent**.

21. **INV-21 — Required causal evidence precedes meaningful work**  
   When durable causal/audit evidence is required to establish an admission, recovery, or side-effect boundary, persistence must succeed before meaningful work begins. Failure fails closed at that boundary.

22. **INV-22 — Profile overlays are inputs, not authorities**.

23. **INV-23 — Consumers depend on provider-neutral contracts**.

24. **INV-24 — Tool and capability authority is monotonic**  
   Downstream scope may narrow upstream authority but may never widen it.

25. **INV-25 — Activation is atomic from the runtime-consumer perspective**.

26. **INV-26 — In-flight Executions are version-pinned**  
   Live reconfiguration must not silently rebind provider/profile/schema semantics of admitted Executions.

27. **INV-27 — Human interaction absence never implies approval**.

28. **INV-28 — Checkpoint is durable state, not identity authority**.

29. **INV-29 — Session/read models are projections where facts already exist canonically**.

30. **INV-30 — Security claims are bounded by a declared threat model and evidence**.

31. **INV-31 — Skill requirement is not host capability grant**  
   A Skill may require a Tool; it must not silently expand host `ToolProfile` availability.

32. **INV-32 — Caller-provided tool scope is narrowing only**  
   An explicit per-call/invoker allow-list must intersect stricter upstream authorities; it must never replace them.

33. **INV-33 — Effective profile revisions are immutable**  
   Reconfiguration produces a new revision; it does not mutate an already bound effective profile in place.

34. **INV-34 — Inbound interaction and execution-to-human continuation remain distinct contracts**.

---

# 4. As-built program status matrix

> **Historical (AFS-W7-05, OD-AF-42 ruling 8, 2026-12-21; [record](../maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md)).** This matrix is a historical planning baseline and is not freeze scope: its non-closed rows are not requirements of the freeze and are not counted against it. Count checked against this tree: 37 rows (A to AI, DS, DIAG); 6 count as closed (A, I, N, Y, DS, DIAG) and 31 do not; criterion: a row counts as closed only if its status names CLOSED, FROZEN, QUALIFIED or ENTERPRISE and names none of PARTIAL, GAP, TARGET or OPTIONAL. Row AF ("FROZEN / PARTIAL") therefore counts as not closed and is one of the 31. The ruling names 32 non-closed rows; that was the count before row N was changed to CLOSED (RI-01), and the 32 is not restated here. Row N here is the runtime invariant service, not row N (agent / multi-agent) of the HARNESS-FINAL scorecard. The note changes no row and is not evidence for any row.

| ID | Initiative | As-built status | Canonical owner / existing area | Change type |
|---|---|---|---|---|
| A | Unified Execution convergence | **FROZEN / ENTERPRISE** | UER / UEA | adoption audits + conformance only |
| B | Profile resolution and effective composition | PARTIAL | Applications / environment profile | consolidation + DX |
| C | Runtime inspection and explanation | GAP / PARTIAL | read models over canonical facts | new read-model + DX |
| D | Reconstructable model execution | PARTIAL | CE + HOS + UER evidence | hardening |
| E | Context provider convergence | **CURRENT / PARTIAL** | Context Engineering | lifecycle/provenance hardening |
| F | Canonical ToolRuntime pipeline | CURRENT / PARTIAL | Tools / ToolRuntime | safety + convergence |
| G | Runtime credentials and secret references | PARTIAL | security/secrets/integrations | provider seam + late resolution |
| H | Execution sandbox and isolation | CURRENT / PARTIAL | runtime sandbox + security + execution | convergence |
| I | Subagent and external-agent providers | **CLOSED / ENTERPRISE QUALIFIED** (delegated provider plane P2.1) | `DelegatedExecutionProvider` + UER | **P2.1 CLOSED** on ``6fbccd65813bb8eb2e2056f0e636758ef00592d0``; subprocess provider qualified; optional follow-on adoption slices (remote/ACP) are new integration work, not plane gaps |
| J | Background Execution control | CURRENT / PARTIAL | Background Tasks + UER | convergence + DX |
| K | Verified external event intake | PARTIAL | interactions/integrations + UER | generalization + durability |
| L | Artifacts, attachments, spill | PARTIAL | artifacts/storage + CE + tools | consolidation |
| M | Context compaction and retention | PARTIAL / TARGET | CE/UCL/token optimization | hardening |
| N | Runtime invariant service | **CLOSED** (RI-01; as-built: `intergrax/runtime/invariants/`, see "As-built (RI-01 CLOSED)") | domain checks + diagnostics | shared runner, domain-owned rules (delivered) |
| O | Dynamic orchestration | **PARTIAL** (topology exec) / **TARGET** (governed live reconfig) | Execution strategy / Nexus (private) + Governance | fan-out/fan-in/recovery shipped; proposal/governance path open |
| P | Capability Skills + Instruction Skills | CURRENT / PARTIAL / GAP | Skills + CE | safety fixes + instructional type |
| Q | Dynamic/reversible runtime registration | PARTIAL | Platform Plugins + domain registries | scoped runtime lifecycle only |
| R | Governance UX and permission presets | CURRENT / PARTIAL | Governance/HITL/ToolRuntime/sandbox | DX + hardening |
| S | Workspace/settings/credentials separation | PARTIAL | applications/workspace/security | semantic cleanup |
| T | Feedback/goals/plans/work-state | PARTIAL / OPTIONAL | collaboration/evaluation/AHI | scenario-driven |
| U | Scheduling convergence | PARTIAL | scheduler/intake + UER | convergence |
| V | Process/filesystem/terminal/code providers | PARTIAL / OPTIONAL | tools/execution providers | provider-first |
| W | SDK/API/ACP/MCP/host convergence | PARTIAL | host/application boundaries + UER | convergence |
| X | Generated architecture/capability metadata | PARTIAL | tooling/control plane | automation |
| Y | Documentation architecture synchronization | **CLOSED** (Y1–Y5, 2026-09-14) | documentation canon | — |
| Z | Security/trust/supply-chain hardening | PARTIAL | security/governance/plugins | hardening |
| AA | Memory and RAG hardening | CURRENT / PARTIAL | Memory + RAG + CE | hardening |
| AB | AHI expansion | CURRENT / PARTIAL | AHI + Evaluation/HOS | controlled expansion |
| AC | Governed Runtime Evolution | GAP / LATE TARGET | sandbox + UER + Governance + Plugins + AHI | strategic capability |
| AD | Test and qualification infrastructure | PARTIAL | test-support + qualification + proofs | hardening |
| AE | Developer/operator experience | PARTIAL | CLI/docs/inspection | DX |
| AF | Checkpoint, durability, and recovery convergence | **FROZEN / PARTIAL** | NPSC-5E recovery plane + UER | consumer/adoption gaps; plane frozen |
| AG | Effective capability health/readiness | GAP / PARTIAL | operational projection over domain facts | read-model + lifecycle |
| AH | Controlled live composition reconfiguration | GAP / TARGET | ProfileResolution + lifecycle + UER | later controlled reconfiguration |
| AI | Human continuation interaction seam | PARTIAL | Governance/HITL/host interaction | convergence |
| DS | Decision System (cross-cutting) | **CURRENT / QUALIFIED** | Decision capability hosted by Execution | integration/adoption hardening, not second runtime |
| DIAG | Central Diagnostics (cross-cutting) | **CURRENT / ENTERPRISE** | `intergrax/runtime/diagnostics` | adoption matrix + bounded read paths; not Runtime Invariant Service |

This matrix is a planning baseline, not a permanent truth. Revalidate against `development` HEAD before implementation.

---

# 5. Initiative A — Unified Execution Runtime (frozen foundation)

## Verdict (HARNESS-REBASE-EE1 @ `a189282b…`)

**Status: FROZEN / ENTERPRISE — sole canonical execution authority.**

Enterprise freeze and post-freeze gap audit confirm: frozen contracts, single identity/lifecycle owner, architecture bypass gates, and qualification closure (NPSC-3C through EE-FINAL; recovery plane NPSC-5E Final). **Do not treat Initiative A as a greenfield convergence or reimplementation program.**

Evidence anchors (code + gates):

- identity mint: `intergrax/runtime/execution/identity_authority.py` + `test_execution_identity_single_authority_gate`
- lifecycle/admission: `ExecutionRuntime`, `ExecutionBoundary`, `HostTaskExecutionPort`
- strategy routing: `StrategyExecutionRouter` (Nexus only behind orchestration strategy)
- bypass protection: `test_ee_final_arch_zero_execution_bypass.py`, `test_platform_execution_unification_u5_final_zero_bypass.py`, `EXECUTION_ENGINE_POST_FREEZE_EXHAUSTIVE_GAP_AUDIT.md` (supported bypass **0** on inventory)
- retry/recovery/checkpoint: NPSC-5E Final recovery plane freeze

Residual **non-foundation** work (other initiatives / adoption tasks):

1. Consumer adoption audits (hosts, agents, SDK surfaces) — prefer Execution-owned ports over Nexus types.
2. Conformance re-verification when touching ingress adapters (no production changes to frozen `intergrax/runtime/execution/` without architectural reopening).
3. Documented residual intake debt (e.g. `task_run_bridge.mint_intake_execution_identity`) — track under adoption/hardening, not “finish UER convergence.”
4. Execution Environment semantics, neutral Result ABI leaks, and extended budget dimensions — bounded hardening only.
5. Explicitly reopened architecture work only via qualification-gated reopening — not harness roadmap default.

**Acceptance:** Initiative A is **closed as a foundation**. New execution features compose through the frozen boundary.

---

# 6. Initiative B — Profile resolution and effective composition

1. Preserve `ApplicationEnvironmentProfile` as the sole Tier-3 composition authority.
2. Define canonical resolution order:
   platform defaults → product/distribution → application → agent delta → Run/Task delta → Execution delta.
3. Model every overlay as a typed delta submitted to `ProfileResolution`.
4. Record:
   - input layer revisions,
   - overrides,
   - rejected overrides,
   - authority clamps,
   - dependency failures,
   - warnings,
   - degraded capabilities.
5. Separate configured/requested state from effective state.
6. Bind a durable effective profile revision/fingerprint to every relevant Run/Execution.
7. Add semantic profile diff across tools, model routing, policy, sandbox, CE, orchestration, providers, and credentials references.
8. Validate dependencies such as Skill → Tool → Integration → Credential → Provider.
9. Required dependency failure = fail before execution.
10. Optional dependency failure = explicit degraded capability, never silent fallback.
11. Presets expand to canonical profile/policy semantics and never grant authority.
12. Audit legacy flat/wire compatibility accessors and remove unjustified compatibility surfaces after consumer audit.
13. Never mutate an effective profile in place; produce revision N+1.

---

# 7. Initiative C — Runtime inspection and explanation

Create one programmatic read-model API consumed by CLI, web, SDK, diagnostics, and future hosts.

It must expose:

- configured vs effective environment,
- effective profile revision,
- agent model/tools/skills/context/memory/authority/budgets,
- Execution identity/tree/state/strategy/children,
- model requests,
- tool calls,
- approvals/HITL,
- evidence references,
- tool registration/availability/visibility/selectability/executability/authorization,
- skill version/resolution/provenance,
- context inclusion/exclusion decisions and token cost,
- capability dependency graph,
- effective capability health/readiness.

It must answer:

- Why is this tool unavailable?
- Which authority narrowed it?
- Why was approval required?
- Why did this profile value win?
- Why was a context fragment included/excluded?
- Which provider/version is this Execution pinned to?
- Why was this strategy selected?
- Which invariant failed?

Inspection is a projection only. It may not mint canonical identities or create truth.

---

# 8. Initiative D — Reconstructable model execution

`LLM_CALL` telemetry is not sufficient by itself.

Introduce canonical model-request evidence linked to Execution.

Required fields/relations:

- `ModelRequestId`,
- `ExecutionId`,
- exact model/provider/route,
- provider/model revision where available,
- prompt/system revision,
- tool-schema-set revision,
- effective profile revision,
- context decision snapshot/provenance,
- sampling/runtime parameters,
- artifact references for large content,
- result identity,
- compaction lineage,
- retention/redaction events.

Three reconstruction levels:

1. **Exact** — exact model-visible payload can be reconstructed.
2. **Referential** — exact content is recoverable through immutable authorized artifact/reference.
3. **Structural provenance** — content was legitimately deleted/redacted, but source identity/hash/revision/reason/retention event remain.

Every request declares which level is promised and must satisfy it.

---

# 9. Initiative E — Context Engineering provider convergence

## Current reality

`ContextProvider`-style contracts and providers already exist. Workspace, session, tool-output, and other sources already feed canonical CE paths.

Therefore do **not** create a second provider abstraction.

Remaining work:

1. Converge all canonical model calls through CE.
2. Audit provider lifecycle and hot-refresh semantics.
3. Define fragment lifetime and replacement semantics.
4. Preserve source identity, version, hash, trust, freshness, policy decision, and inclusion/exclusion reason.
5. Add lazy activation for expensive instruction/context sources where useful.
6. Preserve mandatory fragments under all degradation/compaction strategies.
7. Make cache-aware/context-cost decisions attributable.
8. Add model-safe capability/context introspection without leaking secret/internal-only metadata.
9. Ensure Memory/RAG/Tools never bypass CE to inject model-visible content.

---

# 10. Initiative F — Canonical ToolRuntime pipeline

Preserve ToolRuntime as the execution authority for tools.

Canonical pipeline should converge around:

```text
resolve tool
→ effective permission intersection
→ validate input
→ pre-execute policy/guards
→ fresh meaningful-side-effect authorization when applicable
→ wrappers (timeout/cancel/retry/concurrency)
→ execute
→ authoritative typed result
→ post-execute
→ finalize model/user presentation
→ evidence
```

Required hardening:

- structured result ABI,
- structured errors (`error_id`, class, origin, retryability, user-safe message, diagnostic ref, cause),
- real timeout/cancellation semantics,
- parallel-safe/exclusive hints,
- nested invocation lineage,
- cost/resource attribution,
- removal/routing of private tool loops,
- small guard plugins/hooks for repeat-call/runaway/deadline behavior.

## P0-SAFETY-1 — Tool Authority Intersection Integrity

Current code path must be corrected so explicit caller/invoker allow-lists cannot override stricter `RuntimePolicyBundle.tool_access` or other upstream authority.

Required semantic rule:

```text
effective tool scope =
host availability
∩ agent/skill requirements
∩ runtime policy
∩ modality/plan narrowing
∩ invoker scope
∩ per-call narrowing
```

No downstream list may widen upstream permission.

**Acceptance:** regression tests prove explicit caller lists only narrow.

---

# 11. Initiative G — Runtime credentials and secret references

Preserve existing `SecretsStore` and provider integrations.

Add/converge the runtime credential layer around references, not raw secret values:

- `CredentialRef`,
- provider-neutral credential resolution,
- late/per-operation resolution,
- tenant/workspace ownership,
- Execution-scoped exposure,
- no model visibility by default,
- redacted logs/evidence,
- rotation applied to subsequent operations without mutating historical meaning,
- human/OAuth authorization flows,
- credential access evidence,
- expiry/revocation behavior,
- compatibility with sandbox/network policy.

Do not build a second secret store.

---

# 12. Initiative H — Execution sandbox and isolation convergence

## Current reality

Intergrax already has runtime sandbox models, manager/session, host wiring, sandbox integrations, sandbox tools, and CodeCraft sandbox resolution.

Goal is convergence into one Execution-facing isolation model.

Required work:

1. Define `ExecutionSandbox` / `ExecutionEnvironment` as provider-neutral runtime contract/projection.
2. Standard presets such as read-only, workspace-write, and explicitly privileged modes.
3. Bind filesystem, process, network, credential, workspace, and resource policies.
4. Scope sandbox lifetime to Execution/subtree where appropriate.
5. Support one-shot governed escalation.
6. Make effective isolation inspectable.
7. Allow local/container/remote/microVM providers without forcing feature parity.
8. Fail closed when requested isolation cannot be established.

Do not rebuild existing sandbox providers solely for parity.

---

# 13. Initiative I — Subagent and external-agent providers

## Current reality

**P2.1-S1 — `DelegatedExecutionProvider` contracts + `LocalDelegatedExecutionProvider` = CLOSED.**

**P2.1-S2A — production adoption via `DelegatedExecutionService` + child `ExecutionBoundary` dispatch = CLOSED** (CREATE/DELEGATE path only).

**P2.1-S2B — capability-gated provider-native cancel/interrupt control propagation = CLOSED** (control plane only; canonical Execution lifecycle unchanged).

**P2.1-S2B-C1 — invocation binding correlation contract = CLOSED** (platform-owned ``DelegatedExecutionInvocationBinding``; control consumes platform-issued binding only).

**P2.1-S2B-C2 — authoritative S2A invocation binding issuance = CLOSED** (Execution-owned dispatch enriches outcomes with platform-issued ``DelegatedExecutionInvocationBinding``; no durable registry).

**P2.1-S2B-C3 — provider-supplied binding rejection = CLOSED** (provider ``execute`` outcomes MUST NOT carry ``invocation_binding``; fail-closed at S2A gate + enrichment helper).

**P2.1-S2B-C4 — provider evidence sanitization on contract violation = CLOSED** (``OUTCOME_CONTRACT_MISMATCH`` drops unvalidated ``provider_invocation`` / ``provider_outcome`` / ``invocation_binding`` / ``result``; platform-owned failure only).

**P2.1-S2B = CLOSED** (S2A adoption + S2B control + C1 correlation + C2 authoritative binding issuance + C3 platform binding ownership + C4 contract-violation evidence sanitization).

**P2.1-S2C1 — durable delegated invocation correlation foundation = CLOSED** (platform ``DelegatedInvocationCorrelationStore`` + persistence after platform-issued binding; lookup by child ``ExecutionId``; explicit ``DelegatedInvocationCorrelationDurabilityPolicy`` via ``ApplicationEnvironmentProfile`` / composition — no silent non-durable fallback in production).

**P2.1-S2C1-C1 — correlation failure normalization and explicit durability policy = CLOSED** (all post-dispatch correlation persistence/conflict/integrity errors normalize to typed ``PLATFORM_FAILURE``; validated provider evidence preserved; required durability fails composition when durable store missing).

**P2.1-S2C2-C1 — durable control truthfulness, typed correlation failures and resolver ABI hardening = CLOSED** (no synthetic binding/identity on lookup failure; ``DelegatedInvocationCorrelationNotFoundError``; platform-owned failure messages; ``DelegatedExecutionDurableControlOutcome``; ``DelegatedExecutionProviderHandle`` resolver ABI without ``Any``).

**P2.1-S2C2 — provider-neutral delegated status read model and durable lookup = CLOSED** (``ExecutionId`` → durable ``DelegatedInvocationCorrelationLookup`` → ``DelegatedExecutionStatusProvider`` → typed ``DelegatedExecutionStatusView``; ``supports_status_read`` capability; durable ``apply_control_by_execution_id`` reuses S2B control core).

**P2.1-S2C3 — delegated operation list and query read model = CLOSED** (``DelegatedExecutionQueryPort`` → ``DelegatedExecutionQueryService`` → ``DelegatedInvocationCorrelationQueryStore``; typed ``DelegatedInvocationCorrelationQuery`` + ``DelegatedExecutionCorrelationView``; bounded opaque keyset pagination over persisted correlation facts only — no provider calls, no lifecycle mutation).

**P2.1-S2C3-C1 — bounded query scaling, backend continuation and legacy correlation compatibility = CLOSED** (hard per-page ``DocumentStore`` scan budget; ``DelegatedInvocationCorrelationQueryStorePage`` with backend continuation; HMAC authenticated delegated query cursors; legacy correlation discoverability via decoded-record filters + optional ``backfill_correlation_document_query_index``).

**P2.1-S2C3-C2 — bounded resumable legacy correlation query-index backfill = CLOSED** (``DelegatedCorrelationQueryIndexBackfillRequest`` / ``DelegatedCorrelationQueryIndexBackfillPage``; one call = one backend scan window bounded by ``scan_limit`` inspected rows; raw ``DocumentStore`` continuation cursor; no query-path writes).

**P2.1-S2C3 = CLOSED** (S2C3 read model + C1 query scaling + C2 maintenance backfill).

**P2.1-S2C4 — durable delegated reattachment boundary = CLOSED** (``ExecutionId`` → durable ``DelegatedInvocationCorrelationLookup`` → ``DelegatedExecutionReattachmentProvider`` → typed ``DelegatedExecutionContinuationOutcome``; ``supports_reattachment`` capability; pure provider-plane reattachment without identity minting, correlation mutation, lifecycle transition, or automatic retry).

**P2.1-S2C = CLOSED / ENTERPRISE QUALIFIED** (P2.1-S2C-Q1 on development ``d1e18296bff0f3ad5e006f355dcfad256c1c2a6a``: full regression certification of durable correlation, status, control, query, legacy backfill, reattachment; 336 passed / 0 failed / 0 errors; collection PASS on required delegated suite + canonical execution continuation gates; architecture invariant audit PASS).

**P2.1-S2C qualification evidence:** ``.tmp/session/P2.1-S2C-Q1/regression.log`` (session-local; not committed).

**P2.1-S2 delegated provider plane = CLOSED / ENTERPRISE QUALIFIED** (S2A–S2D-C2 + P2.1 closeout; optional additional provider **integrations** remain product backlog, not open plane defects).

**P2.1-S2D — real external delegated provider production qualification = CLOSED** (provider seam production-qualified against ``subprocess_delegated_execution``; P2.1-S2D-C2 trust-boundary hardening: provider explicit ERROR ≠ transport; observation correlation from worker evidence only; fail-closed mismatch/spoof; evidence: ``tests/unit/runtime/execution/test_delegated_execution_subprocess_provider_s2d.py`` + S2C regression suite).

**P2.1-S2D qualified provider:** ``subprocess_delegated_execution`` — ``SubprocessDelegatedExecutionProvider`` (``provider_version=1.0.0``).

**P2.1-S2D qualification SHA:** ``878f0ca88f6a6fbcec3c826f76b1d5c1724099f0`` (P2.1-S2D-C2).

**P2.1-S2D qualified capabilities:** execute, status, cancel, reattachment. **Unsupported:** pause, resume, interrupt, streaming.

**P2.1-S2D qualification evidence:** ``.tmp/session/P2.1-S2D-C2/regression.log`` (session-local; not committed).

**P2.1-S2D-C1 — required durability, process-local state loss and restart recovery = CLOSED** (``DurabilityMode.REQUIRED`` + durable ``DelegatedInvocationCorrelationStore``; fresh platform services operate on ``ExecutionId`` + durable correlation only).

**P2.1-S2D-C2 — subprocess provider observation trust boundary = CLOSED** (qualification SHA ``878f0ca88f6a6fbcec3c826f76b1d5c1724099f0``; provider explicit ERROR ≠ transport; correlation proof from worker evidence only; fail-closed spoof/mismatch).

**P2.1 = CLOSED / ENTERPRISE QUALIFIED** (final delegated-provider plane closeout on development ``6fbccd65813bb8eb2e2056f0e636758ef00592d0``: execution-governed adoption via ``ChildExecutionRunner`` + ``ExecutionBoundary``; durable immutable ``ExecutionId`` ↔ ``ProviderInvocation`` correlation; provider-neutral status/control/query/reattachment; ``SubprocessDelegatedExecutionProvider`` production-qualified across process + TCP boundaries; no canonical identity/lifecycle authority for providers; no automatic retry on ambiguous outcomes; replaceable provider/resolver/store seams; architecture invariant audit PASS).

**P2.1 enterprise qualification SHA:** ``6fbccd65813bb8eb2e2056f0e636758ef00592d0``.

**P2.1 qualified provider:** ``subprocess_delegated_execution`` — ``SubprocessDelegatedExecutionProvider`` (``provider_version=1.0.0``).

**P2.1 key invariants:** execution-owned canonical identity; child authority ⊆ parent; durable correlation source of truth (immutable on status/control/query/reattach); provider observations untrusted; reattachment ≠ retry; no global mutable registries; no Nexus/vendor leakage in stable delegated contracts.

**P2.1 closeout regression evidence:** ``.tmp/session/P2.1-Closeout/regression.log`` (438 passed, 1 skipped, 0 failed, 0 errors; 439 collected; session-local; not committed).

Tests: `tests/unit/runtime/execution/test_delegated_execution_provider.py`, `tests/unit/runtime/execution/test_delegated_execution_adoption.py`, `tests/unit/runtime/execution/test_delegated_execution_control.py`, `tests/unit/runtime/execution/test_delegated_execution_invocation_binding_issuance.py`, `tests/unit/runtime/execution/test_delegated_invocation_correlation_durability.py`, `tests/unit/runtime/execution/test_delegated_execution_status.py`, `tests/unit/runtime/execution/test_delegated_execution_query.py`, `tests/unit/runtime/execution/test_delegated_execution_continuation.py`, `tests/unit/runtime/architecture/test_mp4r3_execution_continuation_integration_gates.py`, `tests/unit/runtime/execution/continuation/test_gr5_r5_restart_exact_identity.py`, `tests/unit/runtime/execution/test_delegated_execution_subprocess_provider_s2d.py`

## Remaining work (P2.1-S2 — adoption slices after S2A, not new seam)

Integrate external/subagent providers **through the frozen Execution Engine boundary** (child Execution admission, authority/budget inheritance). Do **not** route public delegation through Nexus APIs or Nexus-specific consumer contracts.

Potential providers:

- Intergrax child agent,
- remote Intergrax worker,
- ACP agent,
- external coding-agent provider,
- vendor agent SDK,
- remote service agent.

Every delegated work unit that is independently meaningful becomes a child Execution and inherits/narrows:

- authority,
- budget,
- workspace scope,
- credential scope,
- sandbox/environment policy,
- cancellation,
- evidence requirements.

Support:

- create/delegate,
- follow-up/continuation,
- interrupt/cancel,
- list/status,
- completion notification.

External provider convenience must not bypass UER/Governance/Evidence.

---

# 14. Initiative J — Background Execution control surface

Background Tasks already exist. Do not create a second Job runtime.

Converge existing background work with final UER semantics:

- owner Execution/session/workspace fencing,
- non-blocking submit,
- list/status/wait/cancel,
- completion notification,
- durable detached semantics where supported,
- transport redelivery mapped to same logical Execution where appropriate,
- canonical cancellation and recovery,
- causal evidence before worker handler execution where required.

---

# 15. Initiative K — Verified external event intake

Generalize authenticated external events into canonical governed work:

```text
provider event
→ authenticate/verify
→ normalize
→ tenant/workspace resolve
→ dedup/idempotency
→ durable receipt/delivery state
→ policy/admission
→ Task/Execution
→ evidence
```

Required:

- replay protection,
- stable event identity,
- durable delivery semantics,
- retry/dead-letter strategy where applicable,
- no direct session-only execution dependency,
- safe crash/redelivery behavior,
- explicit relationship to AF recovery semantics.

---

# 16. Initiative L — Artifacts, attachments, and large-output spill

Consolidate around durable artifact identity rather than a separate context system.

Required:

- artifact ID/version,
- owner/tenant/workspace scope,
- producer Execution/tool/model identity,
- MIME/schema metadata,
- provenance/hash,
- retention policy,
- user-visible vs model-visible projection,
- large tool-output spill,
- bounded preview + locator,
- later read/search access,
- lineage across compaction and reconstruction.

Invariant:

> Artifact existence does not imply model-context inclusion.

---

# 17. Initiative M — Context compaction and retention

Implement/converge automatic and manual compaction under CE/UCL ownership.

Order of preference:

1. remove redundant representation,
2. prune/spill old tool output,
3. preserve durable artifact locator,
4. summarize conversation/work state with lineage,
5. degrade only within declared CE policy.

Protect:

- system/policy instructions,
- active approvals/constraints,
- mandatory context fragments,
- unresolved work state,
- reconstruction lineage.

Compaction never deletes audit/evidence merely to reduce model tokens.

---

# 18. Initiative N — Runtime invariant service

Rules remain domain-owned; execution is shared.

**As-built (RI-01 CLOSED):** Shared `RuntimeInvariantService` + typed contracts (`intergrax/contracts/runtime_invariants.py`) execute domain-owned rule packs with deterministic reports. Diagnostics remains a separate consumer plane — it may project RI reports but does not own invariant meaning.

Qualification: [`RUNTIME_INVARIANT_SERVICE_RI01_QUALIFICATION.md`](../maintainers/qualification/RUNTIME_INVARIANT_SERVICE_RI01_QUALIFICATION.md).

Further work: broader invariant catalog adoption, diagnostics/CI consumers, and domain pack expansion — not a second runner.

Each invariant has:

- stable ID,
- owner,
- severity,
- applicable scope,
- runtime/CI enablement,
- evidence references,
- remediation guidance.

Initial critical invariants include:

- model-visible reconstructability,
- child authority ≤ parent,
- tool permission monotonicity,
- Skill cannot expand host ToolProfile,
- side effect has fresh authorization,
- RuntimeEvent has ExecutionId,
- effective profile revision exists,
- checkpoint identity consistent with UER,
- required causal evidence persisted before work.

Do not create a central business-policy engine.

---

# 19. Initiative O — Dynamic orchestration

## Shipped (execution topology — not governed live reconfiguration)

Bounded dynamic topology execution is **implemented and qualified** on canonical paths (separate from Initiative AH live composition reconfiguration):

- canonical topology submission (`orchestration_topology_submission.py`),
- bounded fan-out / deterministic fan-in (NPSC-5B qualification),
- child Execution per slot,
- partial failure preservation and partial recovery (NPSC-5E R3 / recovery plane freeze).

Nexus executes accepted topology **as private orchestration inside Execution strategy routing**; it is not the public integration surface.

## Remaining (governed proposal / mutation path)

Flow still **TARGET** for model/agent-driven **governed** topology change:

```text
model/agent proposes topology
→ parse typed proposal
→ static validation
→ capability/dependency checks
→ governance/authority checks
→ budget checks
→ accept/reject
→ accepted topology
→ Execution strategy → Nexus (private)
→ child Executions via UER
```

Proposal identity and accepted topology identity must be distinct. No model-generated topology executes directly without governance acceptance.

Do not equate **dynamic topology execution** with **versioned live architecture reconfiguration** (Initiative AH).

---

# 20. Initiative P — Capability Skills + Instruction Skills

## Current Capability Skills

Preserve existing deterministic Skill model, resolver, catalog, registry, bundles, dependencies, tool requirements, imports, and AHI recommendation semantics.

Specific hardening items:

1. Resolve version identity ambiguity.
2. Persist/retain `ResolvedSkillPack` provenance with effective agent/runtime revision.
3. Make prompt bridge consumption explicit and canonical where needed.
4. Make policy fragment bridge consumption explicit and canonical where needed.
5. Preserve deterministic no-LLM capability resolution.

## P0-SAFETY-2 — Skill Authority Integrity

Current Tier-3 wiring must not allow Skill requirements to silently expand host ToolProfile availability.

Target:

```text
Skill requires Tool X
        ↓
Host ToolProfile contains X?
   YES → eligible for later policy narrowing
   NO  → fail/degraded diagnostic
```

Never:

```text
Skill requires X
→ silently add X to host capability availability
```

## Instruction Skills

Add a distinct task-instruction abstraction for reusable instructions/playbooks that can be:

- discovered,
- indexed by short metadata,
- lazily loaded,
- versioned,
- workspace/application scoped,
- hot-refreshed where safe,
- included through CE.

Instruction Skills cannot grant Tool/Integration/credential authority.

---

# 21. Initiative Q — Dynamic and reversible runtime registration

The Platform Plugins implementation program is already closed at the package/control-plane layer and must **not** be reopened as a global plugin-engine rewrite.

This initiative applies only to runtime-scoped dynamic registration and remaining lifecycle/Protocol-v2 hardening.

Required runtime semantics:

```text
register
→ validate
→ stage
→ activate
→ inspect
→ deactivate
→ unregister
```

Requirements:

- reversible registration handles,
- rollback on partial activation failure,
- execution/run/session/workspace ownership,
- version coexistence,
- compatibility validation,
- conflict detection,
- in-flight Execution pinning,
- draining old versions,
- no self-expansion of authority.

Platform Plugins remain trusted in-process deployed packages; runtime-generated temporary extensions use a different bounded lifecycle until explicitly promoted.

---

# 22. Initiative R — Governance UX and permission presets

Preserve deep governance semantics while making them easier to operate.

Provide ergonomic presets that compose:

- Tool access,
- sandbox isolation,
- filesystem/network constraints,
- credential exposure,
- approval policy,
- external-effect restrictions.

Examples:

- read-only,
- workspace-write,
- governed-network,
- restricted-side-effect,
- explicitly privileged.

Presets are configuration shortcuts only; they never bypass canonical Governance/ToolRuntime enforcement.

---

# 23. Initiative S — Workspace, Settings, Credentials separation

Keep three different concepts:

- **Workspace** — runtime/project boundary containing files, instructions, artifacts, source bindings, configuration references.
- **Settings** — user/operator preferences and non-secret behavior configuration.
- **Credentials** — secret-bearing authorization resources and references.

Do not collapse them into one profile blob.

Execution obtains an effective scoped projection through ProfileResolution/runtime composition.

---

# 24. Initiative T — Feedback, goals, plans, and work-state

Do not create architecture simply because a state type is fashionable.

Implement only concrete scenario-driven collaboration state.

Useful canonical path:

```text
human/system feedback
→ typed feedback artifact
→ Evaluation
→ HOS evidence
→ optional AHI proposal input
```

Goals/plans/todos are work-state artifacts, not authority.

---

# 25. Initiative U — Scheduling convergence

Schedule definitions are admission sources, not a second execution lifecycle.

```text
Schedule
→ trigger
→ Task/Execution admission
→ UER
```

Required:

- durable schedule identity,
- owner/workspace scope,
- recurrence,
- pause/cancel,
- policy/authority evaluation,
- deduplication/idempotency,
- evidence,
- bounded retry semantics.

---

# 26. Initiative V — Process, filesystem, terminal, and code-runtime providers

Provider-first strategy:

- `ProcessProvider`,
- `FilesystemProvider`,
- `TerminalProvider`,
- `CodeRuntimeProvider`.

Implement local backends only where Scenario Proofs justify them. External/remote providers are acceptable if they remain under UER/Governance/Sandbox/Evidence.

Do not enter a feature-parity race for coding-agent subsystems.

---

# 27. Initiative W — SDK/API/ACP/MCP/host convergence

All transports and host adapters must route through the same canonical runtime semantics.

No private:

- execution identity model,
- ToolRuntime,
- policy model,
- CE implementation,
- retry ownership,
- result semantics.

Generate transport/client schemas from canonical contracts where practical.

---

# 28. Initiative X — Generated architecture and capability metadata

Generate and freshness-gate in CI where feasible:

- capability catalog,
- tool catalog,
- skill catalog,
- provider catalog,
- invariant catalog,
- configuration schema,
- dependency/module graph,
- generated API/RPC schemas,
- generated client types,
- compatibility/stability metadata.

Capability descriptors should include:

- ID/kind/version,
- provider,
- dependencies,
- risk/trust/qualification,
- required authority,
- stability (`experimental`, `preview`, `stable`, `deprecated`),
- compatibility range.

---

# 29. Initiative Y — Documentation architecture synchronization

**Status:** **CLOSED** (2026-09-14) — **Y1–Y5 documentation synchronization complete.** **Y1:** frozen Execution CURRENT sync (UEA, UER, `NEXUS_EXECUTION_FLOW.md`, hub registry). **Y2:** Observability + Diagnostics primary hubs. **Y3:** Background Tasks + UER extended satellite + maintainer adoption split. **Y4:** public/community + technical maps, `ARCHITECTURE_OVERVIEW.md`, README execution/decision wording. **Y5:** deep Decision System / Verification / Deliberation maturity + Nexus cross-refs, maintainer verification qualification row, flagship companion alt text, Nexus→Decision neighbor row, P0A Y5 addendum.

**Closed semantics:** **Y1–Y5** reconciled the active authoritative documentation surfaces covered by Initiative Y. **Remaining active authoritative documentation drift (Initiative Y scope):** **NONE**. **Remaining legacy/historical text** in audit addenda, ADR/index phrases, SVG subcaptions, and pre-closeout P0A inventories is **non-authoritative** and does not represent CURRENT platform architecture (new drift after Y closeout is out of Initiative Y scope).

**Historical-only drift (non-blocking):** legacy ADR/index phrases, SVG diagram subcaptions (e.g. deliberation budget line), `PLATFORM_FOUNDATION.md` agent-in-Nexus composition shorthand — not used as CURRENT decision authority.

## Historical P0A re-baseline context (pre-Y1 — audit inventory)

**Historical (EE1 / pre-Y1):** the P0A pair list below scoped **Y1–Y5** work. It is **not** an open backlog after closeout. **OBSERVABILITY.md** and **DIAGNOSTICS.md** primary hubs were re-baselined in **Y2**; UER satellites, Background Tasks, Tools, Skills, public maps, Decision deep docs, and maintainer rows were addressed in **Y3–Y5** per P0A addenda.

## P0A documentation re-baseline (historical inventory — superseded by Y1–Y5)

Historical P0A recorded cases where older CURRENT documentation lagged behind shipped runtime code and enterprise qualification. Initiative Y executed the synchronization process below.

Historical process (pre-closeout):

1. Re-audit current code at HEAD.
2. Update stale CURRENT sections in canonical architecture documents.
3. Preserve TARGET sections where still valid.
4. Mark implemented milestones as CURRENT/DONE rather than asking future sessions to reimplement them.
5. Ensure cross-references do not contradict code reality.

Historical priority document inventory (Y1–Y5 scope — **reconciled**):

- UEA/UER,
- UER satellites,
- [`DECISION_SYSTEM.md`](../architecture/DECISION_SYSTEM.md),
- [`DIAGNOSTICS.md`](../architecture/DIAGNOSTICS.md),
- Nexus **private** orchestration flow (not public execution API),
- Background Tasks,
- Observability,
- Checkpoint/recovery,
- Tools,
- Skills,
- Context Engineering,
- Platform Plugins,
- Governance/HITL.

Historical gate (P0A / pre-Y closeout):

> No implementation session may rely on a canonical CURRENT statement known to conflict with current code.

Initiative Y closeout affirms authoritative surfaces in this inventory were synchronized at Y1–Y5 HEAD evidence; the gate remains a **standing platform rule** for **future** doc/code drift, not unfinished Y work.

---

# 30. Initiative Z — Security, trust, and supply-chain hardening

Cover:

- package trust,
- extension qualification,
- signature/provenance where available,
- credential minimization,
- tenant/workspace isolation,
- safe default profiles,
- explicit threat models,
- adversarial conformance suites,
- authority monotonicity,
- side-effect fencing/idempotency,
- security-safe inspection/redaction.

Avoid absolute claims such as “escape is impossible.” Claims must be bounded to a threat model and accepted evidence.

---

# 31. Initiative AA — Memory and RAG hardening

Preserve existing domain depth.

Focus on convergence and evidence:

- tenant/workspace ownership,
- provenance/citations,
- publication generations,
- versioned retrieval configuration,
- durable source identity,
- retention/forget/tombstone semantics,
- hybrid/hierarchical/graph retrieval qualification,
- policy gates,
- CE-only model projection,
- provider/load evidence,
- reproducible retrieval decisions.

Memory remains source-of-truth lifecycle; vector stores remain retrieval indexes, not truth authority.

---

# 32. Initiative AB — Adaptive Harness Intelligence expansion

Preserve AHI as evidence-driven governed adaptation, not uncontrolled self-modification.

Flow:

```text
evidence
→ HOS/Evaluation
→ AdaptationEngine
→ proposal
→ Governance
→ profile/artifact version
→ shadow
→ canary
→ apply
→ verify
→ keep/rollback
```

Potential artifact families after foundations are proven:

- routing configuration,
- prompt/context policy,
- Skill recommendations,
- budget parameters,
- provider selection,
- workflow proposal heuristics,
- compaction strategy.

Auto-apply remains bounded and policy-controlled.

---

# 33. Initiative AC — Governed Runtime Evolution

**Late P4 only.**

Do not begin before UER, sandbox, credentials, reconstructability, runtime invariants, reversible registration, and recovery are proven.

Flow:

```text
CapabilityGap
→ RuntimeExtensionProposal
→ static validation
→ sandbox build/test
→ invariant suite
→ Governance
→ shadow activation
→ bounded evaluation
→ execution-scoped activation
→ expiry
→ optional explicit promotion / rollback
```

Hard rules:

- generated extension cannot grant itself authority,
- build/test runs in isolation,
- temporary capability is scoped and expiring,
- activation is reversible,
- old in-flight executions remain version-pinned,
- promotion is explicit,
- evidence is durable,
- failure does not mutate canonical package configuration.

A temporary runtime extension is not automatically a Platform Plugin installation.

---

# 34. Initiative AD — Test and qualification infrastructure

Standardize deterministic support for:

- model/provider replay,
- fault injection,
- tool timeout/cancellation,
- sandbox violations,
- credential absence/rotation,
- event redelivery,
- crash/restart,
- checkpoint resume,
- child authority narrowing,
- budget exhaustion,
- policy/HITL,
- runtime invariant violations,
- extension activation/rollback.

Every high-value architecture invariant needs at least one executable conformance gate.

---

# 35. Initiative AE — Developer and operator experience

Provide simple surfaces over canonical semantics:

- `inspect environment`,
- `inspect execution`,
- `inspect tools`,
- `inspect skills`,
- `inspect context`,
- `inspect health`,
- `explain ...`,
- `doctor`,
- profile dump/diff,
- execution tree view,
- approvals/pending interactions,
- background work controls,
- invariant violations,
- reconstruction/replay links.

DX must consume read models; it must not create parallel runtime logic.

---

# 36. Initiative AF — Checkpoint, durability, and recovery convergence

## Current reality

**NPSC-5E Final — recovery plane (retry R1, checkpoint/resume R2, partial fan-out recovery R3) = FROZEN / PASS.**

Checkpoint/recovery is substantially implemented already:

- `RuntimeCheckpoint` v2,
- `ExecutionTreeSnapshot`,
- root/child Execution entries,
- tree validation/cycle checks,
- execution status,
- historical vs active resume planning,
- completed work adoption/skipping,
- interrupted work resumption,
- UAEP cursor/state,
- graph/node state,
- prior outputs,
- pending decisions,
- pending human request.

Do not rebuild this foundation.

## Remaining audit/closure scope

1. Verify persistent checkpoint store semantics on all canonical paths.
2. Audit budget reservation/consumption recovery.
3. Audit meaningful-side-effect fence/idempotency restoration.
4. Audit transport/delivery cursor recovery.
5. Audit credential reference/lease restoration where applicable.
6. Audit external delegated child recovery.
7. Audit background worker crash/restart semantics.
8. Define checkpoint commit ordering versus meaningful work.
9. Preserve canonical identity ownership on resume.
10. Make retry/redelivery/resume relationships explicit and inspectable.
11. Reuse existing idempotency/fencing primitives; do not invent a generic exactly-once runtime.

Hard distinction:

```text
at-most-once authorization
!= exactly-once external effect
```

Acceptance is bounded by explicit delivery/failure models.

---

# 37. Initiative AG — Effective capability health, readiness, and atomic activation

Implement an operational read-model, not a new semantic authority.

Suggested effective states:

- READY,
- DEGRADED,
- UNAVAILABLE,
- FAILED,
- DRAINING.

Compute from canonical facts such as:

- registration,
- dependency resolution,
- compatibility/qualification,
- provider health,
- credential state,
- sandbox availability,
- policy/authority,
- host support.

Example:

```text
capability: jira.search
registered: yes
configured: yes
qualified: yes
credential: expired
provider: degraded
authorized: yes
effective: UNAVAILABLE
reason: credential unavailable
```

Activation must be staged and atomic from consumers' perspective:

```text
resolve
→ validate
→ stage
→ activate
→ readiness checks
→ commit
```

Failure before commit rolls back staged registrations/effects.

---

# 38. Initiative AH — Controlled live composition reconfiguration

Later-stage capability.

Never mutate an effective profile in place.

Flow:

```text
revision N
→ proposed typed patch
→ authority/dependency validation
→ stage providers/registrations
→ health checks
→ atomic commit revision N+1
→ new Executions bind N+1
→ existing Executions remain pinned to N
→ drain old versions
→ rollback if required
```

Candidate changes:

- model route,
- provider selection,
- context provider activation,
- instruction set,
- permission preset narrowing,
- runtime capability version.

No silent rebind of in-flight Executions.

---

# 39. Initiative AI — Canonical Human Continuation Interaction seam

Existing inbound `InteractionAdapter` normalizes external input into Tasks. Do not overload it as the outbound Human-in-the-Loop contract.

Add/converge a provider-neutral continuation seam for:

- approval,
- question,
- choice,
- clarification,
- credential authorization,
- review.

Conceptual model:

```text
Execution
→ HumanInteractionRequest
→ host/provider
→ human
→ typed response
→ same Execution resumes
```

Hosts may include CLI, web, Slack/Teams, mobile, or API.

If required interaction has no authorized delivery provider:

```text
pause / deny / fail according to policy
```

Never auto-allow.

---

# 40. P0A — As-built re-baseline

**No feature implementation in this phase.**

Purpose: prevent rebuilding shipped runtime and prevent stale docs from directing implementation backward.

Tasks:

1. Freeze starting `development` SHA for the audit.
2. For every P0/P1 initiative classify every sub-item:
   - DONE,
   - PARTIAL,
   - GAP,
   - DO NOT DO.
3. Cite concrete implementation paths/tests.
4. Reconcile UER documentation with shipped:
   - `ExecutionId`,
   - `ExecutionRuntime`,
   - `ExecutionBoundary`,
   - `StrategyExecutionRouter`,
   - `RuntimeEvent.execution_id`,
   - child execution lineage/budget,
   - Execution-tree checkpoint/resume.
5. Reconcile ContextProvider documentation with existing implementation.
6. Reconcile Platform Plugins roadmap-complete status with Q scope.
7. Reconcile Skills CURRENT gaps.
8. Reconcile Tool permission code vs architectural invariant.
9. Reconcile checkpoint CURRENT vs remaining gaps.
10. Update canonical CURRENT sections before code-changing implementation sessions.
11. Preserve TARGET sections that remain valid.

### P0A exit gate

- current code and canonical CURRENT docs no longer materially contradict each other in the areas this program will modify;
- every P0B/P0C task has an evidence-backed CURRENT/PARTIAL/GAP classification;
- no task asks Cursor/implementers to rebuild an already shipped foundation.

---

# 41. P0B — Safety and authority closure

Complete before adding stronger dynamic capability surfaces.

1. **P0-SAFETY-1 Tool Authority Intersection Integrity**.
2. **P0-SAFETY-2 Skill Authority Integrity**.
3. Child authority monotonicity gates.
4. Meaningful-side-effect fresh authorization integrity.
5. Required-causal-evidence-before-work gates.
6. Credential resolution/exposure boundary audit.
7. Sandbox/isolation fail-closed audit.
8. Retry/redelivery authorization semantics audit.
9. Side-effect idempotency/fence integration audit.

### P0B exit gate

No caller, Skill, child Execution, plugin/runtime extension proposal, or host shortcut can expand a stricter upstream capability/authority boundary on canonical tested paths.

---

# 42. P0C — Execution and durability convergence

**Execution Engine foundation:** treated as **FROZEN** after EE1 re-baseline; P0C items below are adoption, durability consumer gaps, and proof — not UER reimplementation.

After P0A/P0B:

1. Finish remaining **consumer** entry-path adoption (illegal bypass removal only where gates fail).
2. Finish Execution Tree queries/cancellation.
3. Finish pause/resume/cancel across supported providers.
4. Complete budget dimensions and child accounting.
5. Complete retry ownership taxonomy.
6. Complete AF durability gaps.
7. Converge background/transport runtime identity.
8. Converge delegated/external provider child execution semantics.
9. Bind effective profile revisions to execution evidence.
10. Establish ModelRequest evidence foundation.
11. Establish Human Interaction continuation foundation for pause/HITL.
12. Establish Runtime Inspection foundation.
13. Establish Runtime Invariant runner foundation.

### P0C exit gate

Representative inference, agentic, orchestration, background, delegated, pause/resume, and crash/recovery flows use the same canonical identity/authority/profile/evidence/checkpoint semantics for the tested scope.

---

# 43. P1 — Composition, inspection, credentials, sandbox, health

**P1 PROGRAM STATUS: CLOSED** (closeout evidence: [`HARNESS_ARCHITECTURE_EVOLUTION_P0A_AS_BUILT_AUDIT.md`](../maintainers/plans/HARNESS_ARCHITECTURE_EVOLUTION_P0A_AS_BUILT_AUDIT.md) §6, HEAD `376c2086fa82107e08e95898332a5850aa9a1e71`)

1. Full ProfileResolution layering and provenance.
2. Effective profile diff/versioning.
3. Capability dependency validation.
4. Runtime Inspection/explain surfaces.
5. Effective capability health/readiness projection.
6. Atomic activation lifecycle.
7. CredentialRef/late resolution.
8. Sandbox/ExecutionEnvironment convergence.
9. Context provider lifecycle/provenance hardening.
10. Skill version/provenance bridge hardening.
11. Governance permission presets.

### P1 exit gate

Profile resolution, revision pinning, capability validation, inspection/health projections, atomic activation, credential references, sandbox narrowing, context-provider lifecycle/provenance, skill version binding, and governance presets are evidenced on `development` with bounded proof suites. Deferred items documented per initiative are non-blocking for P1 runtime invariants.

---

# 44. P2 — Delegation, background UX, event intake, artifacts, compaction

1. **P2.1-S2** — Remaining external/subagent provider **adoption** slices (follow-up/cancel/remote/ACP); **P2.1-S2A CLOSED** — CREATE/DELEGATE through frozen Execution boundary (`DelegatedExecutionService`).
2. Background execution UX/control convergence.
3. Verified external-event intake durability.
4. Artifact/attachment/spill convergence.
5. Context compaction.
6. Scheduling convergence.
7. Host/API/SDK/ACP/MCP convergence.
8. Generated capability/invariant/dependency catalogs.
9. Scenario Proofs for cross-domain runtime claims.

---

# 45. P3 — Dynamic orchestration and controlled reconfiguration

1. Workflow/topology proposal path.
2. Instruction Skills.
3. Dynamic reversible runtime registration.
4. Controlled live composition reconfiguration.
5. Provider version coexistence/draining.
6. Model-safe RuntimeCapabilityView.
7. Feedback/Evaluation bridge expansion.
8. Scenario Proofs for topology/reconfiguration/provider health.

---

# 46. P4 — Governed Runtime Evolution

Only after P0–P3 are proven:

1. CapabilityGap detection.
2. RuntimeExtensionProposal.
3. Static validation.
4. Isolated build/test.
5. Runtime invariant suite.
6. Governance decision.
7. Shadow activation.
8. Evaluation.
9. Execution-scoped activation.
10. Expiry.
11. Explicit promotion/rollback.

---

# 47. Dependency map

```text
P0A AS-BUILT REBASE
        ↓
P0B AUTHORITY / SAFETY
        ↓
P0C EXECUTION + DURABILITY
        ↓
ProfileResolution ───────→ Inspection / Explain
        │                         │
        ├──────────────→ Health / Readiness
        │                         │
        └──────────────→ Atomic Activation
                                  │
UER + Checkpoint + Version Pinning│
        └─────────────────────────┴──→ Live Reconfiguration

Credentials + Sandbox + Governance + UER
        ↓
Delegation / External Providers
        ↓
Dynamic Runtime Registration
        ↓
Governed Runtime Evolution

CE + Artifacts
        ↓
ModelRequest Reconstruction
        ↓
Compaction / Replay / Evaluation

External Event Intake + UER + AF
        ↓
Durable Triggered Work

Feedback + HOS + Evaluation
        ↓
AHI
        ↓
Governed Adaptive Evolution
```

---

# 48. Explicit anti-goals

Do not build unless future evidence overturns the decision:

1. second composition authority beside `ApplicationEnvironmentProfile`,
2. universal plugin API that erases domain semantics,
3. second generic Job runtime beside UER,
4. dynamic workflow execution runtime parallel to Nexus,
5. private Session runtime replacing canonical Memory/Execution/Observability facts,
6. automatic global installation of model-generated code,
7. runtime extensions that widen their own authority,
8. coding-agent feature-parity race for terminal/LSP/code runtime,
9. new subsystem for simple guards/policies,
10. compaction that implies evidence deletion,
11. host-specific ToolRuntime/Governance/CE/Execution semantics,
12. direct RAG/Memory model injection outside CE,
13. plan/goal/todo state granting authority,
14. telemetry sink becoming canonical truth,
15. profile overlay becoming independent authority,
16. checkpoint minting competing execution identity/tree,
17. health/readiness projection deciding business policy,
18. live reconfiguration mutating in-flight Executions,
19. new ContextProvider abstraction parallel to existing CE providers,
20. reopening the completed Platform Plugins program as a universal runtime lifecycle engine,
21. new secret store parallel to `SecretsStore`,
22. rebuilding existing ExecutionId/ExecutionBoundary/Execution Tree foundations.

---

# 49. Scenario Proof program

Each major cross-domain claim requires bounded adversarial proof before strong maturity claims.

1. **Execution identity and lineage**  
   Root/child Executions, retries, cancellation, evidence, checkpoint relations.

2. **Effective composition explainability**  
   Layer resolution, rejected override, authority clamp, dependency degradation, profile diff.

3. **Tool/Skill Authority Safety**  
   Explicit caller scope cannot widen policy; Skill cannot widen host ToolProfile.

4. **Model-request reconstruction**  
   Exact, referential, and structural-provenance cases.

5. **Governed external delegation**  
   External provider under inherited authority/budget/sandbox/credential limits.

6. **Large-output artifact/spill**  
   Bounded context with retrievable full artifact and lineage.

7. **Runtime invariant violation**  
   Deliberate critical violation, detection, attribution, evidence.

8. **External event to governed work**  
   Authenticate, deduplicate, persist causal receipt, admit, execute, recover.

9. **Crash / Resume / Side-effect Safety**  
   Nontrivial Execution Tree, forced crash, restore, preserved lineage, bounded duplicate-effect safety under declared failure model.

10. **Credential + Sandbox Escalation**  
    Read-only start, no secret exposure, human-approved one-shot escalation, scoped use, grant consumption, authority restoration.

11. **Atomic Activation / Provider Replacement**  
    Mid-stage activation failure rolls back; provider v2 activates while v1-bound Executions drain safely.

12. **Governed Runtime Evolution**  
    Capability gap → proposal → isolated tests → governance → shadow → bounded activation → evaluation → expiry/promotion/rollback.

Proof language must name the threat/failure model and must not convert bounded evidence into absolute security claims.

---

# 50. Target user and operator experience

A developer describes high-level intent without manually wiring every subsystem:

```yaml
profile: governed-workspace-agent
model: primary
permissions: workspace
memory: standard
knowledge: enabled
sandbox: workspace-write
```

The platform resolves canonical domain contracts.

The operator can ask:

```text
What is configured?
What is effective?
What is healthy or degraded?
Why is this tool unavailable?
Which authority narrowed it?
Why did this context fragment enter the model?
Why was it excluded?
Which profile value won?
Which policy required approval?
What child Executions were created?
Which credential references were used?
Which provider/version is this Execution pinned to?
Which meaningful side effects occurred?
Can this model request be reconstructed exactly, referentially, or structurally?
What changed between profile revisions?
Which invariant failed?
Can this Execution be resumed safely after a crash?
```

Answers come from canonical state/evidence and read-model projections, not best-effort log interpretation.

---

# 51. Target architecture

```text
USER / APPLICATION / VERIFIED EVENT / SCHEDULE
                 │
                 ▼
       canonical intake/admission
                 │
                 ▼
   ApplicationEnvironmentProfile
        + typed profile deltas
                 │
          ProfileResolution
                 │
                 ▼
      immutable effective revision
                 │
                 ▼
        Execution Runtime
        Execution Boundary
                 │
      ┌──────────┼──────────┐
      │          │          │
  inference   agentic   orchestration
                            │
                           Nexus
                            │
                     child Executions
                 │
   ┌─────────────┼──────────────────────────────┐
   ▼             ▼              ▼              ▼
  CE           Tools          Memory/RAG     Delegation
                 │                              │
             Governance                    child Exec
                 │
       Human continuation when required
                 │
   └─────────────┴──────────────┬───────────────┘
                                ▼
                  Required causal evidence
                                │
                       Runtime Events / HOS
                                │
                 Checkpoint / recovery state
                                │
                                ▼
              Inspection / Evidence / DIAG / Eval
                                │
                                ▼
                               AHI
                                │
                                ▼
                    Governed Runtime Evolution
```

Cross-cutting control plane:

```text
Platform Plugins / capability metadata
ProfileResolution / revision pinning
Inspection / explanation / health
Runtime invariants
Credentials
Sandbox / Execution Environment
Artifacts
Generated catalogs and schemas
Qualification / tests / Scenario Proofs
```

---

# 52. Program Definition of Done

The program is complete only when all applicable statements are proven against then-current `development`.

1. `ApplicationEnvironmentProfile` remains the sole Tier-3 composition authority.
2. Configured and effective state are explicitly separated.
3. Effective profile revisions are immutable and bound to Executions.
4. Overlays are deltas, not independent authorities.
5. Canonical UER foundations are used rather than rebuilt.
6. Remaining canonical execution paths use ExecutionId/ExecutionBoundary semantics.
7. RuntimeEvents carry canonical Execution identity on execution-scoped paths.
8. Child Executions inherit/narrow authority and budget.
9. Tool/capability permission intersection is monotonic.
10. Explicit caller scope cannot widen runtime policy.
11. Skills cannot silently expand host ToolProfile availability.
12. Meaningful side effects cross fresh authorization.
13. Required causal evidence precedes meaningful work at declared fail-closed boundaries.
14. Retry/redelivery/resume ownership is explicit.
15. Cancellation works across supported Execution subtrees/providers.
16. Checkpoint/recovery preserves canonical identity and required supported restore state.
17. Existing Execution-tree checkpoint foundations are reused and hardened, not replaced.
18. Side-effect recovery uses explicit idempotency/fence semantics without claiming universal exactly-once effects.
19. All canonical model calls cross CE.
20. Model requests have declared reconstructability level and evidence.
21. Artifacts can exist outside model context and retain lineage.
22. Compaction does not delete canonical evidence.
23. Runtime inspection answers effective-state and “why” questions from canonical facts.
24. Capability health/readiness is a projection, not a policy authority.
25. Activation is atomic from consumer perspective.
26. Live reconfiguration creates a new immutable revision and keeps in-flight Executions pinned.
27. Runtime credentials resolve by reference and remain non-model-visible by default.
28. Sandbox/isolation is execution-scoped and inspectable where supported.
29. External/subagent providers operate as governed child Executions.
30. Background work reuses UER rather than a second lifecycle.
31. External events enter through authenticated/deduplicated/durable admission.
32. Instruction Skills do not grant authority.
33. Platform Plugins remain package/control-plane coordination; runtime dynamic registration stays scoped and reversible.
34. Runtime invariants remain domain-owned with shared execution/diagnostic infrastructure.
35. Human continuation absence never auto-approves.
36. API/SDK/ACP/MCP/hosts do not create private execution/policy/tool/context semantics.
37. Generated catalogs/schemas are freshness-gated where used.
38. Memory/RAG keep domain ownership and project into models only through CE.
39. AHI remains proposal/evidence/governance driven.
40. Governed Runtime Evolution cannot start before its safety foundations are proven.
41. Security claims are bounded to declared threat/failure models.
42. Scenario Proofs exist for the most important cross-domain invariants.
43. Canonical CURRENT documentation does not knowingly contradict the code paths it directs implementers to change.

---

# 53. Immediate next action

**Harness top-tier gap audit (2026-09-16) is complete.** See [`HARNESS_TOP_TIER_GAP_AUDIT.md`](../maintainers/qualification/HARNESS_TOP_TIER_GAP_AUDIT.md).

**TR-01 — ToolRuntime** is **CLOSED / ENTERPRISE QUALIFIED** (TR-01-RQ-FINAL at `94c0abde805f3da244bd1eb3e9d5362e0ec2fdcc`; independent GitHub audit required). **TOOL-ENG-RX** and **TR-01-RQ-C1A/B/C** remain closed prerequisites. **GV-01 — Governance adoption sweep** is **CLOSED / ENTERPRISE QUALIFIED** (GV-01-C1R at `13db6b2e65c654a2736966aba3f7d61bfc06ee14`; independent GitHub audit required). **SESSION-01 — Session/Checkpoint SSOT** is **CLOSED / ENTERPRISE QUALIFIED** (SESSION-01-C1R at `b10000a87`; independent GitHub audit required). **Next recommended workstream:** **INSPECT-01 — Runtime Inspection Expansion**. **RI-01 — Runtime Invariant Service foundation** is **CLOSED / ENTERPRISE QUALIFIED**.

P0A/P0B/P0C items remain valid for consumer adoption and durability convergence; do not reimplement frozen Execution Engine or P2.1 delegated provider plane.
