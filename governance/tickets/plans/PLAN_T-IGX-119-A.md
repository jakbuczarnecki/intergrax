# PLAN T-IGX-119-A — Tier-1 production GovernanceService composition

Status: draft. Ticket: `governance/tickets/T-IGX-119-A.md`.

Reading note: the consumer file was read from the main checkout, not from branch `ec-orch/t6-mse` @ `457210625` (not visible). The main-checkout version already contains the strict materializer (`applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:133-185`), so line numbers in the brief (~:162, :228-237) differ; semantics are the same (policy bundle from `ctx.settings.runtime_policy_bundle` at :125-131 and :169-171, fail-closed validation at :172-175).

## 1. Scope

In: a Tier-1 fail-closed composition that produces a real `GovernanceService`, bundle-attested post-run decision provenance, and a pass-through `governance_service` parameter on the shared runtime-context bridge.
Out: GCA host wiring, kernel/UAEP event stamping, LAB paths, resolver or SDD changes (see ticket "Out of scope").

## 2. Evidence (what is true today)

| Claim | Evidence |
|---|---|
| Production runtime requires a service | `intergrax/runtime/execution/agent_runtime_context.py:425-426` (`ValueError("GovernanceService is required when production_mode=True.")`); `agent_runtime_governance` guarded at :423-424 |
| `GovernanceService` is a thin wrapper over `ExecutionGuard` | `intergrax/runtime/governance/service.py:13-45` (field `guard`; `evaluate` delegates at :30) |
| `ExecutionGuard` needs six explicit components, none bundle-aware | `intergrax/runtime/governance/execution_guard.py:40-49` (`replay_service`, `metrics_engine`, `history_evaluator`, `policy_engine`, `metrics_store`, `actions`, `history_window`); replay policy engine required with replay config `intergrax/runtime/policy/policy_engine.py:169-179` |
| Replay engine inputs | `ReplayService(engine)` `intergrax/runtime/replay/service.py:17`; `ReplayEngine(run_store, trace_store, artifact_store)` `intergrax/runtime/replay/replay_engine.py:35-40` |
| Only LAB stub and test doubles exist | `intergrax/runtime/wiring/harness_governance.py:12-27` (returns `None`); LAB use `intergrax/runtime/execution/lab_reference_agent_runtime.py:61-66,161-166`; production-style `GovernanceService(` only in `tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py:303,311,340` |
| Strict host path passes no service | `intergrax/applications/_shared/runtime_config_bridge.py:313-317` (`RuntimeContext.build(config, session_manager, prompt_registry)`); host materializer calls the bridge `strict_external_work_authoritative_factory_injection.py:143-149` |
| Post-run decision carries no bundle identity | `intergrax/runtime/governance/governance_policy_decision_evidence_recording.py:74-92` (only `policy_rule_id="post_run.governance_evaluation"`); fact copies empty fields `intergrax/contracts/governed_execution_governance_evidence.py:281-283`; `PolicyDecision` allows all-empty provenance `intergrax/contracts/runtime_policy.py:23-25,55-65` |
| Reconstruction rejects empty `policy_bundle_id` | `intergrax/runtime/observability/reconstruction/policy_provenance_projection.py:75,102-106` |
| Bundle-aware evaluator already stamps provenance correctly | `intergrax/runtime/policy/runtime_policy_bundle_evaluator.py:55-62,108-121,136-150` (digest recomputation fail-closed at :58-60) |
| Host admission rules to mirror in Tier-1 (cannot import agents) | `agents/external_contractor_adapter/strict_host_dependency_injection.py:68-95` (non-empty id/version, digest recompute and mismatch rejection) |
| POST_RUN invocation sites | `intergrax/runtime/nexus/nexus_loop.py:1036`, `intergrax/runtime/nexus/uaep/uaep_executor.py:773`; bridge `intergrax/runtime/governance/post_run_governance_bridge.py:33-80` |

## 3. Root-cause uncertainty (must be resolved by RED step 1)

Three producers of `POLICY_DECISION` events exist: post-run evidence (`governance_evidence_persistence.py:110`), `HarnessKernel._emit_policy` (`step_kernel.py:866-881`, payload has no bundle fields) and `UaepExecutor._emit_governance` (`uaep_executor.py:994-1008`, payload has no bundle fields). The legacy decode defaults a missing field to empty (`spine_payload_codec.py:434`), which the projection then rejects. Which producer yields the observed `policy_bundle_id` failure in the GCA smoke is UNKNOWN. This plan fixes only the post-run producer (the one a production `GovernanceService` governs). If the kernel/UAEP producers are the cause, the composition alone will not clear the diagnostic; that is an escalation trigger (see section 8), not something to patch silently. The 097-B text already records this diagnostic as a separate, secondary residual (`governance/tickets/T-IGX-097-B.md:46,70`).

Orchestrator narrowing (2026-12-04), based on the traceback in `.tmp/session/EC-T6/verifier3/W4.txt`:
- The GCA smoke fails at `uaep_executor.py:325` (`agent.build_context`). That is before `_emit_governance` (`:692`), and `HarnessKernel` is not on the path. So neither the UAEP producer nor the kernel producer ran in the observed failure.
- The remaining production-mode producer is the strict orchestration governance evidence recorder (`intergrax/applications/_shared/harness_host_runtime.py:548-561,614,728-732`). It persists through `governance_evidence_persistence.py:110`, and its facts copy `PolicyDecision.policy_bundle_id or ""` (`intergrax/contracts/governed_execution_governance_evidence.py:281-283`).
- Working hypothesis: the orchestration-level `PolicyDecision` carries no admitted-bundle identity.

RED-0 must confirm or refute this with an exact witness: the persisted event payload and the `PolicyDecision` producer. Stamping that producer is **T-IGX-119-B** (separate scope decision), not this ticket.

## 4. Design

### 4.1 Location

New module `intergrax/runtime/governance/production_governance_composition.py` (Tier-1, beside `service.py` and `execution_guard.py`). No new package, no registry, no global state.

### 4.2 Inputs (all required, no defaults)

Frozen dataclass `ProductionGovernanceInputs`:

- `policy_bundle: ImmutableRuntimePolicyBundle` (host-admitted; from `ctx.settings.runtime_policy_bundle` at the consumer)
- `replay_service: ReplayService`
- `metrics_engine: ExecutionMetricsEngine`
- `history_evaluator: HistoryAwareEvaluator`
- `replay_policy_config: ExecutionPolicyConfig` (passed to `PolicyEngine.with_replay_config`, `policy_engine.py:57-59`; host supplies the thresholds, composition never invents them)
- `metrics_store: ExecutionMetricsStore`
- `actions: Sequence[PolicyActionHandler]` (explicit; whether an empty sequence is acceptable is an open question)
- `history_window: int` (explicit, must be positive)

Entry point `compose_production_governance_service(inputs) -> GovernanceService`. It builds `ExecutionGuard` from the components and returns `BundleBoundGovernanceService`, a subclass of `GovernanceService` (so `RuntimeContext.build` typing and `isinstance` stay valid).

### 4.3 Fail-closed rules

Raise `ProductionGovernanceCompositionError` (typed, subclass of `ValueError`) before any service object exists when:

1. `policy_bundle` is `None` or not an `ImmutableRuntimePolicyBundle`;
2. `bundle_id` or `version` is empty after strip;
3. `canonical_digest` is set and differs from `with_canonical_digest()` (mirror of `runtime_policy_bundle_evaluator.py:58-60` and the agents-side rule at `strict_host_dependency_injection.py:79-95`); an empty digest is recomputed from the artifact, never invented;
4. any component is `None`, `actions` is `None`, or `history_window` is not a positive int;
5. the component set cannot form an `ExecutionGuard` (construction error is wrapped, original chained).

No LAB import, no environment/default lookup, no catch-and-continue.

### 4.4 Provenance carriage

- `BundleAttestedGovernanceEvaluation(GovernanceEvaluation)` adds `policy_bundle: ImmutableRuntimePolicyBundle` (frozen reference to the exact admitted bundle after step 4.3).
- `BundleBoundGovernanceService.evaluate` calls the inherited path (`service.py:29-45`) and returns the evaluation re-wrapped as attested. Metrics persistence and policy actions inside `ExecutionGuard.evaluate_run` (`execution_guard.py:106-116`) are untouched; `service.py` and `execution_guard.py` are not edited.
- In `governance_policy_decision_evidence_recording.py`, `runtime_policy_decision_from_replay_policy_decision` gains an optional `policy_bundle` parameter; `runtime_policy_decision_from_post_run_evaluation` passes it only when the evaluation is a `BundleAttestedGovernanceEvaluation`, setting `policy_bundle_id=bundle.bundle_id`, `policy_bundle_version=bundle.version`, `policy_bundle_digest=bundle.canonical_digest` (complete-or-absent rule at `runtime_policy.py:55-65` and `governed_execution_governance_evidence.py:158-177`). A plain evaluation keeps today's empty provenance: no fabrication, no behavior change for LAB or existing tests.

### 4.5 Bridge pass-through

`build_runtime_context_from_environment` (`runtime_config_bridge.py:263-317`) gets one keyword parameter `governance_service: GovernanceService | None = None` forwarded to `RuntimeContext.build(..., governance_service=...)` (parameter exists, `agent_runtime_context.py:281`). `None` keeps today's behavior, so `production_mode` still fails closed at `agent_runtime_context.py:425-426`. `GovernanceService` is imported under `TYPE_CHECKING` or from `intergrax.runtime.governance.service` (Tier-1 to Tier-1, no boundary issue).

## 5. Steps (replay of verified commits, TDD order)

1. Worktree branch `ec-s2/new-p3` from current `origin/development`; ticket and this plan committed before product edits.
2. RED: `git cherry-pick --no-commit 49afab136`; the two new test files must fail; commit.
3. GREEN: `git cherry-pick --no-commit cdbf4833b`; rename the earlier ticket id in the three docstrings; commit.
4. Identity: compare `git diff 8f2d0e819 cdbf4833b -- intergrax tests` with `git diff <base> HEAD -- intergrax tests`
   (`git patch-id --stable` after id substitution); list every other difference.
5. Verify: the ticket batch commands, one tool run at a time; only the four recorded baseline failures are tolerated and
   each is re-confirmed on the base SHA.
6. Ticket checkpoint with measured results; independent verifier (distinct session) on the exact SHA; no G6 or
   acceptance claim by the implementer.

## Provenance (re-ticket of verified work)

This ticket re-tickets work already implemented under an earlier unpublished local ticket id on branch `ec-orch/t7-102a-impl`
(base `8f2d0e819`). Source commits: RED tests `49afab136`, implementation `cdbf4833b`. Earlier approvals do not carry over.
Method: `git cherry-pick --no-commit` of each source commit on current `origin/development`; the only manual change is the
ticket id in three module docstrings. Identity check: `git patch-id --stable` of the source diff and of the replayed
product/test diff after id substitution; any other difference is listed. RED-0 witness of the earlier run: driving
`PolicyEngine().evaluate_pre_llm(...)` through the governance evidence recorder persists a `POLICY_DECISION` fact without
bundle provenance (`runtime_policy_engine.py:633`); that producer is T-IGX-119-B, not this ticket.
Earlier independent verifier result: PASS-SCOPED, 57 passed / 4 failed, the same 4 failing on the baseline:
`test_runtime_context_governance.py::test_runtime_context_requires_governance_in_production_mode`,
`test_reference_harness_strict.py::test_strict_harness_builds_production_context_with_governance`,
`test_reference_harness_strict.py::test_strict_harness_without_trace_db_raises_on_context_build`,
`test_gov_x2_r3_post_run_tenant_contract.py::test_gov_x2_r3_03_uaep_propagates_request_tenant`.
The new acceptance evidence is a fresh independent verifier run on the exact new SHA.

## 6. Consumer follow-up (separate section)

Question: does wiring the composition into the GCA host fit T-IGX-097-B's already-approved write set?

Answer: PARTLY / YES for the host file, with two caveats, and NO for anything beyond it.

- YES for `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py`: it is listed in the 097-B owner write set (`governance/tickets/T-IGX-097-B.md:56-58`), the proposal's input contract names exactly this carry-through (`:72-79`, policy bundle at `:75`), and the ticket carries an Operator approval line naming OD-EC-02-01 (`:15`). Its tests also fit: `applications/governed_contractor_application/tests/host/**` (`:22`), `agents/external_contractor_adapter/tests/test_strict_host_dependency_injection.py` (`:24`, also `:64`), D4 test (`:23`, `:66`). The agents-side authority files (`:56-57`) are likewise listed.
- Caveat 1 (ticket ambiguity): the heading at `:49` still reads "Proposed ... (not approved)" and the `## Write set` block at `:19-26` does not list the three production paths; they appear only in the proposal block (`:53-68`). Whether `:15` approves that proposal is an interpretation. Recommend the Operator confirms in one line before 097-B edits production files.
- Caveat 2 (hard dependency): the host can only call the composer after T-IGX-119-A lands the module and the bridge parameter. It must pass `policy_bundle=ctx.settings.runtime_policy_bundle` (`strict_external_work_authoritative_factory_injection.py:125-131`) and the validated bundle (`:172-175`), then hand the composed service to `build_runtime_context_from_environment(..., governance_service=...)` at `:143-149`.
- NO / UNKNOWN: the host must also supply `replay_service`, `metrics_engine`, `history_evaluator`, `replay_policy_config`, `metrics_store`, `actions`. Whether the GCA host already owns durable run/trace/artifact stores for `ReplayEngine` and a metrics store is UNKNOWN (not evidenced in the read scope). If it does not, constructing them needs an extra host path that is NOT in 097-B's set. Likely candidate: `applications/governed_contractor_application/host/governed_contractor_host_runtime_composition.py` (imported at `strict_external_work_authoritative_factory_injection.py:44`; UNKNOWN whether it must change). Any such path, and any new durable store, needs an Operator scope decision (`T-IGX-097-B.md:70` already says an edit outside the exact set requires another scope decision).
- 097-B stays `in_progress` (`:94`); it also has an unrelated residual (MSE/tool-invoker composition, `:90`), so GCA smoke 3/3 is not guaranteed by this ticket pair.

## 7. Open questions and risks

1. UNKNOWN which `POLICY_DECISION` producer causes the observed `policy_bundle_id` failure (section 3); kernel/UAEP stamping would need another ticket.
2. UNKNOWN where the GCA host gets `ReplayEngine` stores and a metrics store; production-grade durable metrics store implementation not found (only `intergrax/runtime/governance/in_memory_metrics_store.py:12`; an in-memory store in production is a decision for the Operator, not the composer).
3. Empty `actions`: accept only when passed explicitly, or reject? Recommendation: reject `None`, allow an explicitly passed empty sequence, and document that it means no enforcement actions; Operator may tighten.
4. `ExecutionPolicyConfig()` with all-`None` thresholds (`replay/policy_config.py:5-11`) is permissive; the composer must not default it, but the host may pass it. Policy thresholds for GCA are a host/Operator decision (UNKNOWN).
5. Post-run `evaluate` reads replay state after the run (`execution_guard.py:71`); timing against the trace writer opened in production mode (`agent_runtime_context.py:429-436`) is UNKNOWN.
6. Subclassing a `@dataclass(slots=True)` service and evaluation with extra fields: confirm slots/inheritance behave in tests (RED-1 covers it).
7. Architecture gates covering `intergrax/runtime/governance/` (import/AST tests) not enumerated in the read scope; `igx_gov ticket` is the backstop.
8. Digest semantics: `PolicyDecision` requires `sha256:` prefix (`runtime_policy.py:63-64`); composer relies on `compute_digest` producing it (UNKNOWN until RED-1 asserts it).

## 8. Escalation triggers this plan could hit

- Root cause lies in kernel/UAEP emitters (section 3): unplanned architecture and out-of-write-set edit.
- Any needed edit to `service.py`, `execution_guard.py`, `agent_runtime_context.py` or `GovernanceEvaluation` itself: scope.
- Host needs new stores or a non-listed host path (section 6): Operator scope decision.
- A required architecture gate rejects the new module: plan/rules/code contradiction.
- Any pressure to default stores/config or reuse LAB: forbidden by ticket; escalate.
