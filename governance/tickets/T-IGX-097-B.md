# T-IGX-097-B — EC-ACCELERATION-02 Package C (EQO-CL-01 / EC-F12 GCA strict smoke)

## Scope

PRE_FCS_CONSOLIDATED_DEFECT_SETTLEMENT EC-ACCELERATION-02 Package C: replace incomplete direct-factory GCA host smoke with revision-bound strict production activation flow; preserve STRICT authority without LAB fallback.

## Plan digest

Plan digest: n/a (EC-ACCELERATION-02 operator batch Package C)

## Approved

Approved: operator-delegate @ 2026-11-28T16:05:00+01:00

Approved: operator @ 2026-11-29T07:39:00+01:00 — EC04-DELTA-01 (OD-EC-02-01; OD-EC-02-02 A; OD-EC-02-03 A; OD-EC-03-04 A; OD-EC-03-05 A).

Approved: operator @ 2026-12-04 — OD-EC-P2-SCOPE ("Zatwierdzam zakres"): OD-EC-02-01 residual write set (:53-59 production, :61-68 tests/ticket) added to the approved write set.

Delegation: EC-ACCELERATION-02 operator execution authority (Maximum Safe Batch 2.0 Package C)

## Write set

```text
agents/external_contractor_adapter/external_contractor_adapter_agent.py
agents/external_contractor_adapter/strict_host_dependency_injection.py
applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py
applications/governed_contractor_application/tests/host/**
tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py
agents/external_contractor_adapter/tests/test_strict_host_dependency_injection.py
governance/tickets/T-IGX-097-B.md
```

OTLP (R02–R04), COMPAT/REPLAY (R10–R12), W4 (R13), and EDER (R14) owner batches: `T-IGX-098-C` through `T-IGX-098-E` (not this ticket).

## Test contract

GCA smoke 3/3 PASS; adjacent D4 strict launcher regressions; `uv run ruff check` on write set; `git diff --check`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Weakening `resolve_roster_agent_contract`, synthetic authority, production factory semantics changes.

## Checkpoint

- 2026-11-28: EC-F12 BLOCKED — `ProductionRegistryProjectionInputError: runtime revision application_id mismatch with projection scope` when binding real `build_governed_contractor_manifest()` to revision-qualified bundle; needs owner revision-bound GCA roster/artifact qualification fixture (distinct from AC3 `_ac3_revision_bound_strict_external_work_host_manifest`).
- 2026-11-28 EC-ACCELERATION-03: implemented the owner GCA qualification fixture entirely within the existing write set. It uses the actual manifest, a single `external_contractor_adapter` roster entry, the actual GCA factory source/reference, an explicit `gca-qualification-rel-1` release, and matching revision/lock/materialization/package-contract authority before strict activation and serving. The shared AC3 helper and all production authority code remain unchanged. Added identity and missing/mismatched revision negative controls. The qualification-only product catalog registration uses the actual GCA manifest; external service boundaries retain existing test fixtures.
- EC-ACCELERATION-03 measured verification: initial combined smoke/D4/AC3 run preserved 37 passing D4/AC3/negative-control cases; after fixture setup correction, health and actual GCA agent listing pass. The authenticated run now reaches HTTP 502 `{"detail":"run_error: CriticalEventDeliveryError"}` instead of the former revision/application scope mismatch. This is an execution/event-delivery residual, not a remaining identity fixture defect; 3/3 smoke acceptance is not claimed and no production admission correction was attempted. Proof: `.tmp/session/codex/ec-acceleration-03/gca-targeted.xml`, `gca-smoke-verifier.xml`, `gca-run-auth.xml` in worktree `ec03-gca`.
- EC-ACCELERATION-03 static verification: scoped Ruff check passed; appropriate Pyright comparison records 93 existing diagnostics at both base HEAD and candidate, with no added diagnostics. Baseline and candidate JSON are under `.tmp/session/codex/ec-acceleration-03/typing-{baseline,final}.json`. Import provenance confirms both Intergrax and GCA source resolve inside the isolated worktree while using the existing Windows virtual environment.
- EC-ACCELERATION-03 final focused checkpoint: 5 passed, 1 failed, 23 deselected (`gca-final.xml`): health, agents, identity construction, and both missing/mismatched revision authority controls pass; authenticated run remains 502 `CriticalEventDeliveryError`. Ruff and `git diff --check` pass. Worktree `igx_gov ticket` reaches `push-fast` but fails environment-conformance because the explicitly shared main-checkout `.venv` is outside this isolated worktree (not a runtime or identity qualification failure). The nested frozen uv invocation rebinds the existing editable package to the worktree; the parent is notified to restore the main-checkout binding in its normal governance invocation. No gate was bypassed; no commit or audit acceptance is recorded at this checkpoint.
- EC-ACCELERATION-03 exact root witness (`p2c-exceptions.jsonl` in the same proof directory): the GCA run has the same `ImportError: cannot import name 'LogData' from opentelemetry.sdk._logs` at `intergrax/runtime/observability/exporters/otlp/otlp_transport.py:151` as P2C, wrapped by `OtlpTransportError`, `EventDeliveryBoundaryError`, and `CriticalEventDeliveryError`. This is an OTLP SDK adapter defect, not revision authority, admission authority, or EC-F16.
- EC-ACCELERATION-03 external-boundary qualification: reused `_Ebh5RecordingOtlpTransport` at the existing `OtlpTransportPort` boundary, retaining OTLP configuration validation, the actual event bus/delivery boundary, actual GCA factory/agent, and production admission. The combined smoke+D4+AC3 rerun records **39 passed, 1 failed** (`gca-transport-final.xml`). Health and agent listing pass; the real authenticated run now fails closed with `ToolDependencyAttemptBoundaryMaterializationError: strict production requires reliability_profile.dependency_concurrency_admission`. The first agent callsite is `agents/external_contractor_adapter/external_contractor_adapter_agent.py:102`, which calls `build_stub_agent_runtime_context(production_mode=True)`; `lab_reference_agent_runtime.py` creates a config without the required reliability binding, and `dependency_attempt_boundary_composition.py:36` rejects it. Secondary terminal diagnostics record `ExecutionReconstructionIntegrityError: policy decision provenance missing required field: policy_bundle_id`. No internal runtime/admission stub or production correction was attempted. This qualification does **not** qualify the defective production OTLP SDK adapter; **3/3 smoke is not achieved**.
- Final external-boundary fixture Ruff and diff checks pass; Pyright remains at the same 93 pre-existing diagnostics (`typing-transport-final.json`). The parent owns final main-checkout governance verification and publication. No further worktree governance run was started.

## OD-EC-02-01 residual scope (approved by OD-EC-P2-SCOPE, 2026-12-04)

**Decision requested:** authorize an owner correction that binds the qualified GCA host's existing reliability/dependency-concurrency configuration into the real external-contractor agent's strict runtime context through the existing typed post-factory injection. The revision-bound qualification fixture itself no longer needs the previously proposed shared AC3 helper expansion.

**Exact proposed production write set:**

```text
agents/external_contractor_adapter/external_contractor_adapter_agent.py
agents/external_contractor_adapter/strict_host_dependency_injection.py
applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py
```

**Exact proposed test/ticket write set:**

```text
agents/external_contractor_adapter/tests/test_strict_host_dependency_injection.py
applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py
tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py
governance/tickets/T-IGX-097-B.md
```

**Acceptance contract:** use the qualified `ApplicationBuildContext` environment's canonical reliability configuration through existing injection, preserve the artifact-authorized factory and actual adapter, and obtain all three GCA smoke results including a real completed `external_contractor.adapt` execution. Missing dependency authority must remain fail-closed; no LAB fallback, fabricated concurrency authority, global default, resolver relaxation, or SDK shim is permitted. Preserve existing D4/AC3 and missing/mismatched revision controls; add negative coverage for absent strict runtime binding and positive coverage that the host's exact configured binding reaches runtime materialization. External-service transport/LLM/provider fakes remain explicitly disclosed. Run scoped Ruff, no-added-diagnostics typing comparison, diff checks, and main-checkout governance. The production OTLP SDK incompatibility is a separate owner correction and is not accepted by this decision. The secondary diagnostic provenance defect remains explicit; a required edit outside the exact set above requires another scope decision.

**Exact input contract for that owner correction:**

- The existing authoritative factory wrapper receives the qualified `ApplicationBuildContext`; its actual environment supplies `reliability_profile.dependency_concurrency_admission`, including the existing TOOL bindings and limits. Carry that exact configuration through typed injection into agent runtime materialization. Never infer an admission policy from the failing test or create permissive defaults.
- Carry the host-admitted `ImmutableRuntimePolicyBundle` from the qualified GCA settings (`ctx.settings.runtime_policy_bundle`) through the existing policy-bundle application mechanism. Preserve its actual bundle ID, revision/digest, and emitted provenance. Missing or inconsistent policy-bundle authority must fail before a supposedly successful execution; never fabricate `policy_bundle_id` for reconstruction.
- Retain the process composition's durable provider-invocation store and GCA host execution/receipt/bundle/continuation stores already captured by the sanctioned external-work operation port. Preserve object/ownership identity and lifecycle cleanup; do not replace them with local in-memory stores, new independently constructed stores, or fixture authorities.
- Retain the real authenticated request's tenant/principal, root task/run/execution/attempt identity, revision/artifact binding, and serving handoff throughout runtime materialization and any external-work call. Test both the positive continuity and mismatched/missing authority rejection.

The named `test_strict_host_dependency_injection.py` follow-up must cover exact configuration and policy-bundle propagation, rejection of missing TOOL dependency admission or missing admitted policy authority, same-instance authoritative agent injection, and preservation of existing durable port/store ownership. The existing GCA smoke and D4 negative controls must continue to prove actual behavior. The factory reference and package metadata remain tied to the real GCA factory; the existing wrapper is the bounded context-injection seam, so changing the production authority resolver, shared LAB runtime helper, or adding a runtime framework is outside this proposal.

**Recommendation:** authorize this bounded runtime-context binding as the owner follow-up; retain this ticket as `in_progress` until its actual acceptance is verified. No approval is inferred from this proposal.

## Checkpoint

- 2026-11-29 EC04-DELTA-01 Package A: OTLP SDK adapter uses API `LogRecord` + `ReadableLogRecord` export path; unit adapter tests + P2C 7/7 after external `OtlpTransport` boundary fixture (admission/oracle unchanged).
- 2026-11-29 EC04-DELTA-01 Package B (partial): STRICT host runtime materialization via factory injection; registry reprojection binds serving `ApplicationCompositionContext` with frozen `agent_registry`; `environment=env` on strict reprojection. GCA smoke health/list PASS; authenticated run residual `ProductionRuntimeToolInvokerCompositionError` (production MSE/guard/sandbox composition on strict agent `build_context`). R6 OTLP boundary fixture restored; 3 lifecycle cases residual `SandboxCompositionError`. Evidence: `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_01/`.

## Checkpoint

- 2026-12-01 EC04-R05-R09-DELIVERY-01: instance-scoped StrictExternalWorkHostRuntimeMaterialization (TOOL admission + ImmutableRuntimePolicyBundle validation, fail-closed); host build_runtime_context_from_environment materializer via authoritative factory wrapper; serving-phase rebind with agent_registry; build_registry_projection sole materialization. Mandatory injection/architecture/D4+AC3 regressions green except GCA smoke authenticated run residual ProductionRuntimeToolInvokerCompositionError (meaningful_side_effect_authorization in production runtime config — residual beyond authority binding).

## Checkpoint

- 2026-12-04 EC-ORCH T6: strict materializer attaches the host `authorization_boundary` (identical instance) to RuntimeConfig after `materialize_runtime_config` and replays the bridge tail (no pre-build seam exists); `_build_strict_host_runtime_materialization` fails closed when the boundary is None. RED (new tests on base): 2 failed, 7 passed, exit 1. GREEN run (injection + smoke + D4): 37 passed, 1 failed (`test_governed_contractor_backend_run`); summary printed, then process hang after summary (timeout exit 124). `ProductionRuntimeToolInvokerCompositionError` is cleared. Next fail-closed layer: `RuntimeContext.build` raises "GovernanceService is required when production_mode=True" (host materializer passes no governance_service), then diagnostics `ExecutionReconstructionIntegrityError` for missing `policy_bundle_id`. Fixing needs a GovernanceService source and policy provenance outside the write set; not fixed. Smoke authenticated run still failing; BLOCKED.

## Lifecycle state

in_progress

