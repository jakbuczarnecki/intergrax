# EC-ACCELERATION-03 delivery report

SESSION_NAME_APPLIED: `INTEGRAX | ENTERPRISE CAMPAIGN EQO | PRE-FCS | MAXIMUM SAFE BATCH DELIVERY | EC-ACCELERATION-03`

Status: `EC_PRE_FCS_MAXIMUM_EXECUTABLE_SCOPE_COMPLETED_WITH_EXACT_RESIDUALS`. This is delivery evidence for independent review, not program closure.

| Package | Observed result |
|---|---|
| A | uv/PATH child-process recovery and main-checkout ticket/push-fast PASS; prior candidates were published concurrently and preserved. |
| B | Lifecycle6/6 reused + two new exception cases2/2 PASS and MCP P4 5/5 PASS; P2C3/7 with four exact OTLP SDK import failures. Separate R6 three missing-endpoint configuration failures retained. |
| C | Actual GCA revision-bound identity fixture corrected within097-B; missing/mismatched revision remains fail-closed. Final combined39PASS/1FAIL: health/list PASS; real-agent execution reveals missing strict reliability dependency admission/policy context. External OTLP port stub is disclosed; production SDK adapter remains unqualified. |
| D | COMPAT exact3 additions/1 extra removal classified; inference removal preserved. REPLAY26 exact paths in all3roots with provenance/contract/witness; no historical acceptance edit. |
| E | 186 W4 rows/95doc rows accounted;18C layers classified by existing mechanism, which escalates to FULL on unmapped FastAPI factory;1073EDER rows fully mechanically triaged with exact proposed delta;13W2 and28KR root causes recorded with formal residuals. |
| F | Single packet:12workstreams,51findings, all DES/EXE/EVD/DIS/AUD/COR/DRV/CLS evidence or exact gap;8historical FAIL/4BLOCKED AUD unchanged; no fullW3 replay. |
| G | 151 canonical task IDs and25criteria accounted with evidence or exact blocker; one finite operator packet; no acceptance criteria or FRZ changes. |

Task151 distribution: `{"ACCEPTED": 0, "EXECUTED_PENDING_AUDIT": 27, "PARTIAL": 86, "OPEN": 0, "BLOCKED": 38}`.

C01-C25 distribution: `{"PARTIALLY_MET": 15, "NOT_MET": 5, "NOT_VERIFIED": 5}`.

Full finite operator decisions: [OPERATOR_DECISION_PACKET.md](OPERATOR_DECISION_PACKET.md). Exact four P2C causes/tracebacks: [P2C_RESIDUALS.json](P2C_RESIDUALS.json). Measured execution/retry counts: [TARGETED_REGRESSION_RESULTS.json](TARGETED_REGRESSION_RESULTS.json). Source, hashes, row-level evidence and preserved acceptance limits are in sibling artifacts and TERMINAL_REPORT.json.

## Self-contained residual and governance record

The original production OTLP adapter remains defective. GCA identity and real-agent qualification isolates only its external OTLP transport port; strict agent execution still fails closed on missing reliability dependency admission, with secondary policy-bundle provenance failure. Neither residual is accepted or assigned to EC-F16.

Owner tickets: `T-IGX-097-A`, `T-IGX-097-B`, `T-IGX-095-A`, `T-IGX-090-A`, `T-IGX-090-B`, `T-IGX-041-L`, `T-IGX-066-A`, `T-IGX-076-A`.

### Finding status

- `EC-F16`: `CORRECTED_LIFECYCLE_WITNESSES_PASS`.
- `EC-F12`: `IDENTITY_FIXTURE_CORRECTED_FUNCTIONAL_SMOKE_RESIDUAL_OD_REQUIRED`.
- `EC-F05`: `EXACT_DELTA_CLASSIFIED_OD_PENDING`.
- `EC-F09`: `26_PATH_PROPOSAL_AND_WITNESSES_OD_PENDING`.

### Four exact P2C residual summaries

**Node:** `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py::test_p2c_01_positive_http_admission_continuity`

- **Expected:** HTTP200; real colocated admission owns exactly one in-flight execution while inner delegate runs; release after completion.
- **Actual:** HTTP502; run_error: CriticalEventDeliveryError; the response assertion fails before the remaining continuity/release assertions can qualify their contracts.
- **Actual exception:** CriticalEventDeliveryError <- EventDeliveryBoundaryError <- OtlpTransportError <- ImportError: cannot import name 'LogData' from 'opentelemetry.sdk._logs'
- **First failing production callsite:** intergrax/runtime/observability/exporters/otlp/otlp_transport.py:151 OtlpTransport.export
- **Owner contract reference:** governance/tickets/T-IGX-095-A.md (P2C test contract); governance/tickets/T-IGX-097-A.md (completed lifecycle scope only); intergrax/contracts/observability_export.py OtlpTransportPort; intergrax/contracts/event_delivery.py CriticalEventDeliveryError and fail-execution reaction
- **Fail-closed event boundary:** `intergrax/runtime/events/event_bus.py:347`.
Relevant complete exception chains and observation-only witnesses are preserved in [P2C_RESIDUALS.json](P2C_RESIDUALS.json).

**Node:** `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py::test_p2c_03_release_after_successful_execution`

- **Expected:** HTTP200 and in-flight count returns to zero after successful execution.
- **Actual:** HTTP502; run_error: CriticalEventDeliveryError; the response assertion fails before the remaining continuity/release assertions can qualify their contracts.
- **Actual exception:** CriticalEventDeliveryError <- EventDeliveryBoundaryError <- OtlpTransportError <- ImportError: cannot import name 'LogData' from 'opentelemetry.sdk._logs'
- **First failing production callsite:** intergrax/runtime/observability/exporters/otlp/otlp_transport.py:151 OtlpTransport.export
- **Owner contract reference:** governance/tickets/T-IGX-095-A.md (P2C test contract); governance/tickets/T-IGX-097-A.md (completed lifecycle scope only); intergrax/contracts/observability_export.py OtlpTransportPort; intergrax/contracts/event_delivery.py CriticalEventDeliveryError and fail-execution reaction
- **Fail-closed event boundary:** `intergrax/runtime/events/event_bus.py:347`.
Relevant complete exception chains and observation-only witnesses are preserved in [P2C_RESIDUALS.json](P2C_RESIDUALS.json).

**Node:** `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py::test_p2c_04_release_after_inner_execution_failure`

- **Expected:** HTTP502 with RuntimeError in detail and release of physical execution ownership after inner failure.
- **Actual:** HTTP502; run_error: CriticalEventDeliveryError; the response assertion fails before the remaining continuity/release assertions can qualify their contracts.
- **Actual exception:** CriticalEventDeliveryError <- EventDeliveryBoundaryError <- OtlpTransportError <- ImportError: cannot import name 'LogData' from 'opentelemetry.sdk._logs'
- **First failing production callsite:** intergrax/runtime/observability/exporters/otlp/otlp_transport.py:151 OtlpTransport.export
- **Owner contract reference:** governance/tickets/T-IGX-095-A.md (P2C test contract); governance/tickets/T-IGX-097-A.md (completed lifecycle scope only); intergrax/contracts/observability_export.py OtlpTransportPort; intergrax/contracts/event_delivery.py CriticalEventDeliveryError and fail-execution reaction
- **Fail-closed event boundary:** `intergrax/runtime/events/event_bus.py:347`.
Relevant complete exception chains and observation-only witnesses are preserved in [P2C_RESIDUALS.json](P2C_RESIDUALS.json).

**Node:** `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py::test_p2c_05_identity_and_scope_continuity`

- **Expected:** HTTP200; caller/principal, tenant, application, environment, runtime revision, serving-unit identity and governance admission remain continuous.
- **Actual:** HTTP502; run_error: CriticalEventDeliveryError; the response assertion fails before the remaining continuity/release assertions can qualify their contracts.
- **Actual exception:** CriticalEventDeliveryError <- EventDeliveryBoundaryError <- OtlpTransportError <- ImportError: cannot import name 'LogData' from 'opentelemetry.sdk._logs'
- **First failing production callsite:** intergrax/runtime/observability/exporters/otlp/otlp_transport.py:151 OtlpTransport.export
- **Owner contract reference:** governance/tickets/T-IGX-095-A.md (P2C test contract); governance/tickets/T-IGX-097-A.md (completed lifecycle scope only); intergrax/contracts/observability_export.py OtlpTransportPort; intergrax/contracts/event_delivery.py CriticalEventDeliveryError and fail-execution reaction
- **Fail-closed event boundary:** `intergrax/runtime/events/event_bus.py:347`.
Relevant complete exception chains and observation-only witnesses are preserved in [P2C_RESIDUALS.json](P2C_RESIDUALS.json).


### Measured regression summary

| Scope | Actual measured result |
|---|---|
| B lifecycle | Prior6/6 PASS reused; two new exception-cleanup cases2/2 PASS |
| MCP P4 | 5/5 PASS |
| P2C | 3 PASS / 4 FAIL; four actual OTLP SDK adapter exception witnesses |
| C smoke + D4 + AC3 | 39 PASS / 1 FAIL; GCA health and agents pass, actual strict agent execution fails closed |
| D/E targeted owner witnesses | 138 PASS / 13 FAIL; exact owner residuals retained |

**KR-03 measured correction:** The actual D/E run collected and executed `tests/unit/agents/test_reference_harness_strict.py`. Its original missing-export ImportError did not reproduce; the two current failures are `ToolDependencyAttemptBoundaryMaterializationError` for missing strict `reliability_profile.dependency_concurrency_admission`. See [logs/packages-d-e.xml (archive entry)](raw_execution_evidence.zip). Existing owner/root-cause history remains, and formal M3 settlement stays `NOT_PROMOTED`.

### Throughput and checkpoint change

```json
{
  "mechanical_task_artifacts_executed_or_refreshed_pending_audit": 27,
  "independently_accepted_tasks_this_session": 0,
  "tasks_available_for_independent_artifact_review": 27,
  "new_functional_findings_closed": 0,
  "retained_corrected_findings": [
    "EC-F16"
  ],
  "new_identity_fixture_defect_corrected_but_finding_not_closed": [
    "EC-F12"
  ],
  "historical_testcase_evidence_references_reused": 864,
  "historical_outcome_histogram": {
    "FAIL": 19,
    "PASS": 837,
    "SKIP": 8
  },
  "canonical_historical_evidence_references": 850,
  "canonical_historical_PASS_references_reused": 829,
  "canonical_historical_outcome_histogram": {
    "FAIL": 13,
    "PASS": 829,
    "SKIP": 8
  },
  "non_counted_control_references_preserved": 14,
  "prior_report_reused_evidence_count": 829,
  "executed_testcase_count": 273,
  "repeated_testcase_executions": 58,
  "consolidated_operator_decisions": [
    "OD-EC-02-01",
    "OD-EC-02-02",
    "OD-EC-02-03",
    "OD-EC-03-04",
    "OD-EC-03-05"
  ],
  "execution_measured_from_utc": "2026-11-28T17:23:06.092671+01:00",
  "report_utc": "2026-11-28T18:00:09.334628+01:00",
  "elapsed_seconds": 2223.242,
  "time_scope": "Wall time since initial execution-evidence directory creation; includes checks, diagnosis and report production, excludes preliminary request reading.",
  "status_change_vs_previous_checkpoint": "Previous report had no151-task distribution; newly measured distribution is supplied without inventing a numeric delta. EC-F12 identity mismatch removed; new true strict-agent runtime context residual is explicit; EC-F16 retained; EC-F05/F09 now exact finite proposals."
}
```

### Governance results

```json
{
  "initial_main_ticket_and_push_fast": "PASS",
  "main_after_gca_integration_ticket_and_push_fast": "PASS",
  "gca_normal_pre_commit": "PASS",
  "gca_hook_protected_push": "PASS",
  "Ruff": "PASS",
  "typing": "93 baseline/current diagnostics, zero added message/rule diagnostics; not a clean typing claim",
  "worktree_gate_attempt": "environment conformance rejected shared-main virtualenv provenance; preserved in gca_proof/governance.log; main environment/source restored and main gate passed; no gate was bypassed"
}
```

Final publication commit, authenticated remote SHA, and candidate ancestry are confirmed in the final chat after publication. This report does not invent a future or self-referential commit SHA.

## Full consolidated operator decision packet

# EC-ACCELERATION-03 operator decision contract

This packet requests bounded owner actions only. It is not an approval, historical re-certification, FRZ promotion, or an independent audit verdict.

## OD-EC-02-01 — GCA qualification fixture

The authorized T-IGX-097-B fixture step is implemented and published as `4dc76c0eaf2375e617c9e5a3c3bb0c9a50556b15`. It constructs the actual GCA manifest/factory/adapter with one immutable application/environment/release identity through revision, lock, materialization, authority, projection, activation and serving. Health and actual agent listing pass; the real run remains red. Final smoke+D4+AC3 is39PASS/1FAIL. With only the external OTLP transport port isolated, the real strict agent fails because its runtime lacks `reliability_profile.dependency_concurrency_admission`, and reconstruction records missing `policy_bundle_id`. A fixture-only change cannot supply these internal authority inputs honestly. Recommend authorizing exactly the seven-file production/test follow-up and input/acceptance contract transcribed from097-B below; no shared AC3 helper, shared LAB helper, production resolver, new runtime framework or permissive defaults are in that proposal. The required acceptance remains3/3 health/list/completed external_contractor.adapt, D4/AC3 preservation, exact configured dependency and admitted policy propagation, durable store/port ownership, identity continuity and negative fail-closed controls. This text is a proposal, not an approval.

## OD-EC-02-02 — exact COMPAT-X and REPLAY-X historical disposition

Option A (recommended): commission a separate owner approval and implementation ticket for the exact path sets and per-path contracts recorded in `COMPAT_EXACT_DELTA.json` and `REPLAY_UNSCOPED_PATHS.jsonl`, bound to their published source SHA and file digests in `EVIDENCE_INDEX.json`. This is a finite, path-exact proposal, not a prefix allowlist. COMPAT-X uses T-IGX-041-L as precedent: update only the precise added/removed membership in `tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json`, preserve the accepted inference_composition.py removal, add id-exact evidence and hidden-removal/balanced-substitution/extra-path negative controls in `tests/qualification/compat_x/`. Classifier, discovery heuristics and mechanical assertions stay unchanged. Do not re-pin unrelated inventory constants without a separate measured exact candidate-identity delta.

REPLAY-X uses PLAN_T-IGX-066-A as precedent. Exact proposed implementation write-set: a new `tests/qualification/roadmap_replay_x/_ec03_prod_delta.py` for owner-ticket-scoped records enumerated in `REPLAY_UNSCOPED_PATHS.jsonl`; wiring only those records and their measured qualification SHA into `tests/qualification/roadmap_replay_x/_prod_delta_disposition.py`; id-exact test evidence in a new `tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py`; additive scoped evidence in `docs/project/maintainers/qualification/ROADMAP_REPLAY_X_PROD_QUAL_DRIFT_LOG.md`; update `docs/project/maintainers/qualification/ROADMAP_REPLAY_X_ECAP_CURRENT_HEAD_AUDIT_REPORT.md` only after actual mechanical PASS; and the new owner ticket/plan. Every record must retain its actual owner ticket, commit provenance, changed-hunk contract impact, exact regression outcome and qualification SHA. Paths lacking a proven owner or adequate executed contract coverage remain excluded until that evidence is supplied. DUP-X pin remains `a7d83925b375b5f08eb0f175ced2c17fa026bba9`; no mechanical gate assertion changes. Acceptance: zero unscoped paths across all three roots, exact set comparison, full existing 16-node mechanical exit contract, six counters recomputed from actual outcomes, and negative tests detecting hidden removal, extra path and balanced substitution. Existing pre-FCS witness failures remain visible until the approved owner disposition is applied.

The existing REPLAY mechanical comparison also reports one stale scoped row: `intergrax/runtime/__init__.py` in `tests/qualification/roadmap_replay_x/_w06_eqo_prod_delta.py:109`. Both DUP-X and current HEAD blobs equal `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391` (empty tracked file). Add that fixture to the proposed write-set solely to remove this exact net-zero row after owner approval; preserve all other W06 records and assertions. Do not treat it as an absent file or broaden the existing absent-net-zero exception.

Option B: defer these exact path records to the relevant formal Arch-Freeze owners; EC-F05/F09 remain open and no historical acceptance changes. Consequence: no unsafe blanket acceptance, but formal historical closure remains blocked. Cost of A: one scoped owner batch plus only the path-specific witnesses still missing; no production rewrite or full W3 replay is requested. Neither option is silently selected or signed here.

## OD-EC-02-03 — W4 exact finding dispositions

Decision scope is precisely the existing 186 finding IDs in `W4_186_ACCOUNTING.jsonl`, with per-row `proposed_decision`, owner, evidence references and preserved acceptance criterion. Reuse existing corrections; no rewrite of corrected documents. For each documentary row with missing authorization, commission only the named owner's exact factual patch and its current write-set. For each existing OWNER_DECISION row, record its scoped disposition and reopen condition; do not waive substantive obligations through a documentation note. Keep five REQUALIFY rows bound to the existing W4-04 layer/PT-Q mapping and five NONE rows on the existing W4-05 justification. The five X-08 BLOCKS-impact findings remain operator-owned. No EXCEPTION_ACCEPTED, BLOCKS downgrade, accountable_person assignment or independent audit PASS is authorized by this draft. Option A (recommended): approve the finite per-ID owner action list as a work order, with acceptance deferred to the existing independent owners; Option B: retain those exact blocked rows and their current impact. Cost: only the named documentary/decision items, no additional product campaign or new registry.

## OD-EC-03-04 — current-head EDER steward currency delta

Review the exact before/after fields in `EDER_E02_PROPOSED_DELTA.jsonl`, with R1-R4 justifications for all1073 canonical rows in `EDER_E02_TRIAGE.jsonl` and histogram in `EDER_E02_SUMMARY.json`. Apply only the DP-02-safe measured fields to the existing `enterprise_debt_register/register.jsonl`, and synchronize its existing reconciliation head/count breakdowns through the steward ticket. Preserve meta-finding severity/track holds, duplicate survivor proof requirements, owner/accountable-person fields, lifecycle state, existing exceptions and BLOCKS/UNKNOWN impact. No alternate register is authorized. Option A (recommended): steward applies and independently samples the exact hashed delta; Option B: keep the proposal only. Acceptance:1073 unique reg_id values, no new owner/person or closure/exception/impact edits, histogram exactly matches the proposal and unresolved/meta-link rows remain explicit.

## OD-EC-03-05 — P2C critical event delivery and R6 configuration residuals

Owner reviews the four exact P2C node records and production exception traceback in `P2C_RESIDUALS.json`, plus the separate R6 OTLP configuration failures. The measured root is `ImportError: cannot import name 'LogData' from opentelemetry.sdk._logs` at `OtlpTransport.export`, wrapped by the existing fail-closed event-delivery boundary. The observed 502 responses must not be charged back to EC-F16 after lifecycle regression passes. No admission-authority correction is authorized.

Option A (recommended): authorize an observability owner correction limited to `intergrax/runtime/observability/exporters/otlp/otlp_transport.py`, `tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py`, `tests/unit/runtime/observability/test_otlp_http_transport.py`, and a new owner ticket/plan. Use the SDK API actually present in the locked environment, with direct real-adapter export coverage through a deterministic external collector boundary. No dependency version change, import monkeypatch, silent event drop, governance change or permissive fallback. Keep P2C assertions unchanged and replay the existing seven-node P2C contract after the adapter tests pass. The separate R6 operational-fixture follow-up is limited to `tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py` and its owner ticket, supplying the existing qualified OTLP endpoint/transport boundary rather than weakening production configuration refusal.

Option B: defer these exact residuals to their formal owner gates. Acceptance remains the original seven P2C behavior contracts, including in-flight ownership/release and tenant/identity continuity, real SDK adapter export with rejected-export fail-closed coverage, and the existing four R6 lifecycle contracts. R6 remains separate from SDK adapter acceptance. The additional nine owner-witness failures in `packages-d-e.xml` (two strict-harness dependency bindings, four scaffold revision-authority fixtures, three LKW active-governance identity fixtures) remain attached to the existing per-path owner tickets in `REPLAY_UNSCOPED_PATHS.jsonl`; this packet neither waives them nor expands their implementation scopes.


## Proposed OD-EC-02-01 residual scope (not approved)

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

## Lifecycle state

in_progress


## OD-EC-02-02 measured finite path sets

COMPAT additions: `intergrax/applications/_shared/host_orchestration_backend_spec_builder.py`, `intergrax/applications/_shared/host_orchestration_environment_resolution.py`, `intergrax/contracts/host_orchestration_environment.py`.

COMPAT additional removal: `intergrax/contracts/host_profile_slices.py`. The existing inference_composition.py removal is preserved.

REPLAY paths (all three roots enumerated; agents=0):

- `applications/governed_contractor_application/host/environment_profile.py` — owner governance/tickets/T-IGX-082-A.md, governance/tickets/T-IGX-083-A.md
- `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py` — owner governance/tickets/T-IGX-082-A.md, governance/tickets/T-IGX-083-A.md, governance/tickets/T-IGX-097-B.md
- `applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py` — owner governance/tickets/T-IGX-075-D.md
- `intergrax/applications/_shared/reliability_wiring.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/applications/_shared/skill_bridge_wiring.py` — owner governance/tickets/T-IGX-076-A.md, governance/tickets/T-IGX-080-A.md
- `intergrax/applications/contracts/environment_profile/presets.py` — owner governance/tickets/T-IGX-080-A.md
- `intergrax/fastapi_core/app_factory.py` — owner governance/tickets/T-IGX-097-A.md
- `intergrax/integrations/providers/message_bus/celery/config.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/integrations/providers/vector_store/milvus/rag_store.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/integrations/providers/vector_store/weaviate/rag_store.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/memory/contracts/provider_durability_evidence.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/prompts/registry/pin_config.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/prompts/registry/yaml_registry.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/queueing/providers/document_store/durable_wake_task_queue.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/queueing/providers/document_store/task_row_lease.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/queueing/worker/dispatcher.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/queueing/worker/execution.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/queueing/worker/registry.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/runtime/enterprise_reliability/default_provider_invocation_recovery_policy.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/runtime/execution/lab_reference_agent_runtime.py` — owner governance/tickets/T-IGX-043-A.md
- `intergrax/runtime/nexus/agents/reference_harness_runtime.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/runtime/nexus/session/document_store_session_storage.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/scaffold/canonical_host_templates.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/skills/execution_binding.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/skills/instruction_policy_pins.py` — owner governance/tickets/T-IGX-076-A.md
- `intergrax/skills/resolver.py` — owner governance/tickets/T-IGX-076-A.md

## OD-EC-02-03 per-finding proposed action

| Finding | Current evidence classification | Owner | Proposed decision |
|---|---|---|---|
| EQOA-A0-001 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A0-001: Owner to decide whether a register or index is needed.; no exception or impact downgrade without a signed OD. |
| EQOA-A0-002 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A0-002: Owner to decide whether a register or index is needed.; no exception or impact downgrade without a signed OD. |
| EQOA-A0-003 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A0-003: Owner to decide whether a register or index is needed.; no exception or impact downgrade without a signed OD. |
| EQOA-A0-004 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A0-004: Owner to decide whether a register or index is needed.; no exception or impact downgrade without a signed OD. |
| EQOA-A0-005 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A0-005: Owner to decide whether a register or index is needed.; no exception or impact downgrade without a signed OD. |
| EQOA-A0-006 | OWNER_DECISION_REQUIRED | ENT-AUDIT-X | Owner must record the scoped disposition for EQOA-A0-006: Owner to decide whether a register or index is needed.; no exception or impact downgrade without a signed OD. |
| EQOA-A0-007 | OWNER_DECISION_REQUIRED | PDC-X / IIAC-GOV-1 | Owner must record the scoped disposition for EQOA-A0-007: Re-pin per the PDC window plan (activation/rebind at the integrated baseline); do not edit the record outside that process.; no exception or impact downgrade without a signed OD. |
| EQOA-A0-008 | REQUALIFY_BOUND_TO_FORMAL_GATE | PDC-X (T-IGX-041-J EBH-7 re-pin) | Retain existing W4-04 layer/gate binding; no pre-FCS promotion. |
| EQOA-A1-001 | MISSING_OWNER_AUTHORIZATION | Roadmap owner (Operator) | Authorize only an owner-produced patch for EQOA-A1-001 satisfying: Roadmap owner reconciles the section 3.0.6 status line with the table and ledger.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-002 | MISSING_OWNER_AUTHORIZATION | Roadmap owner (Operator) / PROD-Q | Authorize only an owner-produced patch for EQOA-A1-002 satisfying: Roadmap owner expresses the scoped closure plus the open live slice in the section 2.2 vocabulary (closed scope + named residual).; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-003 | MISSING_OWNER_AUTHORIZATION | TRACE-X / PROD-Q owners | Authorize only an owner-produced patch for EQOA-A1-003 satisfying: Owner closes or re-labels the bookkeeping rows; ARCH-FREEZE entry counts OPEN rows mechanically.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-004 | MISSING_OWNER_AUTHORIZATION | Roadmap owner (Operator) | Authorize only an owner-produced patch for EQOA-A1-004 satisfying: Roadmap owner normalises statuses to the section 2.2 vocabulary plus structured qualifiers.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-005 | MISSING_OWNER_AUTHORIZATION | Roadmap owner (Operator) | Authorize only an owner-produced patch for EQOA-A1-005 satisfying: Roadmap owner decides which prose IDs are real sub-stages and gives them rows, or labels them as decision/gate IDs.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-006 | MISSING_OWNER_AUTHORIZATION | Roadmap owner (Operator) | Authorize only an owner-produced patch for EQOA-A1-006 satisfying: Roadmap owner appends a final ledger row per ID or corrects the table; closure must not be inferred from either alone.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-007 | NONE_JUSTIFICATION_REUSED | Roadmap owner (Operator) | Retain existing W4-05 five-row justification and w4_05_hold; no new exception approval. |
| EQOA-A1-009 | MISSING_OWNER_AUTHORIZATION | HARNESS residual owner (Harness AI program) / ARCH-FREEZE | Authorize only an owner-produced patch for EQOA-A1-009 satisfying: Owner to publish or cite the independent SCHED-01 audit verdict at 433ff5fb and update the record status; otherwise A2 should treat the acceptance as E1 and Campaign B re-verify SCHED-Q1..Q15 against 433ff5fb.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-010 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE / TRACE-X SSOT owner (SIGN-6_TRACE publication) | Authorize only an owner-produced patch for EQOA-A1-010 satisfying: Roadmap owner publishes the signed closure (or states the rows remain open) so status, dossier and ARCH-FREEZE counter agree; A2 should count the rows as open until then.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-011 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A1-011: Name an owner stage and closing evidence path for the live Redis idempotency-ledger run (or record explicit operator acceptance as a scoped limitation) before ARCH-FREEZE; add it to the freeze debt register.; no exception or impact downgrade without a signed OD. |
| EQOA-A1-013 | MISSING_OWNER_AUTHORIZATION | Roadmap S01 maintainers (PROD-Q stage owner) | Authorize only an owner-produced patch for EQOA-A1-013 satisfying: Owner to refresh the stale ledger sentences (L2129, L2145-L2147) to the current table-row state or mark them historical; no status change implied.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-014 | MISSING_OWNER_AUTHORIZATION | PROD-Q stage owner (roadmap S01) | Authorize only an owner-produced patch for EQOA-A1-014 satisfying: Owner to add rows (or an explicit prose-only registry) for PROD-Q-R1, PROD-Q-P1, D03-A/B/C and IMPL-01 chain with status, owner and closure condition, and refresh L2128.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-016 | NONE_JUSTIFICATION_REUSED | Operator / ARCH-FREEZE | Retain existing W4-05 five-row justification and w4_05_hold; no new exception approval. |
| EQOA-A1-017 | OWNER_DECISION_REQUIRED | Operator (roadmap status) / TOOL-LIFE-X stage owner | Owner must record the scoped disposition for EQOA-A1-017: Owner decides the label (e.g. CLOSED - SCOPED, ACCEPTANCE CONDITIONAL) or completes the re-audit authorised by OD-ROUTE-DS3 at a post-correction SHA; until then downstream consumers must not cite TOOL-LIFE-X as independently accepted.; no exception or impact downgrade without a signed OD. |
| EQOA-A1-018 | OWNER_DECISION_REQUIRED | Operator / DIST-SCALE-X stage owner | Owner must record the scoped disposition for EQOA-A1-018: Record the independent audit outcome (or an explicit operator waiver) for DIST-SCALE-X and align SCENARIO-GATE wording with scoped operator acceptance.; no exception or impact downgrade without a signed OD. |
| EQOA-A1-019 | MISSING_OWNER_AUTHORIZATION | Roadmap maintainers (EBH-6 stage owner) | Authorize only an owner-produced patch for EQOA-A1-019 satisfying: Add the ledger row (SHAs, OD-EBH6-08, record links) and move the closure sentence to the status cell.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-020 | MISSING_OWNER_AUTHORIZATION | PDC-X program owner | Authorize only an owner-produced patch for EQOA-A1-020 satisfying: Refresh the PDC-X row text, ledger L2163 and PDC_INDEX phase table to the true phase and cite the P8 verdict and blocker list.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-022 | MISSING_OWNER_AUTHORIZATION | Roadmap maintainers | Authorize only an owner-produced patch for EQOA-A1-022 satisfying: Remove the placeholder or replace it with the explicit list of remaining stage IDs.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-023 | MISSING_OWNER_AUTHORIZATION | Autonomous Work / Integrations (AW-7C) | Authorize only an owner-produced patch for EQOA-A1-023 satisfying: Owner to add closure rows (or an explicit subsumption statement with SHAs) for AW-7C-P2..CERT, and refresh the stale READY FOR AUDIT headers; Campaign B may check whether 2fab207f contains the P2-CERT test gates.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A1-024 | MISSING_OWNER_AUTHORIZATION | Governance domain | Authorize only an owner-produced patch for EQOA-A1-024 satisfying: Owner to record the GR-10 acceptance SHA in the ledger or state that GOV-X1-FINAL subsumes it.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-001 | OWNER_DECISION_REQUIRED | TOOL-LIFE-X / Roadmap owner (Operator) | Owner must record the scoped disposition for EQOA-A2-001: Owner re-labels TOOL-LIFE-X in the section 2.2 vocabulary or obtains the re-audit; corrects L2154.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-002 | OWNER_DECISION_REQUIRED | ARCH-FREEZE / Operator | Owner must record the scoped disposition for EQOA-A2-002: Operator decides: independent exact-SHA re-audit of the three stages, or an explicit amendment of the L499 wording with evidence. EQO-A changes no status.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-004 | OWNER_DECISION_REQUIRED | HIST campaign / TOOL-LIFE-X owner | Owner must record the scoped disposition for EQOA-A2-004: Owner decides whether the HELD fix 030-C and the test reconciliations are published, abandoned or superseded, and records it in the registry.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-006 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | IIAC-GOV-1 / EVOL-X owners | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A2-007 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | Stage owners / ARCH-FREEZE | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A2-008 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A2-008: Operator confirms the audit basis per stage (or supplies audit reports/digests) and the roadmap cites them; CAMPAIGN_B may re-execute the CERT suites.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-010 | MISSING_OWNER_AUTHORIZATION | Autonomous Work / Integrations | Authorize only an owner-produced patch for EQOA-A2-010 satisfying: Add ledger rows for the missing children or state that they are folded into the parent certification.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-011 | MISSING_OWNER_AUTHORIZATION | Roadmap owner | Authorize only an owner-produced patch for EQOA-A2-011 satisfying: State the audited code commit per stage or declare the docs commit explicitly as a tree pin.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-012 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Integrations domain | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A2-013 | NONE_JUSTIFICATION_REUSED | HARNESS program | Retain existing W4-05 five-row justification and w4_05_hold; no new exception approval. |
| EQOA-A2-014 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE | Authorize only an owner-produced patch for EQOA-A2-014 satisfying: Update L1931 to the scoped acceptance (G6 3d96691f, closure doc 950097ea) and refresh residual BLOCKER rows; coordinate with the B8 OD-register staleness finding.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-015 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE | Authorize only an owner-produced patch for EQOA-A2-015 satisfying: Owner to cite the audit record or relabel L1939 as operator-accepted; commit the G6 wave-1 report (or its digest and key results) under qualification/ and state the independence basis.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-016 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | PDC-X | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A2-017 | OWNER_DECISION_REQUIRED | PDC-X | Owner must record the scoped disposition for EQOA-A2-017: Run the P8 re-audit of the repair loop, then P7-CERT/P9 closure; no EQO action beyond recording.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-018 | MISSING_OWNER_AUTHORIZATION | SCENARIO-FACTORY-X | Authorize only an owner-produced patch for EQOA-A2-018 satisfying: Update L500 implementation-status sentence to reflect the docs closeout.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-020 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A2-020: Owner to supply audit record references (session id, auditor basis, log digests) or record the acceptances as operator-only/delegated in the checklist.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-021 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | ARCH-FREEZE | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A2-022 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A2-022: Operator/ARCH-FREEZE owner states which wording governs: amend 2.0.3 and L499 to name PROD-Q [x]-scoped plus a tracked live-slice item, or revert the checkbox; add stage rows/checkboxes for PROD-Q-P1 and PROD-Q-R1.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-026 | EXACT_BLOCKER | QUAL-X / SKILL-X / TOOL-LIFE-X owners | Authorize only an owner-produced patch for EQOA-A2-026 satisfying: Publish the audit reports/logs (or digests plus reproducible commands) as tracked evidence, or state explicitly that these acceptances are process-level only.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-028 | MISSING_OWNER_AUTHORIZATION | TOOL-LIFE-X | Authorize only an owner-produced patch for EQOA-A2-028 satisfying: Replace P0 76a98cb3 with f5c9330973f7af7ea1d19fbbd2afd13942faac43 in L2154.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-029 | MISSING_OWNER_AUTHORIZATION | EBH-6 stage owner / Operator | Authorize only an owner-produced patch for EQOA-A2-029 satisfying: Owner records auditor identity/session and independence basis for E01-PRE-01/E02-AUD-01/B6, or re-accepts via an IIAC or delegated session.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-032 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE | Authorize only an owner-produced patch for EQOA-A2-032 satisfying: Owner reconciles the register with the roadmap (mark ODs superseded by IIAC/PDC-X closures or open the missing ODs).; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-033 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | Stage owners | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A2-034 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A2-034: Operator to record an explicit ruling on C5 and C8 (accept or void) and have the roadmap status re-confirmed against it.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-035 | REQUALIFY_BOUND_TO_FORMAL_GATE | PDC-X | Retain existing W4-04 layer/gate binding; no pre-FCS promotion. |
| EQOA-A2-036 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | ENT-AUDIT-X | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A2-037 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A2-037: Operator decision: enable required checks on development or re-rule OD-ENT-02 sufficiency; until then keep FRZ-AUD-10 scoped.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-038 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A2-038: Keep verdicts scoped as internal agent certification; add host-issued session identity or an operator-countersigned handoff before any unscoped claim.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-039 | MISSING_OWNER_AUTHORIZATION | Roadmap owner | Authorize only an owner-produced patch for EQOA-A2-039 satisfying: Roadmap owner to sync these cells; no verdict change.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-040 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A2-040: Archive the log under iiac_evidence or restate it as E1; operator to settle G-SKILL.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-041 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A2-041: Roadmap owner cites the audit artifacts (report, auditor/session, digest) per stage, or records an explicit scoped acceptance of these historical closures; Campaign B may re-execute the named gates.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-042 | OWNER_DECISION_REQUIRED | ARCH-FREEZE (HARNESS program) | Owner must record the scoped disposition for EQOA-A2-042: Owner supplies the acceptance artifact or aligns the record and roadmap to one status.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-044 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | HARNESS program | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A2-045 | MISSING_OWNER_AUTHORIZATION | Harness program owner | Authorize only an owner-produced patch for EQOA-A2-045 satisfying: Owner adds acceptance stamp plus audit reference (or states the acceptance basis) to both records, or parent treats W7/W8 closure as roadmap-claim only.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A2-046 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | Harness program owner | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A2-048 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A2-048: Parent decides whether a historical-acceptance basis statement is needed for ARCH-FREEZE entry.; no exception or impact downgrade without a signed OD. |
| EQOA-A2-050 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A2-050: Owner attaches the actual audit records (or an operator ratification of the historical acceptance) per closing SHA, or ROADMAP-REPLAY-X / EBH-7 Protocol 03 explicitly re-accepts the 28 FRZ rows with a named independence basis.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-001 | MISSING_OWNER_AUTHORIZATION | FRZ checklist owner (Operator) | Authorize only an owner-produced patch for EQOA-A3-001 satisfying: Checklist owner moves scope qualifiers to a separate column, fixes the L47 sentence and removes prose from inside the table.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-002 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE | Authorize only an owner-produced patch for EQOA-A3-002 satisfying: ARCH-FREEZE owner regenerates the matrix at the freeze SHA (the ARCH-FREEZE closure runbook already plans it); do not use it as current status.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-003 | MISSING_OWNER_AUTHORIZATION | PDC-X | Authorize only an owner-produced patch for EQOA-A3-003 satisfying: PDC-X owner regenerates PDC_INDEX counts at the next re-pin.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-005 | MISSING_OWNER_AUTHORIZATION | FRZ checklist owner (Operator) | Authorize only an owner-produced patch for EQOA-A3-005 satisfying: Checklist owner replaces the token with the intended stage ID.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-006 | MISSING_OWNER_AUTHORIZATION | FRZ checklist owner (Operator) | Authorize only an owner-produced patch for EQOA-A3-006 satisfying: Checklist owner adds the evidence-log reference or SHA to each row.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-007 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A3-007: Keep the limitations visible in the ARCH-FREEZE handoff; decide at freeze whether OPEN-BP-01 must be live or may remain compensating.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-008 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A3-008: Owner to supply evidence or a documented scope/N-A decision per row, or record them as explicit ARCH-FREEZE conditions.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-009 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE | Authorize only an owner-produced patch for EQOA-A3-009 satisfying: Reconcile: add EBH-5/EBH-6 evidence references or drop the closer tokens.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-010 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A3-010: Operator decision OD-EBH6-01 to ratify or remediate; update TYP-01/TYP-03 text accordingly.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-012 | REQUALIFY_BOUND_TO_FORMAL_GATE | TENANT-X / PDC-X D2 | Retain existing W4-04 layer/gate binding; no pre-FCS promotion. |
| EQOA-A3-013 | REQUALIFY_BOUND_TO_FORMAL_GATE | TENANT-X / ARCH-FREEZE | Retain existing W4-04 layer/gate binding; no pre-FCS promotion. |
| EQOA-A3-014 | OWNER_DECISION_REQUIRED | COMPAT-X / STATE-X / PDC-X D8 | Owner must record the scoped disposition for EQOA-A3-014: At ARCH-FREEZE, have an independent session review the id-exact deltas and classifications and update the checklist rows to cite them.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-015 | MISSING_OWNER_AUTHORIZATION | Operator | Authorize only an owner-produced patch for EQOA-A3-015 satisfying: Replace the wildcard by explicit stage IDs and mark the TRC narrative as historical.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-016 | OWNER_DECISION_REQUIRED | CTRL-X / ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A3-016: Owner decides: fix the agents or amend the allowlist with evidence, and add the gate to the CTRL-X proof inventory or reclassify CX-08/CX-10 scope.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-017 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | HARNESS-FINAL owner / ARCH-FREEZE | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A3-018 | MISSING_OWNER_AUTHORIZATION | STATE-X owner | Authorize only an owner-produced patch for EQOA-A3-018 satisfying: Correct the citations and make the existence gate check every name; align support-module resolutions with the accepted PASS.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-020 | MISSING_OWNER_AUTHORIZATION | Checklist maintainer | Authorize only an owner-produced patch for EQOA-A3-020 satisfying: Name the GX2 invariant or node per row, cite EBH-4 where it is a closer, and add CTRL-X/HARNESS-FINAL log entries.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-021 | OWNER_DECISION_REQUIRED | ARCH-FREEZE / PDC-X | Owner must record the scoped disposition for EQOA-A3-021: Owner to name, per row, the audit/promotion vehicle (PDC-X workstream or ENT-AUDIT-X Population E) and either promote with independent evidence, mark live-scoped, or record N/A with evidence before ARCH-FREEZE.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-022 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A3-022: Owner decision: either extend the Path B live-scoped list or split SEC-05/06/07 and SEC-04 into architecture-scoped and live-scoped obligations.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-023 | MISSING_OWNER_AUTHORIZATION | QUAL-X / TOOL-LIFE-X stage owners | Authorize only an owner-produced patch for EQOA-A3-023 satisfying: Owner to update closing-stage tokens (add TOOL-LIFE-X where in scope; name the Population E / ENT-AUDIT-X or PDC-X vehicle for REG rows).; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-024 | MISSING_OWNER_AUTHORIZATION | CTRL-X / QUAL-X / PDC-X D6 | Authorize only an owner-produced patch for EQOA-A3-024 satisfying: Owner to supply evidence or assign a work item per row; mirror the QUAL-X-P5 definition into the FRZ-REG-10 row (still not PASS without independent audit).; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-025 | OWNER_DECISION_REQUIRED | PROD-Q / ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A3-025: Owner to (a) state per row which part is architecture-scoped vs live-scoped, (b) cite the existing P3 evidence in PRD-06/11, (c) schedule independent audit and promotion of the architecture-scoped parts before ARCH-FREEZE.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-026 | OWNER_DECISION_REQUIRED | ARCH-FREEZE B7 (T-B7-PROMOTE-BND) | Owner must record the scoped disposition for EQOA-A3-026: Downgrade BND-05 to QUALIFICATION_GAP or add a construction/composition-ownership gate (closed-world scan of cross-layer constructors) before the row enters the audit queue; cross-reference HIST-F-BND-03B in the row.; no exception or impact downgrade without a signed OD. |
| EQOA-A3-028 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | ARCH-FREEZE B7 (T-B7-PROMOTE-BND) | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A3-029 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE | Authorize only an owner-produced patch for EQOA-A3-029 satisfying: Add the exact audit/closure SHA and a SCOPED marker (or a pointer to the IIAC verdict record) to these rows at the next checklist maintenance; no status change.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A3-030 | REQUALIFY_BOUND_TO_FORMAL_GATE | ARCH-FREEZE | Retain existing W4-04 layer/gate binding; no pre-FCS promotion. |
| EQOA-A4-002 | OWNER_DECISION_REQUIRED | SKILL-X / durability owner | Owner must record the scoped disposition for EQOA-A4-002: Owner derives is_durable from the backing store capability (or adds a store-level durability attestation) and adds a negative test.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-003 | OWNER_DECISION_REQUIRED | ARCH-FREEZE (FRZ-BND-03 owner) | Owner must record the scoped disposition for EQOA-A4-003: Operator/ARCH-FREEZE owner decides which reading is canonical; then either relocate/classify the imports (documented seam) or amend the invariant and gate with evidence. EQO-A changes nothing.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-004 | OWNER_DECISION_REQUIRED | ARCH-FREEZE / Tier-2 agents owners | Owner must record the scoped disposition for EQOA-A4-004: Owner decides: fix the agents, or amend the gate allowlist with evidence. Check CI status for the baseline SHA (read-only GET) in the audit.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-005 | MISSING_OWNER_AUTHORIZATION | Dependency governance owner (DEP4) | Authorize only an owner-produced patch for EQOA-A4-005 satisfying: Owner reconciles pyproject core dependencies with DEPENDENCY_OWNERSHIP.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A4-008 | NONE_JUSTIFICATION_REUSED | EQO-A executor / Operator | Retain existing W4-05 five-row justification and w4_05_hold; no new exception approval. |
| EQOA-A4-009 | OWNER_DECISION_REQUIRED | Nexus/Execution owner | Owner must record the scoped disposition for EQOA-A4-009: Document the fallback as an explicit policy or remove it (fail closed); add a test for the no-match case.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-010 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Governance domain owner; EBH-6 / FRZ-DOC rows | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A4-011 | OWNER_DECISION_REQUIRED | Platform Foundation domain owner; ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A4-011: Either implement/close TL-FIX-A with an executable classifier, or state in the owner doc which part of enforcement EBH-3/4 certified; name one owner for the layer model and cross-link the others.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-012 | OWNER_DECISION_REQUIRED | ARCH-FREEZE / roadmap owner | Owner must record the scoped disposition for EQOA-A4-012: Add roadmap rows (or an explicit supersession note) and a dossier for EBH-2A..2D, or map those gates to an existing closed stage.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-013 | OWNER_DECISION_REQUIRED | ARCH-FREEZE / roadmap owner | Owner must record the scoped disposition for EQOA-A4-013: Decide whether the Decision System is certified through an existing stage (for example a PDC workstream) or needs its own roadmap row; record the DS-E2E-15J records' status in the roadmap.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-014 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Agent contracts domain owner | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A4-016 | OWNER_DECISION_REQUIRED | LLM domain owner (EBH-2E) / ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A4-016: Owner decision: declare one sanctioned host resolver (or make one delegate to the other), name it in LLM_ADAPTERS.md, and add a gate that rejects a second resolve_llm_adapter definition. Campaign B should execute both paths with routing_profile set to confirm the behavioral difference.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-017 | OWNER_DECISION_REQUIRED | Modality / model_inference owner (PDC-X D3 MODEL-RUNTIME) | Owner must record the scoped disposition for EQOA-A4-017: Owner decision: either fail closed (typed unconfigured error) / mark results with an explicit stub provenance flag, or document the stub fallback as harness-only and make it unreachable from production profiles. Campaign B: confirm whether any production profile can select slug vision_serving / huggingface_inference without the env variable.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-018 | MISSING_OWNER_AUTHORIZATION | LLM domain owner (EBH-2E) / Modality owner | Authorize only an owner-produced patch for EQOA-A4-018 satisfying: Route image captioning through LLMAdapter (describe_image / multimodal messages) or move it behind a provider module; add ollama and the other LLM SDK roots (anthropic, google.genai, mistralai, cohere, ollama) to both agent gate scripts and add a Tier-0 gate for intergrax/ outside llm_adapters/providers and rag/embedding/providers.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A4-019 | OWNER_DECISION_REQUIRED | CONFIG-X / RAG / Notifications owners | Owner must record the scoped disposition for EQOA-A4-019: Owner decision per selector: fail closed or explicit 'disabled'/'harness' mode; extend the CONFIG-X scan to vendor-slug string defaults and add a negative test per selector. Campaign B: confirm production composition always passes an explicit embedding/vector/notification choice.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-021 | MISSING_OWNER_AUTHORIZATION | MCP-SERVER-X owner | Authorize only an owner-produced patch for EQOA-A4-021 satisfying: Owner updates the status line and component wording of the feature architecture and plan docs to the closed state.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A4-022 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Tools domain owner | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A4-023 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Tools / Marketplace / Platform Plugins owners | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A4-024 | OWNER_DECISION_REQUIRED | STATE-X owner / CONFIG-X owner | Owner must record the scoped disposition for EQOA-A4-024: Owner to decide whether Tier-1 openers are sanctioned composition roots; if not, require injection (fail closed in PRODUCT profile) and add the path to the CONFIG-X/STATE-X closed-world inventory.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-028 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | ARCH-FREEZE | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A4-029 | MISSING_OWNER_AUTHORIZATION | Memory domain owner | Authorize only an owner-produced patch for EQOA-A4-029 satisfying: Qualify the doc status as domain-ledger scope, or add the closure to the roadmap ledger.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A4-030 | OWNER_DECISION_REQUIRED | Memory domain owner | Owner must record the scoped disposition for EQOA-A4-030: Document the in-memory org/session fallbacks per backend, or extend admission to cover them.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-032 | OWNER_DECISION_REQUIRED | PROD-Q | Owner must record the scoped disposition for EQOA-A4-032: Make an enabled OTLP profile without endpoint fail at composition (as distributed OTLP does); require an explicit sandbox manager in STRICT; surface guardrail engine downgrade as a typed signal. Record as accepted limitation if intentional.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-033 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | ARCH-FREEZE | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A4-035 | OWNER_DECISION_REQUIRED | PROD-Q | Owner must record the scoped disposition for EQOA-A4-035: Fail closed (or mark capacity unqualified in diagnostics) when a PRODUCT/STRICT host has production adapters enabled and backend kind is in_memory; reconcile ELASTIC doc line 179 with wiring.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-036 | OWNER_DECISION_REQUIRED | PROD-Q | Owner must record the scoped disposition for EQOA-A4-036: Raise on KAFKA/RABBITMQ (or when production_mode is true) instead of rewriting; document INTERGRAX_QUEUE_BACKEND; add a negative test.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-038 | MISSING_OWNER_AUTHORIZATION | EVOL-X / ENT-AUDIT-X / PDC-X owners (ARCH-FREEZE documentation) | Authorize only an owner-produced patch for EQOA-A4-038 satisfying: Owners refresh status headers to the closed/accepted state with date and SHA, or mark them explicitly historical; correct the matrix row to say shim retained (0 importers).; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A4-041 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE documentation; QUAL-X owner | Authorize only an owner-produced patch for EQOA-A4-041 satisfying: Add architecture-layer owner entries (or explicit pointers) for QUAL-X, the evidence plane and RI-01, and register the five agents.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A4-043 | OWNER_DECISION_REQUIRED | PROOF_RECEIPTS owner / LKW-PROOF-04..05 | Owner must record the scoped disposition for EQOA-A4-043: Operator decides whether LKW proof receipts may be cited as certification evidence before the provenance fields exist; until then cite them only as historical evidence.; no exception or impact downgrade without a signed OD. |
| EQOA-A4-046 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A4-046: Owner decision: name a canonical architecture owner doc for VBN (or declare roadmap 3.0.8 plus the evidence spec as the owner in DOCUMENTATION_MAP) and state who refreshes the closed-world inventory after ARCH-FREEZE.; no exception or impact downgrade without a signed OD. |
| EQOA-A5-001 | OWNER_DECISION_REQUIRED | Integrations owner / ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A5-001: Either narrow the stage claim to the platform tree in the roadmap/FRZ text or extend the gate scan root to agents/ and applications/ (with an allowlist).; no exception or impact downgrade without a signed OD. |
| EQOA-A5-004 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | Harness / TOOL-LIFE-X owner | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A5-005 | EXACT_BLOCKER | Tools domain owner | Authorize only an owner-produced patch for EQOA-A5-005 satisfying: Cite b466e0a/b672811 as the code-state SHAs in the ADR3 ledger rows.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A5-006 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A5-006: Add a per-stage 'gate files + enforcement files' list to closure rows so drift can be computed mechanically.; no exception or impact downgrade without a signed OD. |
| EQOA-A5-007 | REQUALIFY_BOUND_TO_FORMAL_GATE | ROADMAP-REPLAY-X / PDC-X | Retain existing W4-04 layer/gate binding; no pre-FCS promotion. |
| EQOA-A5-008 | EXACT_BLOCKER | ARCH-FREEZE | Authorize only an owner-produced patch for EQOA-A5-008 satisfying: Record that the EBH-5/6/7 boundary claims predate the fix and hold only from 8bfee643f; keep the new gate in the freeze selection; extend dynamic-import scanning from intergrax/cli to all of intergrax/; get the independent audit that T-IGX-033-A says is still to follow.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A5-009 | OWNER_DECISION_REQUIRED | DIST-SCALE-X | Owner must record the scoped disposition for EQOA-A5-009: Mark envelopes as pre-D7 in the freeze packet, or re-run the P5/P6 physical batch at the integrated baseline. Fix the A5 surface derivation for doc-pin cert SHAs.; no exception or impact downgrade without a signed OD. |
| EQOA-A5-011 | REQUALIFY_BOUND_TO_FORMAL_GATE | TENANT-X stage owner / ARCH-FREEZE | Retain existing W4-04 layer/gate binding; no pre-FCS promotion. |
| EQOA-A5-013 | NONE_JUSTIFICATION_REUSED | PDC-X D6 / TENANT-X owner | Retain existing W4-05 five-row justification and w4_05_hold; no new exception approval. |
| EQOA-A5-014 | MISSING_OWNER_AUTHORIZATION | PRE-ENT campaign owner (T-IGX-034-A) / Operator | Authorize only an owner-produced patch for EQOA-A5-014 satisfying: Owner adds a dated supersession note to the OD-HIST04-A row (or a new ticket per D-W6-07) stating that EVOL-X formal closure is recorded in roadmap section 5; do not edit the closed settlement silently.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A6-001 | OWNER_DECISION_REQUIRED | ENT-AUDIT-X | Owner must record the scoped disposition for EQOA-A6-001: See the linked A6 findings.; no exception or impact downgrade without a signed OD. |
| EQOA-A6-002 | OWNER_DECISION_REQUIRED | Delivery DevOS / IIAC-GOV-1 | Owner must record the scoped disposition for EQOA-A6-002: Owner adds a mechanical delegation-reference check (tracked file at an ancestor SHA, delegate session != implementer session) to the validators, and repairs the four references.; no exception or impact downgrade without a signed OD. |
| EQOA-A6-003 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | ENT-AUDIT-X | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A6-005 | MISSING_OWNER_AUTHORIZATION | ENT-AUDIT-X | Authorize only an owner-produced patch for EQOA-A6-005 satisfying: ENT-AUDIT-X owner corrects the mapping data; no code change by EQO-A.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A6-006 | OWNER_DECISION_REQUIRED | ENT-AUDIT-X | Owner must record the scoped disposition for EQOA-A6-006: ENT-AUDIT-X owner makes the semantic wrappers fail (or report SKIPPED_ENV) when the env gate is off in certifying modes; replace the debt gate by a content check of OPEN debt rows.; no exception or impact downgrade without a signed OD. |
| EQOA-A6-008 | MISSING_OWNER_AUTHORIZATION | ENT-AUDIT-X | Authorize only an owner-produced patch for EQOA-A6-008 satisfying: Owner reports the promoted state in the report header (not only the exit code).; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A7-001 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | ENT-AUDIT-X | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A7-002 | MISSING_OWNER_AUTHORIZATION | ARCH-FREEZE / Observability / platform | Authorize only an owner-produced patch for EQOA-A7-002 satisfying: Owners refresh the registers or mark them superseded; domain docs decide the status.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A7-004 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | platform | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A7-005 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A7-005: Track via ARCH-FREEZE B7 promotion tickets; no action in Campaign A.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-006 | MISSING_OWNER_AUTHORIZATION | EBH-6 owner | Authorize only an owner-produced patch for EQOA-A7-006 satisfying: Refresh or mark both registers historical/superseded; align layer status with the EBH-6 closure record.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A7-008 | OWNER_DECISION_REQUIRED | EBH-7 owner / Operator | Owner must record the scoped disposition for EQOA-A7-008: Give each a closure criterion and owner decision or accept explicitly as scoped limitation.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-010 | OWNER_DECISION_REQUIRED | EBH-7 / DUP-X owners | Owner must record the scoped disposition for EQOA-A7-010: Name the receiving owner/record for each deferral.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-011 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | DUP-X / EBH-6 owners | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A7-012 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | PDC-X | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A7-014 | OWNER_DECISION_REQUIRED | PDC-X | Owner must record the scoped disposition for EQOA-A7-014: Per-row re-verdict in the P9 debt register: close, or convert to explicit Operator-accepted exceptions with owner and reopen condition.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-015 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A7-015: Give each chain a named owner stage, re-rate F-D7-20, and record reopen conditions in the P9 debt register.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-016 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | PDC-X D1/D2/D6/D7/D8 | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A7-017 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A7-017: Operator confirms or re-signs the seven answers; owner marks the register rows superseded by the addendum.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-018 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A7-018: Reassign each item to an open owner or record an explicit accepted-limitation decision before ARCH-FREEZE.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-019 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A7-019: Operator classifies each row as architecture-scoped (close with evidence) or live-scoped (amend L66) and names an owner.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-020 | MISSING_OWNER_AUTHORIZATION | TRACE-X / roadmap owner | Authorize only an owner-produced patch for EQOA-A7-020 satisfying: Roadmap owner marks the rows superseded/closed or states that lineage rows are excluded from the OPEN count.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A7-022 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | MCP-SERVER-X | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A7-023 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A7-023: Assign a named owner and ticket id, or an explicit accepted-limitation record, to each.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-024 | MISSING_OWNER_AUTHORIZATION | HIST campaign / roadmap owner | Authorize only an owner-produced patch for EQOA-A7-024 satisfying: Owner refreshes the registers or marks them point-in-time (2026-11-09).; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A7-025 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A7-025: Operator to re-affirm the QUAL-X/SKILL-X/route/SSOT decisions in a repo-tracked operator signature, or publish the delegation record under a tracked path with a git SHA.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-026 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Operator / ticket owners | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A7-027 | OWNER_DECISION_REQUIRED | Operator | Owner must record the scoped disposition for EQOA-A7-027: Operator to approve or reject OD-EBH5-05; give F02-14 an owner and exit condition; confirm no open Class C items in DUP_X_FINDINGS_REGISTER.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-029 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A7-029: Operator to schedule the chain; fix the register markup (leading pipes) so tooling counts the rows.; no exception or impact downgrade without a signed OD. |
| EQOA-A7-032 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | EBH-6 / DUP-X | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A7-033 | MISSING_OWNER_AUTHORIZATION | Register owners (Operator) | Authorize only an owner-produced patch for EQOA-A7-033 satisfying: Register owners assign owners.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A7-034 | MISSING_OWNER_AUTHORIZATION | Register owners (Operator) | Authorize only an owner-produced patch for EQOA-A7-034 satisfying: Owners add severity and reopen conditions at the next register refresh.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A7-035 | MISSING_OWNER_AUTHORIZATION | Register owners (Operator) | Authorize only an owner-produced patch for EQOA-A7-035 satisfying: Owners regenerate or retire snapshot registers at the freeze SHA.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A7-036 | OWNER_DECISION_REQUIRED | Roadmap owner / PDC-X | Owner must record the scoped disposition for EQOA-A7-036: Owners confirm that each chain ends at a stage that owns the concern; the PDC-X D7 drain-seam chain (R014) is the clearest case.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-001 | MISSING_OWNER_AUTHORIZATION | PDC-X D5 (reconciliation PDC-D5-R016) | Authorize only an owner-produced patch for EQOA-A8-001 satisfying: Owner to either restore a short tombstone CRITIC_VERIFICATION.md that points to DECISION_VERIFICATION, or drop row #18 and the broken links; and restate FRZ-CTL-05's owner as the Decision Verification doc.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A8-002 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A8-002: Owner to mark these hub statements as historical or scoped (naming the roadmap stage that actually closes them: EBH-2H, EBH-2G, HARNESS-W5/TRACE-X) and to state that they are not an ARCH-FREEZE closure; Campaign B may replay the cited qualification records.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-003 | OWNER_DECISION_REQUIRED | ARCH-FREEZE (DUP-X scope) | Owner must record the scoped disposition for EQOA-A8-003: Owner to decide per model whether the Tier-0 slice is the canonical contract (and Tier-3 imports it) or a deliberate projection, add a parity test, and state this in the domain hubs; Campaign B can confirm DUP-X scope.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-004 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A8-004: Owner to record, for each of the five domains, either the roadmap stage/FRZ family that covers it or an explicit scoped exclusion; Campaign B to check whether HARNESS-FINAL actually covers planner/classifier and CodeCraft paths.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-005 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | PDC-X D1/D2 and domain owners | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A8-007 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Domain owners | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A8-008 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Stage owner (AW / Capability Catalog) | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A8-009 | MISSING_OWNER_AUTHORIZATION | AW stage owner | Authorize only an owner-produced patch for EQOA-A8-009 satisfying: Update the claim/maturity boundary to the current AW stage and list the implemented slice explicitly.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A8-010 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | ERL stage owner / C17 | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |
| EQOA-A8-011 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | COMPAT-X owner | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A8-012 | OWNER_DECISION_REQUIRED | PROOF_RECEIPTS owner | Owner must record the scoped disposition for EQOA-A8-012: State tenant/retention/failure ownership or declare the proof store out of tenant scope.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-013 | OWNER_DECISION_REQUIRED | ARCH-FREEZE | Owner must record the scoped disposition for EQOA-A8-013: Operator decides whether these domains need a stage/FRZ mapping before ARCH-FREEZE or are outside its scope.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-014 | OWNER_DECISION_REQUIRED | A4 / Operator | Owner must record the scoped disposition for EQOA-A8-014: Add concerns or document them as satellite domains.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-015 | ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE | Domain owners | Retain prior factual correction and cited owner evidence; independent acceptance unchanged. |
| EQOA-A8-016 | MISSING_OWNER_AUTHORIZATION | PLATFORM_PLUGINS owner | Authorize only an owner-produced patch for EQOA-A8-016 satisfying: Qualify the closure sentence as domain-program closure, not freeze acceptance.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A8-017 | OWNER_DECISION_REQUIRED | PDC-X D8 | Owner must record the scoped disposition for EQOA-A8-017: Track reopen conditions in PDC-X; refresh the status line.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-018 | MISSING_OWNER_AUTHORIZATION | EVOL-X / MCP-SERVER-X / SFX / PDC-X doc owners | Authorize only an owner-produced patch for EQOA-A8-018 satisfying: Stage owners reduce each hub to a status-neutral pointer to the dossier/roadmap row or update the status block; for the PDC matrix header, align with PDC_INDEX at the next PDC-X docs batch (PDC is in flight, so no verdict implied).; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A8-019 | EXACT_BLOCKER | Docs governance / feature owners | Authorize only an owner-produced patch for EQOA-A8-019 satisfying: Owner decides per file: promote (add plan hub), demote to a satellite of the parent feature, or index in the README; extend the gate to list unindexed files. No product change.; retain all BLOCKS/FRZ classifications and historical independent verdicts. |
| EQOA-A8-021 | OWNER_DECISION_REQUIRED | Operator / roadmap owner | Owner must record the scoped disposition for EQOA-A8-021: Operator decides per feature: register as historical/out-of-program (status wording 'feature-local, not IIAC certified') or map to a stage/FRZ family; no re-certification implied by this audit.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-022 | OWNER_DECISION_REQUIRED | MCP-SERVER-X owner / PROD-Q | Owner must record the scoped disposition for EQOA-A8-022: Carry R-P8-01 and R-P7-04/06 into the ARCH-FREEZE handoff as explicit conditions; production auth bypass proof stays with PROD-Q.; no exception or impact downgrade without a signed OD. |
| EQOA-A8-023 | ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION | Feature doc owners | Reuse exact existing documentary correction/disposition; owner validates any remaining substantive closure condition; no document rewrite or certification promotion. |


## Raw evidence storage

Fourteen authentic execution/typing outputs retain their original path, SHA-256 and size as archive-entry records in `EVIDENCE_INDEX.json`. Their exact bytes are tracked in [raw_execution_evidence.zip](raw_execution_evidence.zip): eight `.log`, three `.xml`, and three raw CLI typing `.json` outputs. This preserves authentic traceback whitespace and full machine-readable typing diagnostics without weakening Git whitespace checks. All substantive accounting, residual and register JSON/JSONL records remain ordinary tracked text. The archive is part of this GitHub evidence packet; no manual cross-session attachment is required.

## Additional explicit lifecycle exception qualification

The six prior passing lifecycle witnesses are reused. Only the two new parameterized exception cases were executed; both PASS. Plain core and MCP-mounted core each propagate the exact sentinel object (including a possible MCP task-group wrapper) while shutting down the owned counting adapter exactly once. No runtime source or admission authority changed.

Source commit: `833cb7a9707495fd3a83a154603b433fd05e0fe0`; source tree: `8a02034e7a0ec53914747717d058fc822af9314f. Source hashes and exact nodes:

```json
{
  "commit_sha": "833cb7a9707495fd3a83a154603b433fd05e0fe0",
  "tree_sha": "8a02034e7a0ec53914747717d058fc822af9314f",
  "source_file_sha256": {
    "tests/unit/api/fastapi_core/test_app_factory_lifecycle.py": "9fd282c6df27c4af32a9439ed67ded0f4fde6d627dc7ba2e155b3851c6ab3ac9",
    "governance/tickets/T-IGX-097-A.md": "534b0d7ca2276c98ae29f689f6a7a1cd83019a2b7229306a0a57cfabb8c54c1a"
  },
  "test_nodes": [
    "tests/unit/api/fastapi_core/test_app_factory_lifecycle.py::test_lifespan_exception_propagates_and_shuts_down_owned_adapter_once[core]",
    "tests/unit/api/fastapi_core/test_app_factory_lifecycle.py::test_lifespan_exception_propagates_and_shuts_down_owned_adapter_once[mcp]"
  ],
  "new_cases": 2,
  "new_case_outcomes": {
    "PASS": 2
  },
  "prior_lifecycle_PASS_reused": 6,
  "prior_six_reexecuted": false,
  "sentinel_propagates": true,
  "owned_adapter_shutdown_exactly_once": true,
  "production_changes": false,
  "normal_pre_commit": "PASS",
  "ticket": "T-IGX-097-A",
  "raw_witness": "logs/lifecycle-exception-cleanup.xml"
}
```

Measured session executions are now **273**, with repeated executions unchanged at **58**. The new raw log/XML, Ruff output and normal-hook commit result are exact entries in [raw_execution_evidence.zip](raw_execution_evidence.zip), indexed under `logs/lifecycle-exception-*`. Existing P2C, GCA, W3 and independent-acceptance residuals remain unchanged.

## Historical W3 validity-label scope

Nested original evidence_validity=CURRENT labels bind only to historical qualified source 6373f45e84cbf292d24174620187722e53b66459. They are not fresh candidate-validity assertions at 4dc76c0eaf2375e617c9e5a3c3bb0c9a50556b15 or the later lifecycle-test candidate 833cb7a9707495fd3a83a154603b433fd05e0fe0. Candidate applicability remains subject to the explicitly listed lifecycle/GCA targeted witnesses and owner/independent semantic review; no transitive unaffected status or acceptance is inferred. The original nested qualification records,12-workstream/51-finding counts, and historical AUD verdicts remain unchanged.
