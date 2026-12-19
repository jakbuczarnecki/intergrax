# T-IGX-119-A — Tier-1 production GovernanceService composition (bundle-attested post-run governance)

## Scope

Operator decision 2026-12-04 (E9), carried into the Enterprise Campaign as NEW-P3: a ticket for a production `GovernanceService` composition in Tier-1 instead of expanding T-IGX-097-B's write set.

Problem (verified): a `production_mode=True` runtime context cannot be built without a `GovernanceService` (`intergrax/runtime/execution/agent_runtime_context.py:425-426`). The only non-test providers are the LAB stub `LabAllowGovernanceService` (`intergrax/runtime/wiring/harness_governance.py:12-27`, returns `None`) and test doubles; no production composition exists (`GovernanceService(` appears only in tests). The shared bridge `build_runtime_context_from_environment` calls `RuntimeContext.build(...)` with no `governance_service` parameter (`intergrax/applications/_shared/runtime_config_bridge.py:313-317`). Post-run decisions are projected with no bundle provenance (`intergrax/runtime/governance/governance_policy_decision_evidence_recording.py:88-92`), which the reconstruction projection rejects as `policy decision provenance missing required field: policy_bundle_id` (`intergrax/runtime/observability/reconstruction/policy_provenance_projection.py:75,102-106`).

Deliver, in Tier-1 only:

1. A fail-closed composition that builds a real `GovernanceService` from explicit, host-admitted inputs (an `ImmutableRuntimePolicyBundle` plus the replay/metrics components `ExecutionGuard` requires, `execution_guard.py:40-49`), with no defaults and no LAB fallback.
2. Bundle attestation of the post-run decision: the composed service returns an evaluation that carries the admitted bundle id/version/canonical digest, and the post-run decision projection stamps exactly those values (never fabricated; absent when the evaluation is not bundle-attested).
3. A pass-through `governance_service` parameter on `build_runtime_context_from_environment` so a host can supply the composed service; omission stays fail-closed in `production_mode`.

Linked domain docs: `docs/project/architecture/GOVERNED_EXECUTION.md` (POST_RUN row, :694) paired with `docs/project/maintainers/plans/GOVERNED_EXECUTION.md`; tier rules in `docs/project/architecture/PLATFORM_FOUNDATION.md`. Plan: `governance/tickets/plans/PLAN_T-IGX-119-A.md`.

Consumer wiring (GCA host) is NOT part of this ticket; see plan section "Consumer follow-up" and T-IGX-097-B.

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

## Plan digest

Plan digest: 2f93dc85d29bc3bb416151bcdef99de6d2bb69317b2cf781cf4e508d3e085f84

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-119-A.md`](plans/PLAN_T-IGX-119-A.md) (approved, see below).

## Approved

Approved: operator-delegate @ 2026-12-04T17:51:17+01:00
Delegation: governance/tickets/T-IGX-119-A.md@7ae55b0e0243da36b83cb3bb5c45d652b99e5f4e
Delegate session: local_ecbc9eed-eaca-4f1c-8393-6cdf8b344046

R-2 attestation of the designated session (local_ecbc9eed-eaca-4f1c-8393-6cdf8b344046):

> I am a newly started session dedicated only to recording the approvals of T-IGX-119-A and T-IGX-119-B. I continue no
> prior session, had no prior role in these tickets, did no implementation or audit, and my mandate ends on recording.

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), operator chat with the Enterprise Campaign stream S2 implementer session
(local_5a05bce2-5877-4163-9bb8-801c758aae35). This transcription is specific to T-IGX-119-A and T-IGX-119-B.

Question put to the Operator (Polish original): "Jak mają zostać zatwierdzone T-IGX-119-A i 119-B?" (English: "How are
T-IGX-119-A and 119-B to be approved?"), with the options "Zatwierdzę sam" ("I will approve myself") and
"Sesja podpisująca" ("Signing session"). The message preceding the question listed the plan digests, among them the
digest of this ticket: 2f93dc85d29bc3bb416151bcdef99de6d2bb69317b2cf781cf4e508d3e085f84, at commit 467adf780d5a56ead9059c1fc15359735f835182 (branch ec-s2/new-p3).

Operator answer, verbatim in Polish: "Sesja podpisująca" (English: "Signing session"). Expires: none stated.

Designated session: local_ecbc9eed-eaca-4f1c-8393-6cdf8b344046, a fresh signing session started by the S2 implementer session. Scope: record the approval of
the exact plan digest above in the `Approved` section and move the lifecycle state to `plan_approved`. The mandate ends
upon recording (R-5: acted immediately). Assurance: `process_enforced`. This is a transcription by the designated
session, not an Operator-written line.

Implementer session: local_5a05bce2-5877-4163-9bb8-801c758aae35

The signing brief also named that session by transcript id local_d3ba1561. From 2026-12-05 implementation was continued
and completed by session local_642271cf-a480-4c66-aa1e-c441d4b2f6f8, which is also distinct from the delegate session.

## Write set

```text
intergrax/runtime/governance/production_governance_composition.py
intergrax/runtime/governance/governance_policy_decision_evidence_recording.py
intergrax/applications/_shared/runtime_config_bridge.py
tests/unit/runtime/governance/test_production_governance_composition.py
tests/unit/applications/test_runtime_config_bridge_governance_service.py
governance/tickets/T-IGX-119-A.md
governance/tickets/plans/PLAN_T-IGX-119-A.md
```

The first file is new. No file under `agents/` or `applications/` is edited. `intergrax/runtime/governance/service.py`, `execution_guard.py`, `agent_runtime_context.py`, `harness_governance.py` and every LAB path stay unchanged.

## Test contract

Executed in TDD order (RED before GREEN); one `uv run pytest` per verification step with several paths.

New tests (must fail before the change, pass after):

```text
tests/unit/runtime/governance/test_production_governance_composition.py
tests/unit/applications/test_runtime_config_bridge_governance_service.py
```

Required cases in the new tests:

- positive: composition returns a `GovernanceService` instance bound to the admitted bundle; `evaluate(...)` returns an evaluation carrying the bundle id, version and canonical digest unchanged.
- positive: `invoke_post_run_governance` with a recorder persists a fact whose `policy_bundle_id`, `policy_bundle_version`, `policy_bundle_digest` equal the admitted bundle, and the reconstruction projection accepts it.
- negative controls: missing bundle; bundle with empty id or version; bundle whose `canonical_digest` does not match the recomputed digest; missing or non-`ExecutionGuard`-compatible components; each raises a typed composition error before any `GovernanceService` exists.
- negative control (no fabrication): a plain (non-attested) `GovernanceEvaluation` still yields a decision with empty bundle provenance.
- negative control: `RuntimeContext.build(production_mode=True)` without `governance_service` still raises `ValueError`, and `build_runtime_context_from_environment` without the new parameter still raises it; the new parameter reaches `RuntimeContext.build` unchanged (same instance).
- boundary: the new module imports nothing from `agents/`, `applications/` or `intergrax.runtime.wiring.harness_governance`.

Regression (must stay green):

```text
tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py
tests/unit/runtime/governance/test_runtime_context_governance.py
tests/unit/runtime/governance/test_runtime_context_agent_runtime_governance.py
tests/unit/agents/test_reference_harness_strict.py
tests/unit/applications/test_prompt_wiring.py
```

Batch commands:

```text
uv run pytest tests/unit/runtime/governance/test_production_governance_composition.py tests/unit/applications/test_runtime_config_bridge_governance_service.py tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py tests/unit/runtime/governance/test_runtime_context_governance.py tests/unit/runtime/governance/test_runtime_context_agent_runtime_governance.py tests/unit/agents/test_reference_harness_strict.py tests/unit/applications/test_prompt_wiring.py
uv run ruff check intergrax/runtime/governance/production_governance_composition.py intergrax/runtime/governance/governance_policy_decision_evidence_recording.py intergrax/applications/_shared/runtime_config_bridge.py tests/unit/runtime/governance/test_production_governance_composition.py tests/unit/applications/test_runtime_config_bridge_governance_service.py
git diff --check
uv run python -m scripts.governance.igx_gov ticket
```

Architecture/import-boundary gates that cover `intergrax/` (tier rule: `intergrax/` must not import `agents/` or `applications/`) run inside `igx_gov ticket`; if a named architecture test is found to cover `runtime/governance/` it is added to the first pytest command without widening the write set.

## Out of scope

- Any edit under `agents/` or `applications/` (GCA host wiring is T-IGX-097-B or a later Operator scope decision).
- Stamping bundle identity on any other `POLICY_DECISION` producer. Reserved for **T-IGX-119-B**, scoped only after the RED-0 witness. Orchestrator evidence (2026-12-04), from the GCA smoke traceback in `.tmp/session/EC-T6/verifier3/W4.txt`:
  - The run fails at `uaep_executor.py:325`, inside `build_context`. That is before `_emit_governance` (`:692`), and `HarnessKernel` is not on this path, so neither emitter ran.
  - The likely producer is the strict orchestration governance evidence recorder. It is wired at `intergrax/applications/_shared/harness_host_runtime.py:548-561,614,728-732` and persists facts whose bundle fields come from `PolicyDecision.policy_bundle_id or ""` (`intergrax/contracts/governed_execution_governance_evidence.py:281-283`).
  - Consequence: 119-A alone is not expected to clear the `policy_bundle_id` reconstruction diagnostic.
- LAB fallback, permissive or fabricated defaults, resolver relaxation, SDD changes, changes to `GovernanceService`/`ExecutionGuard` semantics, changes to `LabAllowGovernanceService`.
- New vendors, Docker, production configuration, secrets, dependency declarations, CI/hooks.
- OTLP, MSE/tool-invoker composition and the other 097-B residuals; acceptance claims (G6, IIAC, EQO, smoke 3/3).

## Checkpoint (2026-12-05, head `fc15d381d`, base `origin/development` @ `7b31cddc0`)

- RED (`d453acba0`, re-run from an archive): composition tests fail at collection (`ModuleNotFoundError` on
  `production_governance_composition`); bridge tests 2 failed, 2 passed.
- GREEN: ticket pytest batch 57 passed, 4 failed. The 4 are the recorded baseline failures named above, re-confirmed on the
  base (same 4 failed, 18 passed on the existing files).
- Identity (plan step 4): `git patch-id --stable` of `8f2d0e819..cdbf4833b` after ticket id substitution equals that of
  `d453acba0^..804be7809` (`d2acd99e32053c5512f28d8ca7a321f3c00d8ab7`); no other product/test difference. Test fixture
  strings keep the earlier `102a` ids.
- Ruff check and `git diff --check`: clean.
- Review note: the two new 119-A test files are not selected by the CI `gate and not no_ci` marker expression.
- Independent review (subagent `igx-reviewer`, model sonnet, diff of `fc15d381d` against `7b31cddc0`): REVIEW_PASS, no
  blocking finding. This is not the distinct-session acceptance verifier of plan step 4/6; that stays open.
- Pytest processes hang after the summary line on this host, on the base as well; they were killed after the summary.
- No G6, IIAC, EQO, FRZ or smoke acceptance claim.

## Lifecycle state

plan_approved
