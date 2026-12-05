# T-IGX-119-B — Bundle provenance on pre-LLM policy decisions

## Scope

Enterprise Campaign NEW-PRELLM (EC-P-13). A `RuntimePolicyEngine` explicitly bound to a host-admitted
`ImmutableRuntimePolicyBundle` stamps bundle id, version and canonical digest on its pre-LLM decisions, and the Tier-1
host orchestration chain can pass that bundle to the production NexusLoop. Unbound behaviour is unchanged.

Linked domain docs: `docs/project/architecture/GOVERNED_EXECUTION.md` paired with `docs/project/maintainers/plans/GOVERNED_EXECUTION.md`.

## Plan digest

Plan digest: d2a2ed9874520a1ffbc5d421f568dbbed72efd2c9506fb987c83b5443805cb76

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-119-B.md`](plans/PLAN_T-IGX-119-B.md) (approved, see below).

## Approved

Approved: operator-delegate @ 2026-12-04T17:51:21+01:00
Delegation: governance/tickets/T-IGX-119-B.md@cd650b3119ed3c3d8ae5f76abe4bd5b95908d6a5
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
digest of this ticket: d2a2ed9874520a1ffbc5d421f568dbbed72efd2c9506fb987c83b5443805cb76, at commit aa76111b87a482a65cb6a047ea62f9e871af04bd (branch ec-s2/new-prellm).

Operator answer, verbatim in Polish: "Sesja podpisująca" (English: "Signing session"). Expires: none stated.

The commission as relayed states that the Operator was told the T-IGX-119-B write set has five wiring files plus the
engine, wider than the earlier provisional "one wiring file".

Designated session: local_ecbc9eed-eaca-4f1c-8393-6cdf8b344046, a fresh signing session started by the S2 implementer session. Scope: record the approval of
the exact plan digest above in the `Approved` section and move the lifecycle state to `plan_approved`. The mandate ends
upon recording (R-5: acted immediately). Assurance: `process_enforced`. This is a transcription by the designated
session, not an Operator-written line.

Implementer session: local_5a05bce2-5877-4163-9bb8-801c758aae35

The signing brief also named that session by transcript id local_d3ba1561. From 2026-12-05 implementation was continued
and completed by session local_642271cf-a480-4c66-aa1e-c441d4b2f6f8, which is also distinct from the delegate session.

## Write set

```text
intergrax/runtime/policy/runtime_policy_engine.py
intergrax/runtime/execution/host_orchestration_loop_init_spec.py
intergrax/runtime/execution/host_orchestration_environment_spec_builder.py
intergrax/runtime/execution/environment_orchestration_materialization.py
intergrax/applications/_shared/host_orchestration_backend_spec_builder.py
intergrax/applications/_shared/harness_host_runtime.py
tests/unit/runtime/policy/test_pre_llm_bundle_provenance.py
governance/tickets/T-IGX-119-B.md
governance/tickets/plans/PLAN_T-IGX-119-B.md
```

## Test contract

New test (RED before the change): bound engine stamps id, version and canonical digest on the default allow and on each
pre-LLM deny; unbound engine leaves all three empty; digest mismatch and empty id or version are rejected at construction;
empty digest is computed; a persisted PRE_MODEL fact from the planning runner carries the values and the reconstruction
projection accepts it; the spec-to-NexusLoop chain hands the same bundle to the engine and passes nothing when absent.

```text
uv run pytest tests/unit/runtime/policy/test_pre_llm_bundle_provenance.py
uv run pytest tests/unit/runtime/policy/test_pre_llm_bundle_provenance.py tests/unit/runtime/policy/test_policy_engine.py tests/unit/runtime/policy/test_pre_model_contract_c1.py tests/unit/runtime/policy/test_gr10_r2_r1_pre_model_identity_wiring.py tests/unit/security/test_prompt_injection_adversarial.py tests/unit/applications/test_wa_wiring_port_inversion.py tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py tests/unit/runtime/architecture/test_wa_boundary_inversion_gate.py tests/unit/runtime/nexus/test_fc1_nexus_loop_persistence_posture.py
uv run ruff check intergrax/runtime/policy/runtime_policy_engine.py intergrax/runtime/execution/host_orchestration_loop_init_spec.py intergrax/runtime/execution/host_orchestration_environment_spec_builder.py intergrax/runtime/execution/environment_orchestration_materialization.py intergrax/applications/_shared/host_orchestration_backend_spec_builder.py intergrax/applications/_shared/harness_host_runtime.py tests/unit/runtime/policy/test_pre_llm_bundle_provenance.py
git diff --check
uv run python -m scripts.governance.igx_gov ticket
```

## Out of scope

- Anything under `agents/` or `applications/`; supplying a bundle from a concrete host.
- PRE_OUTPUT, interrupt, tool-invoker, kernel/UAEP event producers; other policy evaluation surfaces.
- `governed_execution_governance_evidence.py`, orchestration evidence recorder composition, planning runner, resolver relaxation.
- Fabricated or default bundle ids, evidence contract changes, SDD changes, new vendors, production configuration.
- G6, IIAC, FRZ or smoke acceptance claims.

## Checkpoint (2026-12-05, head `fc15d381d`, base `origin/development` @ `7b31cddc0`)

- RED (`380de4944`, re-run from an archive): `test_pre_llm_bundle_provenance.py` 15 failed, 8 passed.
- GREEN (`d7a91f66c`, merged): ticket pytest batch 100 passed; on the base the existing files give 77 passed.
- `runtime_policy_engine.py` is also formatter-normalized (the commit gate requires touched files to be formatted).
- Ruff check and `git diff --check`: clean.
- Independent review (subagent `igx-reviewer`, model sonnet, diff of `fc15d381d` against `7b31cddc0`): REVIEW_PASS, no
  blocking finding. This is not the distinct-session acceptance verifier of plan step 4/6; that stays open.
- Pytest processes hang after the summary line on this host, on the base as well; they were killed after the summary.
- No G6, IIAC, EQO, FRZ or smoke acceptance claim.

## Lifecycle state

plan_approved
