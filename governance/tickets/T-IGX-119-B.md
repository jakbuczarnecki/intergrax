# T-IGX-119-B — Bundle provenance on pre-LLM policy decisions

## Scope

Enterprise Campaign NEW-PRELLM (EC-P-13). A `RuntimePolicyEngine` explicitly bound to a host-admitted
`ImmutableRuntimePolicyBundle` stamps bundle id, version and canonical digest on its pre-LLM decisions, and the Tier-1
host orchestration chain can pass that bundle to the production NexusLoop. Unbound behaviour is unchanged.

Linked domain docs: `docs/project/architecture/GOVERNED_EXECUTION.md` paired with `docs/project/maintainers/plans/GOVERNED_EXECUTION.md`.

## Plan digest

Plan digest: d2a2ed9874520a1ffbc5d421f568dbbed72efd2c9506fb987c83b5443805cb76

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-119-B.md`](plans/PLAN_T-IGX-119-B.md).

## Approved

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

## Lifecycle state

plan_pending
