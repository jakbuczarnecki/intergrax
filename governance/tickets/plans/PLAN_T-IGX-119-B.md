# PLAN T-IGX-119-B — Bundle provenance on pre-LLM policy decisions

Status: draft. Ticket: `governance/tickets/T-IGX-119-B.md`.

## 1. Problem (verified on `origin/development` @ 3f24b7bdb)

| Claim | Evidence |
|---|---|
| Pre-LLM decisions carry no bundle identity, allow and deny alike | `intergrax/runtime/policy/runtime_policy_engine.py` `evaluate_pre_llm` (:557-640); constructor (:198-218) has no bundle |
| The planning path persists that decision as governance evidence | `planning_runner.py:244-273` |
| The evidence fact copies the empty fields; reconstruction rejects them | `governed_execution_governance_evidence.py:281-283`, `policy_provenance_projection.py:75,102-106` |
| The production NexusLoop gets no policy engine, so an unbound default is used | `environment_orchestration_materialization.py:62-111`; `nexus_loop.py:323` (`coerce_policy_engine(None)`) |
| The generic host carries no `ImmutableRuntimePolicyBundle` | no such field on `HostOrchestrationLoopInitSpec` or the harness host builder; it must be passed in by the host |

## 2. Provenance semantics (EC decision D-S2-1 a)

A bound engine records that the decision was evaluated while this admitted bundle governed the engine. It does not claim a
bundle rule matched: `policy_rule_id` and `reason` are unchanged and bundle rules are not interpreted on this path.
An unbound engine stamps nothing. Nothing is fabricated or defaulted.

## 3. Design

1. `RuntimePolicyEngine.__init__` gets keyword `admitted_policy_bundle: ImmutableRuntimePolicyBundle | None = None`.
   Admission mirrors `runtime_policy_bundle_evaluator.py:55-60`: empty digest is computed from the artifact, a mismatch raises
   `ValueError("bundle_canonical_digest_mismatch")`; empty bundle id or version raises.
2. Every `evaluate_pre_llm` result (all denies and the default allow) is returned with `policy_bundle_id`,
   `policy_bundle_version`, `policy_bundle_digest` of the bound bundle. Other evaluation surfaces are unchanged.
3. Pass-through `runtime_policy_bundle` (default `None`): `build_harness_host_runtime` ->
   `build_host_orchestration_loop_init_spec_from_environment` -> `build_host_orchestration_loop_init_spec` ->
   `HostOrchestrationLoopInitSpec` -> `materialize_host_orchestration_backend`, which builds
   `PolicyEngine(runtime=RuntimePolicyEngine(admitted_policy_bundle=...))` only when a bundle is present and otherwise
   passes nothing, keeping current behaviour.

## 4. Steps

1. RED: add the new test file; run it; every bound-bundle case fails; commit.
2. GREEN: engine change, then pass-through; commit.
3. Verify: ticket batch commands, one tool run at a time; any failure is re-run on the base SHA.
4. Ticket checkpoint; independent verifier on the exact SHA; no G6 or acceptance claim by the implementer.

## 5. Risks and unknowns

- This ticket alone does not make any host supply a bundle; a host edit under `agents/` or `applications/` is separate scope,
  so no GCA smoke improvement is claimed.
- `intergrax/applications/_shared/harness_host_runtime.py` may also be in the host-scope ticket T-IGX-120-B; writers must be serialized.
- Spec/assembly guard tests may constrain the new spec field; if a file outside the write set must change, stop and escalate.
- Whether the `step_kernel.py:705` AGENT_STEP decision is persisted is not established; that path uses its own engine and is not rewired.
- Worker composition (`worker_host_task_execution_composition.py`) stays unbound.
