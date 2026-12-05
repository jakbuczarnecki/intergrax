# PLAN T-IGX-120-B - GCA strict host governance scope for host smoke 3/3

## 1. Problem

The strict GCA host smoke run test fails because the strict runtime context requires a
`GovernanceService` and the host composes none.

## 2. Dependencies

- Tier-1 production governance composition (ticket T-IGX-119-A) on `development`.
- Durable metrics store (T-IGX-120-A).
- Durable replay stores and the post-run governance binding (T-IGX-134-A).
- Host materializer pass-through seam (T-IGX-097-B).

## 3. Change

- Compose `ProductionGovernanceInputs` in the GCA host from host-owned authorities: the host
  policy bundle, a replay service over a durable run trace store, the metrics engine, the
  history evaluator and the durable metrics store.
- Settings gain explicit durable paths; a missing path fails closed.
- `replay_policy_config`: `ExecutionPolicyConfig()`, the fallback of
  `PolicyRegistry.get_policy` (`intergrax/runtime/replay/policy_registry.py`).
- `history_window`: 20, the default of `ExecutionGuard.__init__`
  (`intergrax/runtime/governance/execution_guard.py`).
- `actions`: `LoggingPolicyAction`, `AlertingPolicyAction`, `BlockingPolicyAction`, in that
  order (`intergrax/runtime/governance/policy_actions.py`). No canonical production default
  existed; the EC orchestrator accepted this recommendation. Operator signature is pending.
- Pass the composed service through `StrictExternalWorkHostAgentInjection.governance_service`
  and, with the durable run record store, as the `PostRunGovernanceBinding` of the host loop.
- Authorities: `SQLiteRunTraceStore` for the same trace database the host loop writes,
  `SQLiteRunRecordStore`, `SQLiteReplayArtifactStore` and `SQLiteExecutionMetricsStore`.
- Tenant binding: the three durable stores are bound to the authoritative execution tenant of
  `strict_serving_tenant_binding`; strict activation without that binding fails closed. A run of
  another tenant fails at the run record write, before any metrics are read or saved.

## 4. Tests (RED to GREEN)

GCA host smoke 3/3, strict injection tests, strict production GCA launcher regressions,
fail-closed case for a missing durable path, and a foreign tenant evaluation that raises and
leaves no metrics record.

## 5. Out of scope

LAB fallback, synthetic authority, weakening of agent contract resolution, any change of
`runtime_config_bridge.py` or Tier-1 governance composition.
