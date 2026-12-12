# T-IGX-204-A | TEN-10 remainder: no implicit "default" tenant on durable and serving paths

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Remainder of T-IGX-051-A, requirement TEN-10.

Fixed (tenant required, blank fails closed):

- `agents/persistence`: compensation enqueue, declarative tool executor, idempotency ledger bridge, tool action
  validation. Durable idempotency and compensation records keyed by tenant; the step kernel already passes it.
- `adaptive_wiring`: required argument; blank tenant is rejected when adaptive stores are materialized.
- `session_turn_index_service`: durable episodic index collection is derived from the tenant.
- `context_bridge`: an unattributed routing snapshot carries no tenant, so it cannot match `default` tenant rules.
  It does not raise: composition-time resolution has no tenant and the snapshot is not an access or storage scope.

Left unchanged:

- `agent_platform_admin_routes`: `default` is reachable only through the local-dev bypass (no API key, no identity
  provider, API key not required). Lab only.
- `checkpoint_introspection_routes`: already requires the tenant.
- `intergrax/contracts/`, `RoutingContext` field default and the TENANT-X pin: not required by a gate.

## Test contract

- `uv run pytest tests/unit/agents/persistence tests/unit/llm_adapters/routing tests/unit/memory/test_session_turn_index_tenant_scope.py tests/unit/runtime/adaptive/test_adaptive_apply_wave4.py tests/unit/runtime/architecture/test_adr3_imp_04_consumer_migration.py`

## Write set

- `governance/tickets/T-IGX-204-A.md`
- `intergrax/agents/persistence/compensation_enqueue.py`
- `intergrax/agents/persistence/declarative_tool_executor.py`
- `intergrax/agents/persistence/idempotency_ledger_bridge.py`
- `intergrax/agents/persistence/tool_action_validation.py`
- `intergrax/applications/_shared/adaptive_wiring.py`
- `intergrax/llm_adapters/routing/context_bridge.py`
- `intergrax/memory/session_turn_index_service.py`
- `tests/unit/agents/persistence/test_acp_prod_persistence.py`
- `tests/unit/agents/persistence/test_compensation_enqueue.py`
- `tests/unit/agents/persistence/test_declarative_tool_executor.py`
- `tests/unit/agents/persistence/test_tenant_required_ten10.py`
- `tests/unit/runtime/adaptive/test_adaptive_apply_wave4.py`
- `tests/unit/runtime/architecture/test_adr3_imp_04_consumer_migration.py`

## Out of scope

Closure of TEN-10 in registers, queue producers, governance wiring tests, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 650f91bf784a2e3b4527bcd359bd2ef192a0e0c1
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb

Review: PASS @ b2baf1ee58a2c2d2e48335db2aa945e7a874dbf0
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
