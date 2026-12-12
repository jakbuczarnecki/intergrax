# T-IGX-186-A | tenant fail-closed: checkpoint introspection route

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Follow-up of T-IGX-184-A (PR #1017). `GET /v1/tasks/{task_id}/checkpoints` no longer reads tenant `default` when the
request carries no tenant: the authenticated `RequestContext` tenant wins, a conflicting query tenant is refused
(400), and without either tenant the request is refused (422).

`wire_adaptive_profile(tenant_id="default")` stays: its only non-test caller (`runtime_config_bridge`) passes
`request.tenant_id`, which `RuntimeRequest` requires to be non-blank, and the value only drives the rollout flag.

## Test contract

- `uv run pytest tests/unit/applications/test_checkpoint_introspection_tenant_fail_closed.py` (red before the change)

## Write set

- `intergrax/applications/_shared/checkpoint_introspection_routes.py`
- `tests/unit/applications/test_checkpoint_introspection_tenant_fail_closed.py`
- `governance/tickets/T-IGX-186-A.md`

## Out of scope

Caller-chosen tenant under a shared harness API key without an authenticated tenant, other `default` fallbacks, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ a709960a2fff77372da0104c4e6a256e0a3def0b
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
