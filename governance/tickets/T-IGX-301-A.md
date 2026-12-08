# T-IGX-301-A | tenant fail-closed: unauthenticated task routes and checkpoint introspection tenant

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Follow-up of the tenant defaults work (T-IGX-051-A, T-IGX-186-A).

- A `PRODUCT` / `STRICT` host that mounts the canonical task routes without a credential authority accepted a
  body-chosen tenant on `POST /v1/tasks/run-async`. When `wiring_fails_closed(env)` the task routes now refuse
  every request without a verified principal (401). Non-strict local development is unchanged.
- The checkpoint introspection router ignored the tenant of the harness credential, so a caller bound to one tenant
  could read another through `?tenant_id=`. The credential tenant now wins and a conflict is refused (400). Without
  an authenticated tenant the router refuses (401) unless built with `fails_closed=False`. No shipped host mounts
  this router.

## Test contract

- `uv run pytest tests/unit/applications/test_strict_task_routes_require_principal.py tests/unit/applications/test_checkpoint_introspection_tenant_fail_closed.py`
  (red before the change)

The T-IGX-186-A helper now builds the router with an explicit `fails_closed=False`; no assertion changed.

## Write set

- `intergrax/applications/_shared/checkpoint_introspection_routes.py`
- `intergrax/applications/_shared/harness_auth.py`
- `intergrax/applications/_shared/harness_task_routes.py`
- `intergrax/applications/_shared/task_control_wiring.py`
- `tests/unit/applications/test_checkpoint_introspection_tenant_fail_closed.py`
- `tests/unit/applications/test_strict_task_routes_require_principal.py`
- `governance/tickets/T-IGX-301-A.md`

## Out of scope

Not changed, recorded as follow-ups:

- Hosts that mount task routes without `wire_application_identity` do not apply their identity profile (identity
  provider ignored; an environment API key is bound to tenant `default`).
- `GET /v1/tasks/{task_id}/status` is not tenant-bound for authenticated callers.
- Tenant sources of other application routes (interaction intake `tenant` query, application run routes).
- Merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 3b9ece9b070a538b0b45b4587cbbd1922c65924d
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Reviewed PR: #1127 merged as 58eda32409664115d3a41fd605083aeb69b40999
