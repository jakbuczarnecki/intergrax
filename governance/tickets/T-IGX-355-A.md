# T-IGX-355-A | tenant residuals: async status, unwired task hosts, intake and run routes

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

ARCH-FREEZE row W-19, the residuals recorded by T-IGX-301-A. Every change applies when
`wiring_fails_closed(env)` (PRODUCT or STRICT); non-strict local development is unchanged, except that an
authenticated caller never reads another tenant's async handle in any posture.

- `GET /v1/tasks/{task_id}/status`: async handles carry their tenant (in-memory and SQLite index); a foreign or
  tenant-less handle reads as `not_found`.
- Task hosts that never call `wire_application_identity` apply their identity profile and provider; a credential
  without its own tenant is refused (403) instead of being bound to `default`.
- Interaction intake: the tenant is the verified harness principal, else the host's `INTERGRAX_HARNESS_TENANT_ID`,
  else the request is refused (401). Query and payload `tenant_id` may only agree (400); vendor `team_id` or
  Teams tenant ids no longer select a platform tenant.
- Application run routes: attestation, assistant, PoC template, lab and research require a verified principal;
  legal, dispute and governed contractor take identity from the authenticated context only.

## Test contract

- `uv run pytest tests/unit/applications/test_tenant_residuals_fail_closed.py` (red before the change: 18 failed,
  3 passed).
- The research run service also refuses a whitespace tenant with 422 (an existing red test on the base).
- The tests of the eight touched applications have 49 failures and 17 errors that are identical on the base without
  this change; those tests therefore do not verify the changed factories.

## Write set

- `applications/attestation_demo/host/factory.py`
- `applications/attestation_demo/serving/fastapi_router.py`
- `applications/dispute_sim_application/host/factory.py`
- `applications/governed_contractor_application/host/factory.py`
- `applications/intergrax_assistant_application/host/factory.py`
- `applications/intergrax_assistant_application/serving/fastapi_router.py`
- `applications/lab_application/host/factory.py`
- `applications/lab_application/serving/fastapi_router.py`
- `applications/legal_application/host/factory.py`
- `applications/poc_template_application/host/factory.py`
- `applications/poc_template_application/serving/fastapi_router.py`
- `applications/research_application/host/factory.py`
- `applications/research_application/serving/fastapi_router.py`
- `intergrax/applications/_shared/async_task_dispatch.py`
- `intergrax/applications/_shared/harness_task_routes.py`
- `intergrax/applications/_shared/identity_wiring.py`
- `intergrax/applications/_shared/interaction_wiring.py`
- `intergrax/applications/_shared/run_route_identity.py`
- `intergrax/applications/_shared/sqlite_async_task_index.py`
- `intergrax/applications/_shared/task_control_wiring.py`
- `intergrax/runtime/interactions/intake_service.py`
- `intergrax/runtime/interactions/router.py`
- `tests/unit/applications/test_tenant_residuals_fail_closed.py`
- `governance/tickets/T-IGX-355-A.md`

## Out of scope

Not changed, recorded as follow-ups:

- `applications/local_workspace_application` run routes (open PR #1105). Its interaction intake uses the shared
  wiring and therefore gets the new intake rule.
- `lab_application` interaction intake (its own laboratory verifier opt-in, not the shared wiring).
- Product scaffold templates still generate run routes that read `body.tenant_id`.
- Attestation `GET /poc/runs/{run_id}/boundary-events` is not tenant-bound.
- `POST /v1/tasks/run-async` raises `TypeError` with the durable (SQLite) index of fail-closed hosts
  (existing availability defect, not an isolation leak).
- Merge.

## Lifecycle state

ready_for_audit

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ b9c85ea1299092f6a8bb418fc181b2e824c87bc2
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
