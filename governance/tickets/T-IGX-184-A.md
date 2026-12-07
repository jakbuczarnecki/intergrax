# T-IGX-184-A | tenant fail-closed: remove the remaining 'default' tenant fallbacks

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Follow-up of the T-IGX-051-A fix of the local workspace run route (PR #1013). A request or tool call without a tenant
is refused instead of being admitted as tenant `default`:

- `attestation_demo` PoC run: `tenant_id` is required and non-blank (422). The host has no authenticated tenant source.
- `dispute_sim_application` and `governed_contractor_application` run routes: the authenticated `RequestContext`
  tenant wins, a conflicting body tenant is refused (400), and without either tenant the request is refused (422).
  The dispute sim route now also applies its configured `identity_source` (`context_only` without an authenticated
  tenant: 401).
- Local workspace managed routes: `resolve_tenant_id` has no default (400 `tenant_id_required`, the code the sibling
  connection routes already use).
- `memory.semantic_search` episodic recall: the tenant comes from `ToolWiringContext.tenant_id`; tool input may only
  agree with it.

## Test contract

- `uv run pytest tests/unit/applications/test_serving_defaults_tenant_fail_closed.py` (red before the change)
- Application tests of the touched hosts and `tests/unit/tools/providers`, compared with `origin/development`.

## Write set

- `applications/attestation_demo/serving/fastapi_router.py`
- `applications/attestation_demo/README.md`
- `applications/attestation_demo/docs/BUILD_AND_DEPLOY.md`
- `applications/attestation_demo/docs/DOCKER_VERIFY_RUNBOOK.md`
- `applications/attestation_demo/tests/host/test_attestation_demo_smoke.py`
- `applications/attestation_demo/tests/host/test_partner_contract_hardening.py`
- `applications/attestation_demo/tests/host/test_partner_ebe9_host_signing.py`
- `applications/dispute_sim_application/serving/schemas.py`
- `applications/dispute_sim_application/serving/fastapi_router.py`
- `applications/dispute_sim_application/host/factory.py`
- `applications/dispute_sim_application/README.md`
- `applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py`
- `applications/governed_contractor_application/serving/schemas.py`
- `applications/governed_contractor_application/serving/fastapi_router.py`
- `applications/governed_contractor_application/README.md`
- `applications/governed_contractor_application/tests/host/test_governed_contractor_canonical_execution.py`
- `applications/local_workspace_application/serving/workspace_routes.py`
- `applications/local_workspace_application/docs/ASK_WORKSPACE_DISCOVERY.md`
- `intergrax/tools/providers/memory/contracts.py`
- `intergrax/tools/providers/memory/service.py`
- `tests/unit/applications/test_http_canonical_execution.py`
- `tests/unit/applications/test_serving_defaults_tenant_fail_closed.py`
- `governance/tickets/T-IGX-184-A.md`

## Out of scope

Other `default` tenant fallbacks outside these surfaces, the `user_id` request defaults, pre-existing red tests of the
touched applications, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 8beba58f5c21ccda9dc98464e6906ec454a50a38
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
