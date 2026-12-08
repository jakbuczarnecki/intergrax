# T-IGX-965-A - LKW managed surfaces bound to one tenant authority (M-002 W-19)

## Scope

M-002 package P25 (ARCH-FREEZE, W-19), PR #1224. The LKW managed workspace, knowledge, connection and evidence routes, task control and the MCP run tool follow the `/run` tenant rule: a verified key principal or the strict host tenant; 400 on a conflicting client tenant; 401 without a required principal. Laboratory hosts keep the client-named tenant.

## Authorization

Mandate: governance/mandates/M-002.yaml

## Acceptance criteria

- On a strict host a client-named tenant cannot select another tenant on any route listed in Scope.
- `test_strict_tenant_routes.py` passes with strict host protections.
- No safeguard, gate or test is removed or weakened.

## Write set

- `applications/local_workspace_application/docs/ASK_WORKSPACE_DISCOVERY.md`
- `applications/local_workspace_application/docs/KNOWLEDGE_ACCESS_IMPLEMENTATION_CONTRACT.md`
- `applications/local_workspace_application/host/factory.py`
- `applications/local_workspace_application/serving/fastapi_router.py`
- `applications/local_workspace_application/serving/functional_evidence_qualification_routes.py`
- `applications/local_workspace_application/serving/knowledge_configuration_http.py`
- `applications/local_workspace_application/serving/knowledge_connection_attachment_routes.py`
- `applications/local_workspace_application/serving/tenant_authority.py`
- `applications/local_workspace_application/serving/tenant_connection_routes.py`
- `applications/local_workspace_application/serving/workspace_routes.py`
- `applications/local_workspace_application/tests/host/test_lkw_fastapi_lifecycle.py`
- `applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py`
- `applications/local_workspace_application/tests/host/test_local_workspace_host_smoke.py`
- `applications/local_workspace_application/tests/host/test_strict_tenant_routes.py`
- `applications/local_workspace_application/tests/lkw_test_composition.py`
- `applications/local_workspace_application/tests/serving/test_knowledge_query_policy_http.py`
- `applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py`
- `applications/local_workspace_application/tests/workspaces/test_scoped_ask_service.py`
- `applications/local_workspace_application/tests/workspaces/test_source_list_safe_projection.py`
- `governance/tickets/T-IGX-965-A.md`

## Test contract

`uv run pytest` on the test modules of the write set and `test_lkw_background_canonical_execution.py`; `uv run python -m scripts.governance.igx_gov ticket`.

Known red on this branch, not part of this package: publication wiring tests that need a tenant for live model routing (addressed in #1249); managed API and ask contract fixtures (addressed in #1270); critical event delivery to an unreachable test OTLP sink. Actual counts are in the PR description.

## Out of scope

`background_task_proof_routes` GET still takes an unbound `tenant_id` query (residual W-19); interaction intake routes (off by default) were not examined.

## Implementer session

Implementer session: local_280e3460-8d7c-427e-9028-f6c72195cdba

## Lifecycle state

quality_gate

## Review
