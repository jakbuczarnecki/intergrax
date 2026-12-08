# T-IGX-966-A - LKW request tenant rule binding and the tenant scope widening scan (M-003 EC-17)

## Scope

M-003 EC-17, PR #1301. ENT-A-TEN-01, ENT-A-TEN-02 and TEN-IDENTITY fail because the `app.state` attribute holding the composed `LkwTenantAuthority` matches the name-based scope widening scan and counts as a 23rd authority mechanism. Rename the attribute. It stores a request rule, not a tenant scope.

## Authorization

Mandate: governance/mandates/M-003.yaml

## Acceptance criteria

- The two TENANT-X current-HEAD gates pass with the frozen list and the scan unchanged.
- Behaviour of the LKW tenant routes is unchanged (positive and negative tests).

## Write set

- `applications/local_workspace_application/serving/tenant_authority.py`
- `applications/local_workspace_application/tests/serving/test_request_tenant_binding.py`
- `governance/tickets/T-IGX-966-A.md`

## Test contract

`uv run pytest` on `test_request_tenant_binding.py`, `test_tenant_x_r1_current_head.py`, `test_tenant_x_final_current_head.py`, `test_strict_tenant_routes.py` and `test_strict_host_protections.py` (extras `mcp`, `llm-ollama`, `vector-qdrant`); `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Tenant isolation changes, the frozen R1 mechanism list, the discovery scan, an ENT-AUDIT FULL rerun.

## Implementer session

Implementer session: local_4a021cde-e8a6-4937-a205-60fb7ad00425

## Lifecycle state

quality_gate

## Review
