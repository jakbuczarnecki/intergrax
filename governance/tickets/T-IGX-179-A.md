# T-IGX-179-A | KR-24: product scaffold passes STRICT agent-contract authority

Mandate: governance/mandates/M-001.yaml
Implementer session: local_e5198970-57e0-4c2f-899c-ffac5ece2ba5

## Scope

KR-24: `create_application(profile="product")` failed in `package.json` emission because the STRICT product
environment requires a contract authority and the scaffold passed none. The scaffold now supplies an
authoring-time `ManifestAgentContractAuthority` built only from its own agent specs (fail-closed import allowlist of
the spec packages, contract id must equal the spec). `resolve_roster_agent_contract` is unchanged. The strict xfail on
`test_scaffold_defaults_mcp_to_opt_in[product]` is removed.

## Test contract

- `uv run pytest tests/unit/applications/test_mcp_surface_opt_in.py tests/unit/scaffold/test_scaffold_package_contract_authority.py`
- `uv run ruff check` / `ruff format --check` on the changed Python files.

## Write set

- `intergrax/scaffold/package_emit.py`
- `tests/unit/applications/test_mcp_surface_opt_in.py`
- `tests/unit/scaffold/test_scaffold_package_contract_authority.py`
- `governance/tickets/T-IGX-179-A.md`

## Lifecycle state

quality_gate

## Review

## Closure review (ARCH-FREEZE W3)

Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Scope and residuals: KR-24 (PR #984).
