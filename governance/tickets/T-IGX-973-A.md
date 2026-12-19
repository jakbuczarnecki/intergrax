# T-IGX-973-A - local workspace tenant authority refuses a request scope without an app (W-19)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_ce9fc5e5-e7fc-4dda-9880-59b5710401c1

## Scope

ARCH-FREEZE row W-19: the local workspace tenant authority refuses fail-closed when the request scope carries no app: no permissive authority is built, and the request is always refused with 400 `tenant_id_required`, whether or not a tenant is asserted. An app composed without a bound authority is unchanged. Supersedes PR #1341.

## Test contract

- `uv run pytest tests/unit/applications/test_serving_defaults_tenant_fail_closed.py`
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `applications/local_workspace_application/serving/tenant_authority.py`
- `tests/unit/applications/test_serving_defaults_tenant_fail_closed.py`
- `governance/tickets/T-IGX-973-A.md`

## Out of scope

Other applications, hooks, igx_gov, mandates, merge.

## Lifecycle state

in_progress

## Review

Pending.

Review: PASS @ ca0acb0a2fe5d31b6af445003a184403689ca3a6
Reviewer session: cli_bd5bc0b8-84c2-4a53-b367-3f0609c9cfc3
