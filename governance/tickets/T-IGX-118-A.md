# T-IGX-118-A - Composed-host tenant isolation and host-owned storage audit (FRZ-TEN-02)

## Scope

End-to-end proof through composed hosts that one tenant cannot read, write or delete another tenant's data, with the foreign-namespace denial audited into a sink the host supplies. Builds on T-IGX-051-A. Opened on Operator direction (chat, 2026-12-04) because the approved T-IGX-078-D plan covers only the runtime event emitter gate. The ticket grants no write authority before its plan is approved.

## Plan digest

Plan digest: 4bdba3dafb19f3e8a925717a5ac6f2dba9e45afae68351f768670a831ae0f9d0

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-118-A.md`](plans/PLAN_T-IGX-118-A.md) (awaiting approval).

## Approved

Pending. To be written by the Operator or a commissioned delegate session, never by the implementer.

## Test contract

- `uv run pytest tests/unit/applications/test_ten_02_composed_host_tenant_isolation.py tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py -q`
- `uv run python -m scripts.governance.igx_gov ticket`

## Out of scope

FRZ matrix or RW plan promotion; T-IGX-078-D and its publication files; memory and sandbox surfaces covered by T-IGX-051-A.

## Lifecycle state

plan_pending
