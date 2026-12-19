# PLAN T-IGX-118-A - Composed-host tenant isolation and host-owned storage audit (FRZ-TEN-02)

**Status:** DRAFT - IMPLEMENTATION AUTHORITY REQUIRED. No `Approved:` line.

**Owner ticket:** T-IGX-118-A. **Builds on:** T-IGX-051-A (merged, PR 851). **Read pin:** `297ffc791`.

## Purpose

Prove end to end, through two composed hosts over one shared object storage, that tenant B cannot read, overwrite or delete tenant A's data and that a foreign-namespace key is denied and audited. Let the host supply the storage audit sink that receives those records.

## Gap at the read pin

- `test_ten_02i_composed_hosts_isolate_tenants_and_audit` covers composed-host read isolation and allowed audit records only.
- Write, delete and export/import isolation and the foreign-namespace denial are not proven through a composed host.
- `wire_application_environment` always assigns a new `ListStorageAccessAuditSink()`, so a host cannot receive denial records in a sink of its own.

## Functional contract

- `wire_application_environment` accepts keyword `storage_audit_sink: StorageAccessAuditSink | None = None`.
- A supplied sink is the sink on the built tool wiring context. Without one the default stays `ListStorageAccessAuditSink()`.
- No new event type, durable sink implementation or vendor integration.
- `intergrax/` imports nothing from `agents/` or `applications/`.

## Write set (exact)

| Path | Intent |
|---|---|
| `intergrax/applications/_shared/environment_wiring.py` | Injectable storage audit sink |
| `tests/unit/applications/test_ten_02_composed_host_tenant_isolation.py` | **New** end-to-end test |
| `governance/tickets/T-IGX-118-A.md` | Ticket state and evidence |
| `governance/tickets/plans/PLAN_T-IGX-118-A.md` | This plan |

## Tests

Two hosts (tenant A, tenant B), one shared object storage, one injected recording sink per host. Tools are invoked through the handlers registered by the host; where the lab profile does not register them, through the host's tool wiring context, and the ticket evidence says so.

| Node | Expected at the read pin |
|---|---|
| `test_b_cannot_read_overwrite_or_delete_a_object` | fails (no sink parameter) |
| `test_foreign_namespace_key_denied_and_audited_through_host` | fails (no sink parameter) |
| `test_workspace_export_import_isolated_through_host` | fails (no sink parameter) |
| `test_default_host_keeps_in_process_sink` | passes (regression) |

The foreign-namespace node covers get, put, delete and exists: tenant A's data is unchanged and each call leaves a denied record carrying tenant B and a key digest, never the raw key.

The red result comes mainly from the missing parameter; isolation is expected to hold already after T-IGX-051-A. A leak or an unaudited denial exposed by these nodes is fixed inside the write set only; otherwise the implementer escalates with the needed path.

## Verification

One command under a pytest slot, no xdist:

- `uv run pytest tests/unit/applications/test_ten_02_composed_host_tenant_isolation.py tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py -q`
- `uv run python -m scripts.governance.igx_gov ticket`

## Out of scope

- FRZ matrix or RW plan promotion for FRZ-TEN-02; T-IGX-078-D, its node NT-T01-A4-006 and its publication files.
- Memory and sandbox tenant surfaces covered by T-IGX-051-A.
