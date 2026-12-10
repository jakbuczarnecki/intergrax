# Orion campaign - delivery specification

Campaign: Orion. Goal: tenant-scoped audit export.

## Tasks
- O1: add `AuditExport` model in `intergrax/runtime/audit_export.py`.
- O2: CLI `igx audit-export --tenant`.

## Acceptance
- O1/O2 covered by unit tests; export redacts secrets.
