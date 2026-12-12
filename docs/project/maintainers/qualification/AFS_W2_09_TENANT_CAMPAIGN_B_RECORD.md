# AFS-W2-09 Tenant campaign B record (NT-01..NT-16)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-09). Legacy ref: PT-T01.
Base: `development` at 4cc2afcb9 (AFS-W3-18 and AFS-W3-19 merged). First run at 6003cb0db; this revision re-measures the three HELD_OUT rows. Registry SSOT: `tests/unit/campaign_b/_pt_t01_matrix.py`.

## Run

One `uv run pytest -q` over the registry and contract files of `tests/unit/campaign_b/`, every ACTIVE and CONDITIONAL tracked file of the matrix, and the two emitter gate files: 212 collected, 211 passed, 1 failed. The failure is `tests/unit/tools/providers/rag/test_rag_retrieve.py::test_rag_retrieve_diagnostics_include_graph_trace_fields` (`ModuleNotFoundError: langchain_core`, missing optional dependency in this environment). It is not the NT-14 node and not reachable from this change; the NT-14 node `test_rag_retrieve_fails_closed_without_request_or_bound_tenant` passed. No broad suite, no xdist, no heavy mode, `fastmcp` not installed and not needed by any matrix node.

## Scenario results

| NT | Finding | Disposition | Result |
|---|---|---|---|
| NT-01 | A4-044 | ACTIVE | PASS |
| NT-02 | A4-015 | ACTIVE | PASS |
| NT-03 | A4-026 | ACTIVE | PASS |
| NT-04a | A4-027 | ACTIVE | PASS |
| NT-04b | A4-026 | ACTIVE | PASS (`tests/unit/architecture/test_nt_ten_10_3_default_tenant_detector.py`: AST detector over field defaults, keyword, argument and `or` fallbacks across `intergrax`, `agents`, `applications`; seeded negative flags every pattern; live allowlist empty) |
| NT-05 | A4-037 | ACTIVE | PASS |
| NT-06 | A4-007 | ACTIVE | PASS |
| NT-07 | A2-049 | HELD_OUT | NOT FIXED: defect reproduces; fix is in the trace_x classification file (see below) |
| NT-08 | A6-007 | CONDITIONAL (PT-WD owns) | PASS (mapped test) |
| NT-09 | X-ESC-E2 | ACTIVE | PASS |
| NT-10 | X-TLX | ACTIVE | PASS |
| NT-11 | A8-020 | ACTIVE | PASS |
| NT-12 | X-A4-016 | ACTIVE | PASS |
| NT-13 | X-A8-003 | ACTIVE | PASS |
| NT-14 | X-S2b | ACTIVE | PASS |
| NT-15 | X-ESC-E4 | ACTIVE | PASS |
| NT-15e | X-ESC-E5 | ACTIVE | PASS (`tests/unit/runtime/enterprise_reliability/test_afs_w3_18_provider_invocation_tenant.py`) |
| NT-16 | A7-031 | ACTIVE | PASS |

16 ACTIVE rows and the mapped NT-08 test pass; NT-07 stays HELD_OUT.

### NT-15e (KR-37)

The contract and store tenant fields landed with AFS-W3-18 (#1619). Remaining gap closed here: AFS-W3-18 bumped the SQLite schema to 2 in place and refused any schema-1 file, so legacy data had no migration. The store now migrates schema 1 to 2 (`ALTER TABLE ... ADD COLUMN tenant_id NOT NULL DEFAULT ''`, version row updated in one transaction, the pattern of `intergrax/experiments/store.py`). Legacy rows carry the empty tenant marker: no tenant read matches them, and no tenant can claim or complete a legacy `invocation_id` (conflict error). SQLite reads with a missing or blank `tenant_id` raise `ProviderInvocationStoreError`. RED before the change: 4 failed (migration, legacy claim, blank-tenant reads x2). GREEN after: 41 passed (tenant file and `test_prod_q_r1_pis_01_provider_invocation_store.py`). The AFS-W3-18 negatives (cross-tenant read, claim and complete, restart isolation) pass for sqlite, host memory and the test double.

### NT-04b

The held reason named the TENANT-X R1 regex scan (seven fixed files). The A4-027 detector-scope requirement (FRZ-TEN-10, NT-TEN-10-3) is the AST detector `tests/unit/architecture/_tenant_default_detector.py`, already extended to class-body field defaults, keyword and argument defaults, `get` defaults and `or "default"` fallbacks over the whole product tree. Its seeded fixture flags all 11 patterns and the live tree has no hit. The row is mapped to that gate. The R1 regex scan file was not changed and remains narrower; it is not the A4-027 gate.

### NT-07 and Q-T01-01

Q-T01-01 asks who owns the fixer for the two test-support files (fixer ticket or accepted residual). It changes no requirement. NT-04b needed no fixer (above). NT-07 reproduces: `_INVENTORIED_RESTART_RESUME_PATHS` in `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py` is `discover_restart_resume_path_keys()` at import, so a new real file with a marker under `intergrax/runtime/execution/` or `intergrax/contracts/execution_continuation` inventories itself and classifies as A_CANONICAL_RESUME. The fix is a committed inventory snapshot in that file plus an owner-reviewed update path. AFS-W2-09 may not edit trace_x classification files (another worker measures them), so no scenario was added and nothing was relaxed.

## Tenant-propagation gate emitter

Emitter: `scripts/maintenance/check_runtime_event_tenant_propagation.py` (four emitter files after AFS-W3-19). Negative tests, all passing: `tests/unit/scripts/test_t01_runtime_event_tenant_propagation_emitters.py::test_nt_t01_a4_006_seeded_emitter_without_tenant_is_reported` (a seeded `RuntimeEvent(...)` without `tenant_id` is reported with file and line), `test_invalid_tenant_binding_is_reported` (missing, `None`, empty, blank, comment, string, attribute forms), `test_missing_emitter_file_is_reported`, and `tests/unit/scripts/test_check_runtime_event_tenant_propagation.py`. The gate output (`<file>:<line>: RuntimeEvent missing tenant_id=`, exit 1) is the row input for AFS-W7-06.
