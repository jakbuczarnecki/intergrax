# AFS-W5-01 PT-Q04 gate record (test-only qualification preparation)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-01). Contract C-GATE, tests only. Legacy refs PT-Q04, T-IGX-053-A.

Measured tree: FCS `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` (this record's branch differs from FCS only by this record and one test fixture). Runs used `igx_bounded` with `uv run pytest -q`, explicit `test_*.py` files per gate family, no xdist. Logs are under `.tmp/session/tasks/` and are not committed.

## Per-row disposition

| Row | Gate files | Result at FCS | Disposition |
|---|---|---|---|
| ROADMAP-REPLAY-X (DP-60) | `tests/qualification/roadmap_replay_x/test_*.py` (7 files; closure counter, repin window, row-head freshness, scoped-path net-zero, EC-03 production-delta disposition, B6 R2 reconciliation, mechanical exit gates) | green (run w501c) | Existing per-path dispositions and the repin window hold at FCS; no re-pin and no new disposition needed. |
| TENANT-X (DP-59) | `tests/qualification/tenant_x/test_*.py` (16 files, includes `test_tenant_x_replay_carrier_reclassification.py` and the current-head gates) | green (run w501c) | Delta gate and replay-carrier reclassification (strengthened delta check, fails closed) hold at FCS. DP-59 decided in DS-6 (option A); no further re-pin used here. |
| DUP-X | `tests/qualification/dup_x/test_*.py` (7 files) | green (run w501c) | Gate green at FCS. Closure of DUP-X stays with AFS-W6-04. |
| COMPAT-X | `tests/qualification/compat_x/test_*.py` (27 files) | green (run w501i) | Classification unchanged; no row moved. |
| STATE-X | `tests/qualification/state_x/test_*.py` (13 files) | 6 red before, green after fixture fix | See finding below. |

Counts: w501c 417 passed (roadmap_replay_x, tenant_x, dup_x); w501i 434 passed (compat_x); state_x first run 741 passed, 6 failed, 6 skipped (w501e); after the fix the two affected files give 360 passed, 5 skipped (w501h).

## Finding: STATE-X R3-R2 compensation fixture drift

- Red at FCS (6 nodes): `test_r3_r2_q23_retryable_redelivery_canonical_idempotency_replay[x2]`, `test_r3_r2_q32_crash_window_canonical_production_path_no_duplicate_effect[x2]` (file `test_state_x_r3_auxiliary_durable_state.py`), `test_r5_q19_idempotency_skew_regression_import`, `test_r5_q1_old_compensation_queue_newer_idempotency_no_duplicate_effect` (file `test_state_x_r5_backup_restore.py`).
- Cause: the product refuses a side-effecting tool when no authorization port is composed and no policy rule applies (`MeaningfulSideEffectAuthorizationRequiredError`, reason `no_applicable_rule`, `intergrax/runtime/nexus/tools/invoker.py`, OPD-16a). The test fixture `_LabPolicyCatalogDeclarativeToolInvoker` carried an empty `inline_rules` list, so `email.recall` was refused. This is a test-side drift, not a product defect: the product behavior is the decided fail-closed contract.
- Fix (test only): `tests/qualification/state_x/_r3_r2_support.py` adds one inline allow rule for the compensation tool id to the lab ENFORCE bundle. No product, `scripts/` or `.github/` change.
- Not in the known-red register; the six nodes were not registered there.

## Open Operator decisions

None. DP-59 and DP-60 are already decided (DS-6, `eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md`).
