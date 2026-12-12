# AFS-W3-08 witness run record (runtime/tool wiring and wave diff)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W3-08)

Tested SHA: `7e4a202e3c387b30f939d97b9b77f218dea5ec64` (origin/development). Legacy refs: T-IGX-043-N, T-IGX-043-M. No product, test or ticket file changed; this record is the only change. No qualification status, FRZ promotion or independent verification is claimed.

## Acceptance: "regression scope green"

Environment: Windows, Python 3.12.11, `uv run pytest`, no xdist, one run per set. The first attempt of run 1 passed `-p no:cacheprovider`, which the repository pytest configuration rejects (`Unknown config option: cache_dir`, no test ran); the run below is the first one that executed tests.

| Run | Files | Exit | Result |
|---|---|---|---|
| 1 | The files of the table below, one command | 0 | 431 passed, 0 failed, 0 skipped (168.92 s) |
| 2 | Six ENT-A acceptance wrappers (`tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_{aud,ctl,debt,frz,hrn,trc}_01.py`), `ENT_AUDIT_X_SEMANTIC=1` | 0 | 6 passed (17.78 s) |

| Run 1 file or directory | Ticket | Passed |
|---|---|---|
| `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` (holds both NT-FC1-26 cases) | 043-N | 15 |
| `tests/unit/runtime/nexus/test_nexus_loop_finalization_hook_failure.py` | 043-N regression | 2 |
| `tests/unit/runtime/nexus/test_nexus_loop_helpers.py` | 043-N plan, section 4 | 5 |
| `tests/qualification/ent_audit_x/unit` | 043-M | 339 |
| `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py` | 043-M | 3 |
| `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py` | 043-M | 47 |
| `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py` | 043-M | 16 |
| `tests/qualification/pdc_x/p8_repair/test_r4_impact_map_classification.py` | 043-M | 4 |

Local logs (not committed), SHA-256: run 1 log `168dee8c5e19227a0c65ea2341243c5ac38da7a61c6d92d00b3c63a804d2b028`, run 1 JUnit XML `54ebeeebcdac6df7e0c4cf76dc8a4bc1c603161362e20eb540d2ec964de59957`, run 2 log `fc0823c0b9a5c5b284d4e570b880c0288c059e5f4d1feeabf78e704f420b8331`.

## Classification of the two failures last recorded by T-IGX-043-N

Both nodes of `test_nexus_loop_finalization_hook_failure.py` were recorded as failing (`pre_model governance identity unavailable`, last at `69815bdcf6382b9a1111125b19cbf9534a95dcda`). Both pass at the tested SHA.

- Classification: test setup defect, already repaired by #1153 (`b44adc3b5`). The two nodes entered the governed execution scope without a governance tenant and principal, so the pre-model governance step failed closed.
- The #1153 change to this file only passes `governance_tenant_id="t1"` and `governance_principal_id="u1"` to `canonical_governed_execution_scope` in both nodes. No assertion was changed or removed.
- The node `test_before_finalization_hook_failure_emits_runtime_event_and_fails_task` asserts `TaskState.COMPLETED` with an invalid validation result; the name is imprecise and #1153 did not change that assertion.

No defect needing a product fix was found, so there is no red-first change.

## Items recorded in the tickets and not closed by this record

| Item | State | Where it is carried |
|---|---|---|
| EQOA-A6-004 (T-IGX-043-M: the six ENT-A checks assert family attribution only) | Open. The signed amendment A1 takes option A; real per-family assertions (option B) were left to a separate package | `enterprise_campaign/ECS-S5-29/A6_004_DISPOSITION_RECORD.md` (part (b) blocked on D-5; the finding stays `PLANNED`) |
| Env-gated L3 certifying runs and the 91-check semantic gate matrix | Not run | T-IGX-043-M |
| `human_store is None` early return on LAB or unwired hosts | Residual outside the 043-N write set | `enterprise_quality_oversight/eqo_closure/runs/wb03/WB03_A4-037_043N_SESSION_E.md` |
| FRZ-EXE-02, FRZ-PLG-05 | Not claimed by the 043-N witness | T-IGX-043-N |

The ticket files keep their earlier text and lifecycle state; they are historical and are not edited.
