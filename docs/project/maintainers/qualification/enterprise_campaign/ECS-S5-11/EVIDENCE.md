# ECS-S5-11 - EQO-W2-10 verification (T-IGX-051-I)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14 (instance ECS-S5-11). Evidence V-RUN, V-DSP. ECS-S5-01: nothing is REUSED, tests re-executed. No product change.

Revision under test: `origin/development` @ `0dbba5ac5f2e61e2bce016d57223f4822a5f9864`.
WBS acceptance (EQO-W2-10): "acceptance equals W0-04" (EQOA-A4-007 import allowlist at the product callers).

## Product change location

All commits are ancestors of `origin/development` (exit 0). Landing: PR 675 (`4c49cf877`) and the PT-Q02 V2 fixture alignment PR 909 (`dd2723ce2`).

| Part | Commit |
|---|---|
| Ticket and plan | `e996bfeda` |
| Import allowlist threaded through the product callers | `a766d2a7d` |
| A4-007 caller refusal, import-policy derivation, migration-gate tests | `1941a42c1` |
| Mechanical ruff fix | `032a47c00` |
| PT-Q02 V2 stale fixtures aligned with slot and strict host guards | `59df91240` |
| Remaining red tests in the closure scope | `9f13088c5` (PR 1194) |
| PDC-D6-R024 disposition for F-D6-10 | `a53e3f8da` |

Related existing closure evidence by negative test: `docs/project/maintainers/qualification/enterprise_campaign/ECS-S0-03/EVIDENCE.md`.

## Test run

| Field | Value |
|---|---|
| Revision | `0dbba5ac5f2e61e2bce016d57223f4822a5f9864` |
| Command | `uv run pytest tests/unit/applications/test_a4007_caller_import_refusal.py tests/unit/applications/test_a4007_import_policy_derivation.py tests/unit/scripts/test_a4007_migration_gate_allowlist.py tests/unit/scripts/test_check_application_migrations.py tests/unit/applications/test_a4007_certification_import_refusal.py -q` |
| Exit | 0 |
| Counts | 25 passed, 0 failed, 0 skipped (17.5 s) |

## Dispositions

Routed findings: none in the specification table (`-`). EQOA-A4-007 itself is dispositioned by ECS-S5-19 (not this instance).

## Result

Met.
