# ECS-S5-13 - EQO-W2-12 verification (record-2 residua)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14 (instance ECS-S5-13). Evidence V-RUN, V-DSP. ECS-S5-01: nothing is REUSED, tests re-executed. No product change.

Revision under test: `origin/development` @ `0dbba5ac5f2e61e2bce016d57223f4822a5f9864`.
WBS acceptance (EQO-W2-12): "merge or exact blocker each". Residua (from `EQO_W2_TRAIN_VERIFICATION.md` row W2-12): F-1, B3, B4, F-4, F-5.

## Per-residuum result

All commits are ancestors of `origin/development` (exit 0).

| Residuum | Commit(s) | Test | Disposition |
|---|---|---|---|
| F-4 (T-IGX-043-N, NT-FC1-26 case 2) | `3e7bb5773`, `08efdc7d6`, `6b2273c10` | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` | merged, tested |
| B3 (OTLP composition) | `ea1e7407d`, `ecf45eb76`, `1de7e69ea` | `test_fc2_otlp_composition_fail_closed.py` (ECS-S5-08 run, 151 passed), `test_ec_v3_w02_otlp_fail_closed.py` | merged, tested |
| B4 (sandbox composition) | same | `test_fc2_sandbox_composition_fail_closed.py` (ECS-S5-08 run), `test_ec_v3_w02_sandbox_fail_closed.py` | merged, tested |
| F-5 Parts A/B (T-IGX-051-N) | `fb5b472e6`, `48d8c3117` | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py`, `tests/unit/applications/test_ac4_phase9_production_composition_e2e.py` | merged, tested |
| F-1 Part D (EX-D1-07, durable projection CAS) | `171e7110d`, `7ff094a24` | `tests/unit/applications/test_rw_recovery_durable_cas_projection.py` (ECS-S5-10 run, 23 passed) | merged, tested |
| F-1 recovery residuals WL-K1-A-05..07 | none found on `development` | none | exact blocker below |
| F-5 strict-root supply residuals WL-K1-C-03..04 | none beyond 051-B amendment A1 (see ECS-S5-12) | none | exact blocker below |

## Test run

| Field | Value |
|---|---|
| Revision | `0dbba5ac5f2e61e2bce016d57223f4822a5f9864` |
| Command | `uv run pytest tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py tests/unit/applications/test_ac4_phase9_production_composition_e2e.py tests/unit/applications/test_ec_v3_w02_otlp_fail_closed.py tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py -q` |
| Exit | 0 |
| Counts | 60 passed, 0 failed, 0 skipped (11.2 s) |

## Exact blockers

The WBS marks W2-12 as `WAIT_FOR_OPERATOR|D`. The merged slices above are verified; the two open residual code batches (WL-K1-A-05..07 for F-1, WL-K1-C-03..04 for F-5) have no commit on `development` and need a ticket and an Operator or owner decision to write them; this instance takes no such decision. Inputs missing: an approved ticket for each batch.

## Dispositions

Routed findings: none (`-`).

## Result

Partly met: five of seven residua merged and tested; two residua carry the exact blockers above.
