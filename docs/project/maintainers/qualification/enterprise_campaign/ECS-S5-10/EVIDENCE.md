# ECS-S5-10 - EQO-W2-09 verification (T-IGX-051-E)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14 (instance ECS-S5-10). Evidence V-RUN, V-DSP. ECS-S5-01: nothing is REUSED, tests re-executed. No product change.

Revision under test: `origin/development` @ `0dbba5ac5f2e61e2bce016d57223f4822a5f9864`.
WBS acceptance (EQO-W2-09): "drain/CAS/UNCERTAIN present".

## Product change location

All commits are ancestors of `origin/development` (`merge-base --is-ancestor`, exit 0). Landing: PR 674 (`e7dd2f0bc`).

| Part | Commit |
|---|---|
| A, B: no second consumer after `stop()`, compare-and-set recovery | `3225fdb64` |
| C: product drain controller and runner seam | `44bccb21c` |
| D: durable projection CAS compares lifecycle fields (EX-D1-07; held at first, landed later) | `171e7110d`, `7ff094a24` |
| E, F: UNCERTAIN reconciler and capped claim release | `7c72873bb` |
| G: producer sites carry `TaskRequest.identity` | `72f31e3dd` |
| Review fixes M-1, L-4 | `41f10a032` |
| Control leg NT-RW-REC-05 | `6d6160657` |

## Test run

| Field | Value |
|---|---|
| Revision | `0dbba5ac5f2e61e2bce016d57223f4822a5f9864` |
| Command | `uv run pytest tests/unit/queueing/test_rw_recovery_no_double_execution.py tests/unit/queueing/test_rw_recovery_producer_identity.py tests/unit/runtime/long_running/test_rw_recovery_uncertain_reconciler.py tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py tests/unit/applications/test_rw_recovery_durable_cas_projection.py tests/qualification/pdc_x/xd/test_xd_05_host_background.py -q` |
| Exit | 0 |
| Counts | 23 passed, 0 failed, 0 skipped (10.4 s) |

## Dispositions

Routed findings: none (`-`). V-DSP: nothing to disposition.

## Result

Met (drain, CAS and UNCERTAIN reconciler present and tested).
