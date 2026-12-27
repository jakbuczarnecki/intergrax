# ECS-S2-01 re-pin RP10 - ledger rows for the integration-branch product delta

Made by the implementer of ECS-S2-01-RP10. This is not an independent verification and not an acceptance.
No product code, gate assertion, tolerance, known-pending set, window base or comparison logic changed.

## Rows

Module: `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp10_prod_delta.py`.
Row head: `76083e9643ed8db645fe05c63eb4493ee080629a`. Change commit: `2669b00d6d`.

| Path | Causing commits | Before |
|---|---|---|
| `intergrax/debug/models.py` | `ea7018d1f7` | stale row head |
| `intergrax/debug/progress_service.py` | `ea7018d1f7` | no row |
| `intergrax/debug/router.py` | `d534ea0601` | stale row head |
| `intergrax/runtime/long_running/checkpoint_resume_validation.py` | `1c8ad58d03`, `d534ea0601` | no row |
| `intergrax/runtime/long_running/partial_results.py` | `ea7018d1f7`, `23cd91addc`, `1c8ad58d03`, `21aba1987b`, `d534ea0601` | no row |

The set was derived with the functions of `_row_head_freshness.py` at the head above and equals the paths that the
integration branch changes against `development`. Two further paths have no row and get none, because the branch did
not change them and the gate lists them as known unrowed old names of renamed modules:
`intergrax/autonomous_work/worker_recovery_governed_fulfillment_composition.py` (`57a4b66a21`) and
`intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py` (`e9e59974f2`).

2026-12-27: the `partial_results.py` row is removed from the module, because `9b0301131e` left the path with no net
product diff (`REPIN_12.md`).

## Record corrections (findings V-2 and V-3)

`EVIDENCE.md`, `COMPAT_EXACT_DELTA.json` and `accepted_shim_delta_replay_x_05549f9.json`: `document_parser.py` is
marked accepted (OD-AF-64 point 10, ratified by OD-AF-67) and the counts are recomputed with
`production_shim_set_delta()`: 474 historical, 528 current, 57 added, 3 removed; 28 added and 2 removed against the
basis. The specification named 24 / 2 then; PR 2347 (OPD-125, merged 2026-12-26) amended it to 28 / 2.

Corrected after RP10: the `freeze_label` of the fixture called the AFS-W3-22-P19 members pending, although `EVIDENCE.md`
records their acceptance on 2026-12-14. V-2 does not name that statement.

## Commands and exit codes

All with `uv run --no-sync python -m pytest ... -q`, without xdist. Logs under `.tmp/session/`.

| Run | Files | Head | Result |
|---|---|---|---|
| red before the change | freshness `test_real_ledger_matches_the_exact_known_set`, closure-counter integrity, mechanical exit gates | `76083e9643` | exit 1: 4 failed, 21 passed |
| freshness | `test_roadmap_replay_x_row_head_freshness.py` | `2669b00d6d` | exit 0: 16 passed |
| other replay gates | the six other test files of `tests/qualification/roadmap_replay_x` | `2669b00d6d` | exit 0: 381 passed |
| COMPAT-X and witnesses | `test_compat_x_deprecation_r5_p0_gates.py`, `test_compat_x_deprecation_r5_shim_reconciliation_pure.py`, `test_compat_x_pdc_x_p7_repin_delta.py`, `test_ec04_compat_exact_delta_negative_controls.py`, `test_partial_results.py`, `test_g6_api.py`, `test_npsc5e_r2_checkpoint_durable_resume_hardening.py` | `2669b00d6d` | exit 0: 131 passed |

The four red tests were `test_real_ledger_matches_the_exact_known_set`, `test_replay_x_prod_delta_empty_since_dup_x`,
`test_replay_x_closure_counters_computed` and `test_replay_x_b6_r2_reconciliation_zero`.

## Publication condition

The row head must stay reachable from `development` after publication: merge by merge commit, not squash. Otherwise
the freshness gate reports `row_head_unavailable` unless the object is present and the blob is equal.
