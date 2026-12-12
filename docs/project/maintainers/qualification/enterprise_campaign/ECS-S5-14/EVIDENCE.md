# ECS-S5-14 - EQO-W2-13 verification (F-3 / G-9 / Part G, OD-EQO-04)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14 (instance ECS-S5-14). Evidence V-RUN, V-DSP. ECS-S5-01: nothing is REUSED, tests re-executed. No product change. This instance does not gate S5 or S6.

Revision under test: `origin/development` @ `0dbba5ac5f2e61e2bce016d57223f4822a5f9864`.
WBS acceptance (EQO-W2-13): "OD-EQO-04 status only".

## Product change location

All commits are ancestors of `origin/development` (exit 0).

| Item | Commit | Test |
|---|---|---|
| Part G (T-IGX-043-H): Package B strict serving through the hosted runner | `87fcaf321` | `tests/unit/applications/test_wb_gca_hosted_strict_serving.py`, `test_wb_serving_bind_defaults.py`, `tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py` |
| G-09 (T-IGX-043-J): fail-closed unscoped evaluation registry | `aac4b083b` | `tests/unit/applications/test_harness_evaluation_wiring.py` |
| T-IGX-052-E (DP-54, ECAP section 2.C executable), mandated under M-002 | `4c67141c5` (PR 993) | `tests/unit/qualification/test_ecap_section_2c_gate.py` |
| F-3 | no commit | none |

## Test run

| Field | Value |
|---|---|
| Revision | `0dbba5ac5f2e61e2bce016d57223f4822a5f9864` |
| Command | `uv run pytest tests/unit/applications/test_wb_gca_hosted_strict_serving.py tests/unit/applications/test_wb_serving_bind_defaults.py tests/unit/applications/test_harness_evaluation_wiring.py tests/unit/qualification/test_ecap_section_2c_gate.py tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py -q` |
| Exit | 0 |
| Counts | 64 passed, 0 failed, 0 skipped (15.0 s) |

## OD-EQO-04 status and exact blocker

- OD-EQO-04 covers F-3, 052-E, Part G and A4-040 (`EQO_OPERATOR_DECISION_PACKET.md`). The Operator ruling of 2026-11-17 (option A of Q4, `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`): A4-040 (direct `uvicorn.run` in seven applications) stays out of scope; it is re-decided after the RW-SUPPLY ticket reports on `package_b_strict_production_serving_command.py`. Part G itself is landed and green above.
- EQOA-A4-040 in the finding matrix is `PLANNED`, with no ticket, PR or implementation sha.
- Exact external blocker (soft prerequisite X-5 / D-3): no A4-040 result is recorded on `development` (no commit references A4-040). Missing input: the A4-040 disposition within ARCH-FREEZE (decision D-3). Does not gate S5 or S6.
- F-3: no commit; held per the EC-F Group D record cited in `EQO_W2_TRAIN_VERIFICATION.md`. Missing input: its ticket and owner decision.

## Dispositions

Routed findings: none (`-`).

## Result

Part G, G-09 and 052-E: met (located, tested). A4-040 and F-3: exact external blockers named above.

## Correction 2026-12-12 (ECS-S5-13-RES)

The F-3 statements above ("no commit; held per the EC-F Group D record", "exact external blockers named above" as far as F-3 is concerned) are wrong; earlier text is kept as recorded. F-3, the test-hygiene ticket for `test_ac3_phase5_production_lifecycle_e2e.py`, was delivered as `T-IGX-200-A` (review PASS at `fe6b33e45`), merged as `7109a4d73` (#1039, 2026-12-07), with follow-up `212509be2` (#1196). The test file passed at `9d3e06285`. No "Group D" record about F-3 was found. The A4-040 blocker is unchanged.
