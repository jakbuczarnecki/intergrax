# ECS-S5-08 - EQO-W2-07 verification (T-IGX-043-B / T-IGX-043-E)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14 (instance ECS-S5-08). Evidence V-RUN, V-DSP. ECS-S5-01 classification: nothing is REUSED, so the tests were re-executed. No product change.

Revision under test: `origin/development` @ `0dbba5ac5f2e61e2bce016d57223f4822a5f9864`.
WBS acceptance (EQO-W2-07): "fail-closed part1; sandbox part2 status".

## Product change location

Every commit below was checked with `merge-base --is-ancestor <sha> origin/development` (exit 0 for each).

| Part | Commit(s) | Landing |
|---|---|---|
| T-IGX-043-B part 1 (`wiring_fails_closed`, `wiring_posture.py`) | `a01b7e415`, `60aa5282c` | PR 672 (`f262edce6`) |
| part 2 (capacity fails closed without a cluster) | `0b7c62042` | PR 672 |
| part 3 (never rewrite Kafka/RabbitMQ to the eager worker) | `946a6232a` | PR 672 |
| part 4 (organization store and session storage admission) | `63efe78a6` | PR 672 |
| part 5 (documentation reconciliation) | `68c602a7c` | PR 672 |
| review fixes M-1, L-1 | `5a704db59` | PR 672 |
| T-IGX-043-E part 1 (capacity gate asserts fail-closed posture) | `85d12790f` | PR 677 (`475e34cde`) |
| sandbox (part 2 of the W2-07 acceptance) and OTLP legs, split out of 043-B by amendments 2 and 3 | `ea1e7407d` (FC-2 OTLP composition tests), `ecf45eb76` (guarded sandbox, OTLP and package-gate lifecycle), `7ff094a24` | `ec-v7` integration (`ec89a1df8`) |

Sandbox status: ticket T-IGX-043-B amendment 3 removed the sandbox composition guard from that ticket. The guard is present on `development` today (`intergrax/applications/_shared/sandbox_wiring.py`, `runtime_event_delivery_wiring.py`, `wiring_posture.py`) and is exercised by `test_fc2_sandbox_composition_fail_closed.py` (7 tests) and `test_fc2_otlp_composition_fail_closed.py` (4 tests), both green below.

## Test run

| Field | Value |
|---|---|
| Revision | `0dbba5ac5f2e61e2bce016d57223f4822a5f9864` |
| Command | `uv run pytest <13 targets below> -q` (one process, no xdist) |
| Exit | 0 |
| Counts | 151 passed, 0 failed, 0 skipped (175.06 s) |

Targets: `tests/unit/applications/_shared/test_fc2_celery_app_name_precedence.py`, `tests/unit/applications/architecture/test_fc2_capacity_ci_posture_not_used_by_product_code.py`, and under `tests/unit/applications/`: `test_fc2_memory_org_session_admission.py`, `test_fc2_otlp_composition_fail_closed.py`, `test_fc2_queue_worker_fail_closed.py`, `test_fc2_sandbox_composition_fail_closed.py`, `test_fc2_wiring_posture.py`, `test_mem_audit5a_production_provider_admission.py`, `test_mem_audit5a_r2_provider_identity_binding.py`; under `tests/unit/runtime/capacity/`: `test_ecp_control_plane_governance.py`, `test_ecp_depth_gate.py`, `test_fc2_capacity_fail_closed.py`; and the node `tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py::test_audit_ideal_30_4_production_capacity` (T-IGX-043-E regression node).

## Dispositions

- Routed findings: none in the specification table (`-`). V-DSP: no finding to disposition.
- The residuals named in T-IGX-043-B amendments 2 and 3 (OTLP leg a, sandbox leg b) are covered by the landed commits above.

## Result

Met: change located on an identified revision, tests exercising it pass, no routed findings.
