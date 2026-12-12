# ECS-S1-12 evidence: GCA host governance composition

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S1-12. Evidence class: V-PROD. Base revision: `e299006f2` (origin/development, includes ECS-S1-06, S1-07, S1-09 and S1-11).

## Finding (I-9 Existing Code First)

The strict GCA host already composed post-run governance from its own authorities: `applications/governed_contractor_application/host/strict_post_run_governance_composition.py` (policy bundle from settings, tenant-bound run record, replay artifact and metrics stores on explicit paths, logging, alerting and blocking actions, history window 20) bound by `host/factory.py`.

One acceptance clause was not met. Replay opened its own `SQLiteRunTraceStore` on the trace database path, while the host loop wrote through a second instance opened by the host observability wiring. The database was the same; the instance was not.

Correction: the composition opens the trace store once and returns it; the factory passes it to `build_harness_host_runtime(trace_store=...)`, which hands it to the existing `wire_host_observability(trace_store=...)` injection point. No new mechanism, no change of actions, window or thresholds. Without a passed store, host behaviour is unchanged.

## Red/green

Red (new tests against the unchanged product code): `uv run pytest tests/qualification/enterprise_campaign/s1_12/test_ecs_s1_12_gca_host_governance_composition.py -q` exit 1, `1 failed, 2 passed`; failing test `test_governance_reads_the_same_instances_the_host_loop_writes` (replay reader and `loop.trace_store` were two `SQLiteRunTraceStore` objects). The two passing tests prove behaviour that already existed.

Green: same file after the correction, exit 0 (included in the first row of Results).

## Clause to test map

Short names: `S12` = `tests/qualification/enterprise_campaign/s1_12/test_ecs_s1_12_gca_host_governance_composition.py` (real strict GCA ASGI factory, real SQLite stores); `COMP` and `FACTORY` = `applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py` and `test_strict_factory_post_run_governance.py`; `SMOKE` = `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`.

| Acceptance clause | Test |
|---|---|
| governance inputs are the same instances the loop writes | `S12::test_governance_reads_the_same_instances_the_host_loop_writes` (trace store: replay reader is `loop.trace_store`; run record store: replay reads the binding's store) |
| missing path fails closed | `FACTORY::test_strict_factory_fails_closed_without_post_run_governance_input` (each of the three paths and two policy configs); `COMP::test_missing_path_raises` |
| missing tenant fails closed | `COMP::test_missing_tenant_raises` |
| foreign tenant fails at run-record write, no metric written | `S12::test_foreign_tenant_fails_at_run_record_write_and_writes_no_metric` (host-composed binding); `COMP::test_foreign_tenant_fails_at_run_record_write_before_metrics` (metrics store never called) |
| action order and window 20 | `S12::test_host_composes_actions_and_history_window`; `COMP::test_composition_binds_host_authorities`, `COMP::test_history_window_is_twenty` |
| ALLOW completes, BLOCK fails | `SMOKE::test_max_steps_rule_blocks_authenticated_strict_run` (authenticated strict HTTP run, test-only `max_steps` values, STRICT posture witness) |
| no default thresholds, block only on actual BLOCK (ECS-S1-11 regression) | `tests/qualification/prod_q/test_prod_q_ecs_s1_11_governance_input_limits.py` |

## Results

Named files, one pytest invocation per package group, no `-n`.

| Tests | Exit | Result |
|---|---|---|
| `S12` and the two `tests/qualification/enterprise_campaign/s1_07/` files | 0 | 17 passed |
| `COMP`, `FACTORY`, `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py` | 0 | 37 passed |
| `SMOKE`, `test_prod_q_ec06_strict_post_run_governance_nexus_loop.py`, `test_prod_q_ecs_s1_11_governance_input_limits.py`, `test_prod_q_ec05_strict_identity_agreement.py` (under `tests/qualification/prod_q/`) | 0 | 27 passed |
| `tests/unit/applications/test_harness_observability_wiring.py`, `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`, `tests/unit/runtime/governance/test_post_run_governance_binding.py` | 0 | 39 passed |

## Product files touched

- `applications/governed_contractor_application/host/strict_post_run_governance_composition.py`
- `applications/governed_contractor_application/host/factory.py`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `intergrax/applications/_shared/observability_wiring.py`

## D-1 statement

Initial actions and their order are unchanged. No threshold value was chosen, proposed or defaulted; test values are test-only.
