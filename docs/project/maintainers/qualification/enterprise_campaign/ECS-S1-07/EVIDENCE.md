# ECS-S1-07 evidence: durable authority and same-instance ownership

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S1-07. Requirement R07. Contracts C-PROD, I-4. Evidence class V-PROD.

## Finding (I-9 Existing Code First)

All three acceptance clauses already hold in product code. No product file was changed, so no red-first fix applies and there is no red run. Each clause is now proven by a test on the real strict path.

Existing owners used (no parallel mechanism):

- `applications/governed_contractor_application/host/factory.py` (strict external-work composition from `ProductionProcessComposition.governed_external_work_host_store_bundle`).
- `applications/governed_contractor_application/host/strict_external_work_host_wiring.py` (`build_strict_external_work_host_session_resources`, `attach_sanctioned_external_work_to_host_runtime`: one boundary, one evaluator, one operation port, the composed four stores).
- `applications/governed_contractor_application/host/production_external_work_composition.py` (adapter and orchestrator built from the injected boundary, evaluator and stores).
- `applications/governed_contractor_application/host/governed_external_work_host_stores.py` (`validate_production_governed_external_work_host_store_bundle`).
- `applications/governed_contractor_application/host/sqlite_governed_external_work_host_store_bundle.py` (durable execution, receipt, bundle, continuation stores over one owned database; `close`).
- `intergrax/applications/_shared/production_process_lifecycle.py` (`open_production_process_lifecycle`: owned bundle recorded on the lifecycle, instance and durability checks, release in `close_process_resources`).

Reused earlier tests (not repeated): ECS-S1-05 live strict composition; `test_prod_q_r1_r7_d4_strict_production_gca_launcher.py` (execution store closed on cleanup); `test_prod_q_r1_r7_q_impl_01_r2_final_durability_and_qualification.py` (missing bundle refused). ECS-S1-08 covers the run-record and replay stores, which are separate from the four host stores here.

## Clause to test map

Files: `tests/qualification/enterprise_campaign/s1_07/test_ecs_s1_07_durable_authority_same_instance.py` (A, one real strict GCA composition on durable SQLite stores, activated registry projection, real asgi lifespan) and `.../test_ecs_s1_07_substitution_and_release.py` (B, real `open_production_process_lifecycle` with durable SQLite GCA stores).

| Clause | Test |
|---|---|
| 1. boundary and stores used by execution are the host-composed instances (`is`) | A: `test_strict_host_runs_on_durable_sqlite_host_stores`; `test_execution_uses_the_four_host_composed_stores_by_identity` (orchestrator execution, receipt, bundle and continuation stores `is` the bundle composed on the session and owned by the lifecycle); `test_execution_uses_the_host_composed_provider_invocation_store_by_identity`; `test_authorization_boundary_and_operation_port_are_the_host_composed_instances` (agent boundary `is` adapter boundary; evaluator behind it `is` orchestrator policy; the agent port wraps that orchestrator; the registry the router executes through serves that same agent); `test_host_runtime_input_boundary_is_adopted_not_replaced` (the host runtime must expose a non-None boundary and evaluator, asserted without any skip; they are the ones execution uses, by `is`) |
| 2. ownership recorded and released on cleanup | B: `test_ownership_of_four_stores_released_on_process_cleanup` (lifecycle records the owned backend whose bundle is the composed one; after `close_process_resources` the closed flag is set, the process slot is free, and each of the four stores raises `GovernedExternalWorkHostPersistenceError` "closed"); A: `test_zz_live_strict_session_close_releases_the_stores_execution_used` (closing the live session closes the very four stores the orchestrator holds) |
| 3. in-memory substitute in STRICT rejected | B: `test_in_memory_host_store_bundle_fails_production_validation`; `test_single_in_memory_store_among_durable_ones_fails_production_validation` (each of the four stores); `test_strict_lifecycle_rejects_in_memory_bundle_in_place_of_owned_durable_bundle` (`ProductionProcessLifecycleError`, "must match owned_governed_external_work_host_store_bundle"); `test_strict_lifecycle_rejects_non_durable_owned_bundle` (`ProductionProcessLifecycleError`, "is not durable") |

Note on error types: the lifecycle rejections raise the typed `ProductionProcessLifecycleError`. The store-bundle validator raises a plain `ValueError` with a fixed message (pre-existing); the tests pin that message. A dedicated subclass was not added to keep the diff test-only.

## Red/green

Not applicable: no product change. Both files were first run once with test-authoring defects (wrong attribute names, a missing `version` argument, a missing class attribute in a test double); those were corrected in the tests, and no assertion was weakened.

## Results

Commands (one pytest per file, no `-n`):

- `uv run pytest tests/qualification/enterprise_campaign/s1_07/test_ecs_s1_07_durable_authority_same_instance.py -p no:xdist -q`: 6 passed, exit 0.
- `uv run pytest tests/qualification/enterprise_campaign/s1_07/test_ecs_s1_07_substitution_and_release.py -p no:xdist -q`: 8 passed, exit 0.

## Product files touched

None. Tier boundaries untouched. Added: the two test files, an `__init__.py` and this record.
