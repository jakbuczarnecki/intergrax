# ECS-S1-05 evidence: strict runtime composition and typed authority

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S1-05. Evidence class: V-PROD.

## Finding (I-9 Existing Code First)

The existing strict composition path already satisfies every acceptance clause. No product file was changed, so no red-first fix applies; each clause is proven by a test on the real path.

Existing owners used (no parallel mechanism):

- `intergrax/applications/_shared/harness_host_runtime.py` `build_harness_host_runtime` (`production_mode` derived from `ExecutionMode.STRICT`).
- `intergrax/applications/_shared/harness_registry_authority.py` (revision-bound authority, no manifest fallback).
- `intergrax/applications/_shared/strict_host_dependency_concurrency_admission.py` and `intergrax/runtime/resilience/dependency_attempt_boundary_composition.py` (declared TOOL admission, typed materialization error).
- `intergrax/runtime/resilience/local_dependency_concurrency_admission.py` (`DependencyConcurrencyPolicyMissingError`, `DependencyConcurrencyExceededError`).

## Clause to test map

All tests: `tests/qualification/enterprise_campaign/s1_05/test_ecs_s1_05_strict_composition_authority.py`. The live tests share one real strict GCA composition (activated registry projection, real asgi lifespan).

| Acceptance clause | Test |
|---|---|
| composition with `production_mode=True` on the real registry projection | `test_strict_composition_runs_on_real_registry_projection` |
| admitted environment and dependency set equals the declared set | `test_admitted_dependency_set_equals_declared_set` (admitted entries == declared bindings == tool ids of the environment tool profile) |
| run without strict composition refused | `test_strict_host_build_without_registry_projection_is_refused`, `test_strict_refuses_manifest_development_registry_mode` |
| absent dependency fails closed, typed | `test_absent_dependency_admission_fails_closed_typed` (`ToolDependencyAttemptBoundaryMaterializationError`) |
| mismatched dependency fails closed, typed | `test_mismatched_dependency_kind_set_fails_closed_typed`; undeclared tool: `DependencyConcurrencyPolicyMissingError` in the live admission test |
| TOOL admission exercised on the real path | `test_tool_admission_on_real_boundary_grants_saturates_and_rejects_undeclared` (grant up to declared capacity, saturation raises `DependencyConcurrencyExceededError`, release frees the slot) |
| no LAB or default authority reachable in STRICT | `test_no_lab_authority_reachable_in_live_strict_host`, `test_revision_bound_refuses_every_lab_fallback`, `test_development_assembly_refuses_projection_authority` |

## Result

10 passed (new file); with `test_strict_host_dependency_concurrency_admission.py` and `test_prod_q_r1_r5_strict_gca_startup.py`: 19 passed. Recorded with `igx_goal test-record` (epoch 1).

## Limits

The refusal of a bare strict build without projection is raised by an earlier typed strict check (`EffectiveProfileRevisionError`, durable store required) before the registry check is reached; the registry-level refusal is proven separately by the `resolve_harness_host_registry` tests. No Tier boundary was touched.
