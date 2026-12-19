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
| admitted environment and dependency set equals the declared set | `test_admitted_dependency_set_equals_declared_set` (admitted entries == declared bindings == tool ids derived from the environment tool profile == `build_reference_host_tool_dependency_concurrency_admission(tool profile)`; profile id equals the projection evidence environment id) |
| run without strict composition refused | `test_strict_host_build_without_registry_projection_is_refused` (durable stores, event persistence, MSE port and the live strict contract authority supplied, so the build reaches the registry check and raises exactly `HarnessHostRegistryAuthorityError` "requires MaterializedRegistryProjection"), `test_strict_host_build_without_contract_authority_is_refused_not_lab_fallback` (`StrictAgentContractAuthorityError`, LAB materializer not called), `test_strict_refuses_manifest_development_registry_mode` |
| absent dependency fails closed, typed | `test_absent_dependency_admission_fails_closed_typed` (`ToolDependencyAttemptBoundaryMaterializationError`) |
| mismatched dependency fails closed, typed | `test_mismatched_dependency_kind_set_fails_closed_typed`; undeclared tool through the live invoker: `DependencyConcurrencyPolicyMissingError` |
| TOOL admission exercised on the real path | `test_tool_admission_through_live_invoker_grants_saturates_and_rejects_undeclared`: calls `RuntimeToolInvoker.invoke` of the live strict host. The invoker asks the live boundary for `TOOL/workspace.list_files` with the state tenant (grant); with the declared capacity held, the invoker returns `DEPENDENCY_ERROR` (`DependencyConcurrencyExceededError`), `NOT_STARTED`; after release the call is admitted again; a registered tool outside the declared set raises `DependencyConcurrencyPolicyMissingError` |
| no LAB or default authority reachable in STRICT | `test_no_lab_authority_reachable_in_live_strict_host` (the authority wired into the live host is a `RosterAgentContractAuthority`, never a `ManifestAgentContractAuthority`; `materialize_manifest_contract_authority_lab_compat` is never called during live composition), `test_revision_bound_refuses_every_lab_fallback`, `test_development_assembly_refuses_projection_authority` |

Test-side substitution in the live invoker test: only the capability grant table of the live invoker is replaced with a grant for the test principal (the live host grants capabilities to its manifest agents only), and one probe tool is registered and removed again. Registry, dependency boundary, inner guard, attempt authorization and task scope are the live strict objects. The granted call reaches the physical executor, which reports `shadow_workspace_not_configured` in this host; that outcome is not an admission refusal.

## Result

11 passed (new file); together with `test_strict_host_dependency_concurrency_admission.py` and `test_prod_q_r1_r5_strict_gca_startup.py`: 20 passed. No Tier boundary was touched.
