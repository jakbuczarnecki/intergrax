# T-IGX-262-A | release the dependency admission thread in every owner

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development 52b16132f

## Scope

Test runs printed a passing summary and the process never exited: a non-daemon `dependency-admission-boundary` thread outlived its owner. The thread stays non-daemon, because stopping it must drain in-flight admission work. Two kinds of cause were found.

Product owner gaps:

- A refused `build_harness_host_runtime` left the declarative invoker open (no runtime exists to close it).
- The declarative and execution-bound compositions materialized the boundary and did not release it when the invoker was refused.
- The Local Workspace task enricher built a new declarative invoker for every task and never closed it. The host now owns one invoker, built on first use and closed on shutdown.
- The lab FastAPI app (also used by scaffolded applications) never closed its harness runtime.

Test wiring:

- dim13, the dim10 fixture (shared with dim16) and the strict HTTP invocation identity fixture served the strict app without entering its ASGI lifespan and never closed the host runtime; `session.close()` does not own that runtime.
- Two FC-1 harness persistence tests never closed the runtime they built.

## Write set

- `governance/tickets/T-IGX-262-A.md`
- `applications/local_workspace_application/host/factory.py`
- `intergrax/applications/_shared/declarative_tool_wiring.py`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `intergrax/harness/lab_fastapi.py`
- `intergrax/runtime/execution/execution_bound_catalog_tool_composition.py`
- `tests/qualification/prod_q/_prod_q_strict_http_invocation_identity_support.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim10_asgi_runtime_identity_continuity_gate.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim13_strict_process_restart_recovery_gate.py`
- `tests/unit/applications/_shared/test_dependency_admission_thread_owner_lifecycle.py`
- `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py`

## Out of scope

Identity qualification `test_h10_...` stays failing; it is a product defect that needs a design decision.

1. The create run fails with `post-run governance: evaluation failed: ValueError` (no `runs` row). Fixed on development by #1106.
2. The sanctioned follow-on (accept or cancel) reuses the create `run_id`. The run record store records a run once, so the follow-on is refused after the provider call with `run record save failed: IntegrityError`. Verified on development 52b16132f.
3. With a duplicate record tolerated (throwaway probe), evaluation still fails with `RuntimeEventPersistenceIntegrityError`: post-run governance assumes one evaluation per `run_id`.

The fix needs a decision on post-run governance identity for follow-on invocations (per execution invocation instead of per run).

Also found, unchanged:

- The default Local Workspace host cannot be built on development: it is strict and has no `dependency_concurrency_admission`, then no continuation state store. Its factory change could not be exercised end to end.
- The Local Workspace invoker is composed without meaningful side effect authorization, which strict composition requires.
- `ExecutionBoundCatalogToolComposition` has no close method; it has no product caller outside its own module.

## Lifecycle state

quality_gate

## Review

Independent review pending.
