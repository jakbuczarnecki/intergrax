# T-IGX-374-A | release the dependency admission thread on normal close

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development f581b4321

## Scope

T-IGX-320-A (PR #1134) released the non-daemon `dependency-admission-boundary` thread when construction fails. Three successful compositions still had no normal close for it. Each now closes through the same invoker close path.

- `ScenarioRuntimeComposition.close()` closes its declarative tool invoker.
- `ExecutionBoundCatalogToolComposition.close()` closes its runtime tool invoker.
- `ProofRuntimeSession.close()` closes the harness runtime; the process environment is restored even when a close fails.

Both `close()` methods are additive and idempotent; no existing signature changed.

## Write set

- `governance/tickets/T-IGX-374-A.md`
- `intergrax/applications/_shared/scenario_runtime_baseline.py`
- `intergrax/runtime/execution/execution_bound_catalog_tool_composition.py`
- `applications/local_workspace_application/model_runtime_proof/runtime.py`
- `applications/local_workspace_application/tests/model_runtime/test_proof_session_close.py`
- `tests/unit/applications/_shared/test_normal_close_releases_admission_thread.py`

## Out of scope

- `build_execution_bound_catalog_tool_invoker_for_qualified_capability` returns only the invoker and drops the composition; closing it needs a public return contract change. It has test callers only.
- `platform_proofs/` and `testing_support/` callers of the scenario runtime do not call `close()`; both trees are outside the M-003 allowed paths.

## Test evidence

- The new tests and both existing admission thread test files: 19 passed, process exit 0.
- Affected suites: 13 tests fail; the same 13 fail without the three source changes (`build_proof_runtime_session` composition and execution-bound qualified execution tests).
- One wider run (including the scenario baseline and marketplace composition files) reported its results but the process did not exit; the leaking caller was not isolated.

## Lifecycle state

quality_gate

## Review

Independent review pending.

Review: PASS @ da2108ee72eceb3ad2d0f6dff3f81eec506afd52
Reviewer session: cli_3eb6001c-9225-483b-bc05-e2826fe8a72e
