# T-IGX-320-A | release the dependency admission thread when host construction or startup fails

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development c2830d9dd

## Scope

T-IGX-262-A (PR #1115) closed the declarative invoker in the owners that exist after a successful start. A failure after the non-daemon `dependency-admission-boundary` thread was created still left it running, so the process never exited (`test_launcher_owned_lifespan_attachment_failure_releases_writer_lease` passed and then hung). The thread stays non-daemon and no exit is forced.

- Host factories, the strict Governed Contractor ASGI entry, `ApplicationHost.build_fastapi`, the Legal worker entry, the Local Workspace proof composition, the scenario runtime composition and both application scaffolds now open a startup scope. `build_harness_host_runtime` registers the runtime with it, and a raising factory closes it.
- The harness runtime shutdown lifespan is entered first, so a failing later startup step still closes the runtime; it now closes after schedulers stop.
- MCP coupling enters the runtime shutdown lifespan before the mounted inner app lifespan, so a failing inner startup closes the runtime.
- Plugin shutdown runs every callback and raises the collected errors afterwards.
- The execution-bound catalog composition closes its invoker on any later refusal.

## Write set

- `governance/tickets/T-IGX-320-A.md`
- `applications/*/host/factory.py`
- `applications/governed_contractor_application/host/strict_production_serving.py`
- `applications/legal_application/host/main.py`
- `applications/local_workspace_application/model_runtime_proof/runtime.py`
- `intergrax/applications/_shared/startup_resource_release.py`
- `intergrax/applications/_shared/fastapi_mcp.py`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `intergrax/applications/_shared/plugin_bootstrap.py`
- `intergrax/applications/_shared/scenario_runtime_baseline.py`
- `intergrax/applications/_shared/workspace_cleanup_wiring.py`
- `intergrax/harness/app.py`
- `intergrax/runtime/execution/execution_bound_catalog_tool_composition.py`
- `intergrax/scaffold/new_application.py`
- `intergrax/scaffold/new_application_product.py`
- `tests/unit/applications/_shared/test_startup_failure_releases_admission_thread.py`

## Out of scope

Successful compositions without a close owner (`ScenarioRuntimeComposition`, `ExecutionBoundCatalogToolComposition`, the Local Workspace proof session) are unchanged: this ticket covers failures only.

## Lifecycle state

quality_gate

## Process-exit proof

Run on 14e454233973a91bc52984365643565873e485ae (code identical to bc795062e), Windows, one pytest, no `-n`:

- Command: `uv run pytest -q tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py`
- Exit code 0: 6 passed in 20.82s and the process exited (this file holds the test that previously passed and then hung).

Additional subprocess check, run on the bc795062e code with a temporary test that is not part of this PR (a real `create_intergrax_assistant_application` raises after the runtime is built, bound 120 s):

- Command: `uv run pytest -q -s -v tests/unit/applications/_shared/test_startup_failure_releases_admission_thread.py`
- Fixed code: exit code 0, 13 passed; child exit code 0, admission threads 1 at failure and 0 after.
- Same test (`-k process_exits`) on the `intergrax/` and `applications/` sources of c2830d9dd: exit code 1, the child did not exit within 120 s (`TimeoutExpired`).

## Review

Independent review pending.

Review: PASS @ bc795062eec21e3ade48fbc25b46eb8e436d1a5e
Reviewer session: cli_629199ba-c079-42b9-b723-3c3cb5f1e009

Review: PASS @ ae58a488ee232c6811a0e036ffbbfde0d5d26e7a
Reviewer session: cli_c7c506af-27ec-4a81-88bf-e5e111e4f511
