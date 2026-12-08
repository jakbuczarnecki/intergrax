# T-IGX-224-A: wire LKW strict host composition from platform ports (ARCH-FREEZE)

Mandate: governance/mandates/M-002.yaml

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Lifecycle state

ready_for_audit

## Scope

- LKW host passes a revision-bound agent contract authority, real built-in memory qualification evidence, a tenant-bound LLM adapter and tool dependency concurrency admission.
- Platform: `build_harness_host_runtime` and the reference projection input builder forward memory admission evidence.
- Reference deploy persists the effective roster snapshot and package contract metadata through existing stores; authority stays fail-closed.
- One configured durable continuation file per process (API, worker), created only by the explicit `continuation_state api|worker` step; neither process resumes the other's continuations.
- The Local Workspace host composition (runtime and continuation file) is closed through the T-IGX-320-A startup release scope and shutdown lifespans, and by the worker on stop. Releasing the tool admission thread on host failure is delivered by T-IGX-320-A and T-IGX-262-A.
- Strict boot test substitutes only the document database server.

## Test contract

- `uv run pytest applications/local_workspace_application tests/unit/applications/local_workspace_application -q`

## Write set

- `applications/local_workspace_application/.env.example`
- `applications/local_workspace_application/host/background_worker_factory.py`
- `applications/local_workspace_application/host/background_worker_main.py`
- `applications/local_workspace_application/host/continuation_state.py`
- `applications/local_workspace_application/host/environment_profile.py`
- `applications/local_workspace_application/host/factory.py`
- `applications/local_workspace_application/host/host_runtime_composition.py`
- `applications/local_workspace_application/host/main.py`
- `applications/local_workspace_application/host/reference_lifecycle_input.py`
- `applications/local_workspace_application/host/settings.py`
- `applications/local_workspace_application/hosting/runtime.py`
- `applications/local_workspace_application/tests/conftest.py`
- `applications/local_workspace_application/tests/host/test_strict_host_boot.py`
- `applications/local_workspace_application/tests/lkw_test_composition.py`
- `governance/tickets/T-IGX-224-A.md`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `intergrax/applications/_shared/production_execution_continuation_store.py`
- `intergrax/applications/_shared/reference_runtime_materialization.py`
- `intergrax/applications/_shared/registry_projection_input_bundle.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_bootstrap_conformance.py`

## Review

Review: PASS @ f01ff3c66640abf46144554f0f887dc988f0e668
Reviewer session: cli_4b353f69-ae57-43c0-8eb6-bbb94461304b
