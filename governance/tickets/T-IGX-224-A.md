# T-IGX-224-A: wire LKW strict host composition from platform ports (ARCH-FREEZE)

Mandate: governance/mandates/M-002.yaml

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

READY_FOR_REVIEW

## Scope

- LKW host passes a revision-bound agent contract authority, real built-in memory qualification evidence, a tenant-bound LLM adapter and tool dependency concurrency admission.
- Platform: `build_harness_host_runtime` and the reference projection input builder forward memory admission evidence.
- Open, needs a decision: reference lifecycle has no canonical roster snapshot for contract authority; no ownership rule for the durable execution continuation store.

## Test contract

- `uv run pytest applications/local_workspace_application tests/unit/applications/local_workspace_application -q`

## Write set

- `applications/local_workspace_application/.env.example`
- `applications/local_workspace_application/host/background_worker_factory.py`
- `applications/local_workspace_application/host/background_worker_main.py`
- `applications/local_workspace_application/host/environment_profile.py`
- `applications/local_workspace_application/host/factory.py`
- `applications/local_workspace_application/host/host_runtime_composition.py`
- `applications/local_workspace_application/host/main.py`
- `applications/local_workspace_application/host/reference_lifecycle_input.py`
- `applications/local_workspace_application/hosting/runtime.py`
- `applications/local_workspace_application/tests/lkw_test_composition.py`
- `governance/tickets/T-IGX-224-A.md`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `intergrax/applications/_shared/registry_projection_input_bundle.py`
