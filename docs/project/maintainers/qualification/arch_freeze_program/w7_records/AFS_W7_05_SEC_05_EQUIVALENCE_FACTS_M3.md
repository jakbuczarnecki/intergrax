# AFS-W7-05 SEC-05 equivalence facts at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Prepared by the AFS-W7-05-P437 recorder on 2026-12-30. Facts only: no ruling, no status change. It addresses the point [second ruling evidence](AFS_W7_05_SECOND_RULING_EVIDENCE_M3.md) left not established: which of the 36 changed product files the 12 test bodies of `tests/integration/runtime/sandbox/reference_substrate/test_reference_physical_egress_qualification.py` execute on Linux. M3 is `af686cd497310f2133eae49caac86428a2a77546`; the analysed tree is branch base `325a485923`, whose non-docs tree equals M3.

## Conclusion

**No changed file reachable** from the executed paths of the 12 test bodies and their fixtures. Separately, 14 of the 36 files are imported at collection time (below).

## Method and its limits

This is an analysis on Windows, **not a test run and not Linux evidence**.

1. Call trace (`sys.setprofile`, `threading.setprofile`) of the module fixtures' code and the 12 test functions, with `platform.system` returning `Linux` and the substrate stubbed: preflight result, netns create and destroy, egress policy apply and read, endpoint server start and stop, and `subprocess.run` in the backend. All 12 functions returned.
2. AST scan of every import, including function-level ones, in the 153 `intergrax/` files executed by that trace and the 18 test-side files (`reference_substrate/`, `sandbox_host/qualification/`).

Stubbed code is in test-side modules whose only product imports are `contracts/sandbox_network_egress.py` (`firewall.py:11`) and `utils/attribute_access.py` (`preflight.py:13`); none leads to a changed file by the scan in step 2. The command run in the network namespace is probe code using `urllib`, with no repository import. Not covered: branches that depend on the real kernel or on `sys.platform`, and branches not taken under the stubbed responses, other than through the static scan.

## Imports of the test side

Test file lines 14-35: `contracts.sandbox_network_egress` (:14), `runtime.sandbox.contracts` (:15), `runtime.sandbox.hosted_session` (:16), the `qualification` package (:17) and `reference_substrate` `backend`, `endpoints`, `firewall`, `preflight` (:22-35). Product imports behind them: `backend.py:10-20`, `firewall.py:11`, `preflight.py:13`, `qualification/probes.py:12`, `qualification/runner.py:12-17`, `qualification/attestation_correlation.py:7`, `qualification/scenarios.py:9`, `runtime/sandbox/hosted_session.py:12-23`. Importing the test module loads 86 repository files, none of the 36.

## Modules executed per test body

Modules under `intergrax/` in which a function ran during the body (module import execution is not repeated per test). Test-side code is not listed.

| Test (line) | Executed `intergrax/` modules | Changed files |
| --- | --- | --- |
| `test_preflight_contract_non_linux_reports_block_reason` (:73) | `integrations/registry/catalog.py` | none |
| `test_control_environment_proves_baseline_connectivity` (:82) | `integrations/registry/catalog.py`, `runtime/sandbox/hosted_session.py`, `utils/time_provider.py` | none |
| `test_allowlisted_host_is_reachable` (:93) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py`, `runtime/sandbox/hosted_session.py`, `utils/time_provider.py` | none |
| `test_non_allowlisted_host_is_blocked` (:102) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py`, `runtime/sandbox/hosted_session.py`, `utils/time_provider.py` | none |
| `test_redirect_escape_is_blocked` (:108) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py`, `runtime/sandbox/hosted_session.py`, `utils/time_provider.py` | none |
| `test_attestation_correlation_passes` (:115) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py`, `runtime/sandbox/hosted_session.py`, `utils/time_provider.py` | none |
| `test_physical_egress_causal_proof_end_to_end` (:124) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py`, `runtime/sandbox/hosted_session.py`, `utils/time_provider.py` | none |
| `test_empty_allowlist_fails_closed` (:137) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py` | none |
| `test_allowlist_does_not_authorize_denied_host` (:148) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py`, `runtime/sandbox/hosted_session.py` | none |
| `test_failure_during_probe_still_cleans_up` (:188) | `integrations/registry/catalog.py`, `runtime/sandbox/hosted_session.py` | none |
| `test_policy_application_failure_does_not_leave_session` (:199) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py` | none |
| `test_missing_kernel_evidence_cannot_assert_enforced` (:221) | `contracts/sandbox_network_egress.py`, `integrations/registry/catalog.py` | none |

`integrations/registry/catalog.py` is the registration context of the autouse fixture `_unrestricted_integration_registration` (`tests/conftest.py:16-22`).

Fixtures and bodies together executed 153 files under `intergrax/` (the larger part is the session start and catalog restore hooks of `tests/conftest.py`); 219 `intergrax/` files were loaded after all bodies. Changed files among either: none. The session fixture `_ensure_agent_fleet_inventory` runs `scripts/maintenance/audit_agent_fleet_legacy.py` as a subprocess; it imports the standard library only. The `conftest.py` report hooks (`pytest_runtest_logreport`, `pytest_sessionfinish`) were not traced; `git grep` shows no `intergrax` import in the modules they name directly.

## The 36 changed files

Paths are under `intergrax/`. Every file: not executed and not loaded in the trace.

| File | Result | Static evidence |
| --- | --- | --- |
| `applications/_shared/application_owned_tool_conformance.py` | not reachable | importers inside the executed set: none; 2 import statement(s) under `intergrax/`, e.g. `applications/_shared/application_owned_tool_wiring.py:7` |
| `applications/_shared/application_owned_tool_wiring.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `applications/_shared/environment_wiring.py:18` |
| `applications/_shared/harness_host_runtime.py` | not reachable | importers inside the executed set: none; 20 import statement(s) under `intergrax/`, e.g. `applications/harness/app.py:26` |
| `applications/_shared/mcp_server_engine.py` | not reachable | importers inside the executed set: none; 4 import statement(s) under `intergrax/`, e.g. `applications/_shared/mcp_application_server.py:20` |
| `integrations/_shared/cloud_task_queue.py` | not reachable | importers inside the executed set: none; 2 import statement(s) under `intergrax/`, e.g. `integrations/_shared/p2/factories.py:11` |
| `queueing/providers/celery/celery_task_queue.py` | not reachable | importers inside the executed set: none; 2 import statement(s) under `intergrax/`, e.g. `integrations/providers/message_bus/celery/opens.py:47` |
| `queueing/task_index.py` | not reachable | importers inside the executed set: none; 6 import statement(s) under `intergrax/`, e.g. `background_tasks/state_store.py:12` |
| `runtime/nexus/errors/tool_scope_violation_error.py` | not reachable | importers inside the executed set: none; 5 import statement(s) under `intergrax/`, e.g. `runtime/nexus/tools/invoker.py:691` |
| `runtime/nexus/tools/invoker.py` | not reachable | importers inside the executed set: none; 19 import statement(s) under `intergrax/`, e.g. `runtime/execution/agent_runtime_context.py:51` |
| `runtime/task/host_tenant_gate.py` | not reachable | importers inside the executed set: none; 3 import statement(s) under `intergrax/`, e.g. `runtime/task/nexus_worker_execution.py:60` |
| `runtime/task/nexus_worker_execution.py` | not reachable | importers inside the executed set: none; 2 import statement(s) under `intergrax/`, e.g. `runtime/task/worker_bootstrap.py:60` |
| `runtime/task/worker_bootstrap.py` | not reachable | only `runtime/task/__init__.py:67` (`TYPE_CHECKING`) and `:151` (`__getattr__` branch, name not requested); 5 import statement(s) under `intergrax/`, e.g. `runtime/task/__init__.py:67` |
| `tools/core/run_tenant_handler.py` | not reachable | importers inside the executed set: none; 11 import statement(s) under `intergrax/`, e.g. `tools/providers/codecraft/handlers.py:6` |
| `tools/registry/runtime.py` | not reachable | importers inside the executed set: none; 88 import statement(s) under `intergrax/`, e.g. `autonomous_work/capability_discovery_adapters.py:25` |
| `tools/providers/codecraft/service.py` | not reachable | importers inside the executed set: none; 4 import statement(s) under `intergrax/`, e.g. `tools/registry/shipped_plugins.py:31` |
| `tools/providers/database/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/database/bundle.py:15` |
| `tools/providers/document/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/document/bundle.py:13` |
| `tools/providers/eval/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/eval/bundle.py:23` |
| `tools/providers/graph/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/graph/bundle.py:13` |
| `tools/providers/interaction/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/interaction/bundle.py:17` |
| `tools/providers/message_bus/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/message_bus/bundle.py:21` |
| `tools/providers/notify/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/notify/bundle.py:21` |
| `tools/providers/records/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/records/bundle.py:21` |
| `tools/providers/vector_store/handlers.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/vector_store/bundle.py:17` |
| `tools/providers/rag/graph_maintenance_handler.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:22` |
| `tools/providers/rag/graph_maintenance_service.py` | not reachable | importers inside the executed set: none; 2 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:23` |
| `tools/providers/rag/handler.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:10` |
| `tools/providers/rag/index_lifecycle_handler.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:41` |
| `tools/providers/rag/ingest_handler.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:17` |
| `tools/providers/rag/ingest_job_handler.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:24` |
| `tools/providers/rag/ingest_job_service.py` | not reachable | importers inside the executed set: none; 3 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:25` |
| `tools/providers/rag/ingest_service.py` | not reachable | importers inside the executed set: none; 3 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:26` |
| `tools/providers/rag/lifecycle_handler.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:61` |
| `tools/providers/rag/list_collections_handler.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:28` |
| `tools/providers/rag/preview_handler.py` | not reachable | importers inside the executed set: none; 1 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/bundle.py:68` |
| `tools/providers/rag/run_tenant.py` | not reachable | importers inside the executed set: none; 11 import statement(s) under `intergrax/`, e.g. `tools/providers/rag/graph_maintenance_handler.py:13` |

## Collection-time imports (not test-body execution)

`tests/integration/runtime/conftest.py` declares the plugin `diag_final_otel_support`, which applies to this directory and imports `harness_host_runtime` (`diag_final_otel_support.py:39`) among others. Importing that plugin alone (with the `pythonpath` of `pyproject.toml:408`) loads 3201 files under `intergrax/`, including 14 of the 36, so their module-level statements execute at collection on Linux too:

`applications/_shared/{application_owned_tool_conformance, application_owned_tool_wiring, harness_host_runtime}.py`, `runtime/nexus/tools/invoker.py`, `runtime/task/host_tenant_gate.py`, `tools/core/run_tenant_handler.py`, `tools/providers/{database,eval,records}/handlers.py`, `tools/providers/codecraft/service.py`, `tools/providers/rag/{ingest_job_service, ingest_service, run_tenant}.py`, `tools/registry/runtime.py`.

No function of these files ran in the trace of the fixtures and bodies. The trace was taken without loading that plugin.
