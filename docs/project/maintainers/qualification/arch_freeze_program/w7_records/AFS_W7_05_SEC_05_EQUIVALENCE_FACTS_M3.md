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

## Appended 2026-12-30: committed trace and diff evidence (AFS-W7-05-P439)

Facts only: no ruling, no status change. Evidence directory: [`AFS_W7_05_SEC05_evidence/`](AFS_W7_05_SEC05_evidence/). Tree used by P439: `c9eeb21e3a` (`git diff --stat af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':(exclude)docs'` is empty).

### Provenance

The P437 scripts and outputs were not committed with the record above. P439 found them in the shared session scratchpad (file times 2026-12-30 17:44 to 18:06) and committed copies with line endings normalised to LF. They are not recreations. The P437 loaded-file lists were never written to a file; only counts exist.

### Rerun with the collection plugin

The P437 script was taken without `diag_final_otel_support`. P439 reran it once with that plugin imported before the test module, as a normal collection does, through `run_with_plugin.py.txt`. The first attempt, with the unchanged script, stopped after the eighth test with `RuntimeError: Set changed size during iteration` (the plugin leaves a thread that the profiler records while the script iterates its set). The completed run uses `sec05_trace2_rerun.py.txt`, which differs only by copying the sets before iterating. It is a script run, not a pytest run; a separate P439 pytest-driven recreation made before the originals were found is not committed (it also recorded no changed file executing).

Command from the repository root (copy each `.py.txt` to `.py`): `uv run --no-sync python run_with_plugin.py sec05_trace2_rerun.py <out> <work dir>`.

- Windows 11, Python 3.12.11, `platform.system` patched to `Linux` by the script, substrate stubbed. All 12 test functions returned. This is **not** qualification evidence and not a Linux run.
- Executed by fixtures and bodies: 15 repository files, 5 under `intergrax/`; changed files among them: **none** of 36 (also none per body).
- Loaded after bodies: 3308 repository files, 3201 under `intergrax/`; changed files: the same 14 as above, all loaded by the plugin import; none loaded later.
- Per body the only addition against the table above is `applications/_shared/venv_bundle_runtime_agent_factory_resolver.py` (its builtin-import wrapper around imports).
- The smaller executed set (5 against 153) is consistent with the plugin having performed the imports before tracing started; this cause is inferred, not proven.
- Plugin import profiled separately (`import_time_frames_in_changed_files.tsv`): in the 14 files the only frames are `<module>` and class bodies; no function or method frame.
- `sec05_ast_output.txt`: 153 executed `intergrax/` files and 18 test-side files; the direct imports of a changed file are `intergrax/runtime/task/__init__.py:67` and `:151` of `worker_bootstrap.py`, the `TYPE_CHECKING` and `__getattr__` cases already named in the table above.

### Files and sha256 (LF line endings)

| File | What it is | sha256 |
| --- | --- | --- |
| `sec05_trace2.py.txt` | P437 original, the script behind the tables above | `aadcf81943427ddd6704fb5fc02455bb1820ec5ac6f4e88f00ca7d532cd1508a` |
| `sec05_bodies.txt` | P437 original output: 162 repository files, 153 under `intergrax/` (list), 219 loaded after bodies (count) | `0a3fb868089d361f6bd00774c1901b1a1a445416e3bd4926a765aaf5a2a12638` |
| `sec05_per.txt` | P437 original output, per test body | `536d7985472c68501db754d10795cb0197e1b60678036d7c012e3951de36e5c2` |
| `sec05_plugin.txt` | P437 original output, plugin import alone | `d0d77b38784fe400e2f97becef885b09efdf000c053e786441238dddb0ca7e40` |
| `sec05_trace.py.txt` | P437 earlier version of the script | `1e0be71e2001f644886310897cffb061e4ecce868761225e7807b754a65574d7` |
| `sec05_ast.py.txt` | P437 original AST scan script | `da75193611f929d6cf03c004f8f93fbcb6136b83b65ae5e27ac1c099e7dd5632` |
| `sec05_ast_output.txt` | P439 run of that script on `sec05_bodies.txt` | `d7ab61f74903b01b42adbef9251dc6ea636d44755886889911059e7d12d6ae26` |
| `sec05_trace2_rerun.py.txt` | P439 copy of the script with four `.copy()` edits | `30df1f0c47e31ad02537c7a7ca2ba60a5a683aec60973d9316e86f8e60eb8c72` |
| `run_with_plugin.py.txt` | P439 wrapper: imports the plugin, runs the copy, writes the lists | `2bc46cf5f15ee217c51f4cbe3d1d9e9324e13f5085b7bb5bd6d417e64f3d930b` |
| `rerun_output.txt` | P439 rerun output | `e7f369013b2e37b4d26674d7b5d0767ab7db3f672d2eb82cf11b8e7ccb18fd4c` |
| `executed_files.tsv` | P439 rerun: executed repository files with sha256 | `32bbe09edba856777a50f489045f05f4568a055e742d4025f404fddac1d95585` |
| `loaded_files.tsv` | P439 rerun: loaded repository files with sha256 | `344c06d4af843e01633198742d5549b71ec49ee46a7c984940105732d2aabeaf` |
| `summary.json` | P439 rerun summary | `a9db4f52a70ffe6439aa53bde0c8faffe19c9d3dec0a4ff96d7c36b3af6a2b8e` |
| `trace_import.py.txt` | P439: profile of the plugin import | `7098ffe1a5788c64a4f672623444a60a4be4f1b7ef547202fc4a7893daec51db` |
| `import_time_frames_in_changed_files.tsv` | its output | `de6fe418ec1ad152ef67a2a6cce5c8ba29c93ce90ac525a1a06776ae3cc3a520` |
| `classify.py.txt` | P439: writes the patch and the import-time list | `e4af049a764c891868f5c37223c6683580832f2d9c2238fa74550a6a216c9b5b` |
| `import_time_changes.txt` | its output (AST comparison) | `84c622b562a215d5e1bd9b3184790a1469328d63cbb909e07a3599c4d0116595` |
| `sec05_14_files_277d417a_af686cd4.patch` | `git diff` of the 14 files | `49ac16b6262a519911697b8d2a8f50e46e746103beb63a669a53a0457dc809ad` |

### The 14 collection-imported files, `277d417a70050850833c078bab1818be92d36145` against M3

Line numbers are M3 side hunks of the patch (`git diff -U0`). "Import-time" means a statement that runs at import: module level, class level, or a signature default.

| File (under `intergrax/`) | Confined to function bodies? | Hunks: import-time | Hunks: bodies |
| --- | --- | --- | --- |
| `applications/_shared/application_owned_tool_conformance.py` | no | :44 new parameter `wiring_tenant_id=None`; :5 `noqa` comment only | :65 |
| `applications/_shared/application_owned_tool_wiring.py` | **yes** | none | :35 |
| `applications/_shared/harness_host_runtime.py` | no | :251 new import of `host_tenant_gate`; :327 two new parameters (`None`, `True`) | :630, :857 |
| `runtime/nexus/tools/invoker.py` | no | :159 import of `effective_wiring_for_request`; :675 new method `_require_run_tenant_matches_wiring` | :727, :2254 |
| `runtime/task/host_tenant_gate.py` | no (new file) | imports, constant, `_LOGGER = logging.getLogger(__name__)` (a call at import), two classes, functions | n/a |
| `tools/core/run_tenant_handler.py` | no | :9, :16, :45 imports, two constants, two new classes, helper `_asserted_tenants` | inside the new definitions |
| `tools/providers/codecraft/service.py` | no | :23 imported name `CodeCraftSessionManager` replaced by `get_session_manager` | :155-:161 |
| `tools/providers/database/handlers.py` | no | new imports, constant, new base class `_InvocationBoundSqlHandler`, two classes re-based on it | new `execute` |
| `tools/providers/eval/handlers.py` | no | :7 new import; :59 base of `EvalTrajectoryHandler` changed; :32, :51 import order and layout only | none |
| `tools/providers/rag/ingest_job_service.py` | no | :16 new import | :92 |
| `tools/providers/rag/ingest_service.py` | no | :7-:19 imports changed | :38, :83 |
| `tools/providers/rag/run_tenant.py` | no (new file) | imports, three constants, classes, functions | n/a |
| `tools/providers/records/handlers.py` | no | new imports, new base class `_RunTenantPartitionHandler`, six classes re-based on it | new `execute` |
| `tools/registry/runtime.py` | no | :26 new field default `None`; :48 new keyword parameter default `None`; other hunks are `noqa` comments | :56 |

So only one of the 14 is confined to function bodies. The other 13 touch import-time statements: imports, constants, class and function definitions, base classes, field and parameter defaults, and one `logging.getLogger` call.

### Platform branches

Searched the 5 `intergrax/` files executed in the rerun, and the `reference_substrate/` and `sandbox_host/qualification/` modules (excluding `test_reference_substrate_lifecycle.py`, another test file), for `sys.platform`, `os.name`, `platform.system`, `platform.release`, `geteuid`, `/proc/`, `win32`, `"Linux"`, `"nt"`, `"posix"`. The 148 further files of the P437 list were not searched by hand.

- The 5 `intergrax/` files: no match.
- `reference_substrate/preflight.py:38` (`/proc/version`), :68 (`platform.release`), :80-:81 (`os.geteuid`), :85 (`platform.system() != "Linux"`). The preflight is stubbed in the trace. Its only product import is `intergrax/utils/attribute_access.py` (:13), not one of the 36.
- `test_reference_physical_egress_qualification.py:50` and :75 (`platform.system`).

By reading, none of these branches leads into one of the 36 changed files. Branches that depend on real kernel behaviour or on real subprocess results were not executed.

## Import-time hunk note on the 13 collection-imported files (2026-12-30, item AFS-W7-05-P443)

Facts only, no verdict. By reading the [committed patch](AFS_W7_05_SEC05_evidence/sec05_14_files_277d417a_af686cd4.patch)
(`277d417a` to M3) and by `git grep`; nothing was executed for this note. Line numbers are M3-side. Fourteen changed files are
collection-imported; `application_owned_tool_wiring.py` changes only a function body, which leaves the 13 below. Not
independently reviewed.

"Shared object" means a registry or global object used by the sandbox, catalog or egress objects of the 12 test bodies. Those
are: the fixtures `reference_backend` and `qualification_runner` (`test_reference_physical_egress_qualification.py:58-70`),
`ReferenceSandboxBackend.create_session_with_security` (:139, :212, :226), `HostedSandboxSession.open` (:152),
`QualificationSandboxProvider` and `QualificationRunner` (:189-191), `canonicalize_network_egress_allowlist` (:143), and the
integration catalog through the autouse fixture `tests/conftest.py:16-22` (globals
`intergrax/integrations/registry/catalog.py:30-39`).

| File (M3 lines) | Import-time change | Registers, decorates or mutates |
| --- | --- | --- |
| `application_owned_tool_conformance.py` :5, :44 | `noqa` comment; new parameter `wiring_tenant_id: str \| None = None` | A `None` default; no shared object named |
| `harness_host_runtime.py` :251, :327-328 | Imports `TenantBoundHostTaskExecution`; two keyword parameters with constant defaults | Loads `host_tenant_gate` (next rows); the defaults mutate nothing |
| `runtime/nexus/tools/invoker.py` :159, :675 | Imports `effective_wiring_for_request`; new method `_require_run_tenant_matches_wiring` | Adds a name to the module and a method to `RuntimeToolInvoker`; no shared object named |
| `runtime/task/host_tenant_gate.py` (new) | Imports; `_LOGGER = logging.getLogger(__name__)`; constant; `HostTenantRefused(PermissionError)`; a function; `TenantBoundHostTaskExecution(HostTaskExecution)` with `@dataclass(frozen=True, slots=True)` and a `@classmethod` | `getLogger` adds an entry to the process-wide logging manager. The decorators act on the new class only. The subclass is added to interpreter class bookkeeping of its base |
| `tools/core/run_tenant_handler.py` :9, :16-33, :45-69 | `typing` import; two constants; `RunTenantRefusedError`; a function; `RunTenantBoundToolHandler(ServiceToolHandler)` with `ClassVar`s | New classes only; the subclass is added to interpreter and `ABC` bookkeeping of its bases |
| `tools/providers/codecraft/service.py` :23 | Imports `get_session_manager` instead of `CodeCraftSessionManager` | Rebinds a module name; the manager is called inside function bodies (:155-161) |
| `tools/providers/database/handlers.py` :6-39 | Imports; one constant; new base `_InvocationBoundSqlHandler`; two handler classes re-based | Class creation only; no registration call in the hunks |
| `tools/providers/eval/handlers.py` :7-59 | Imports, import order, layout; `EvalTrajectoryHandler` base changed to `RunTenantBoundToolHandler` | Class creation only |
| `tools/providers/rag/ingest_job_service.py` :16 | Imports `bind_idempotency_key_to_tenant` | Loads `rag/run_tenant` (next rows); no statement of its own besides the import |
| `tools/providers/rag/ingest_service.py` :7-19 | Import changes | Binds module names; no statement besides imports |
| `tools/providers/rag/run_tenant.py` (new) | Imports; three constants; an exception class; two functions; two handler classes, one with `ClassVar` overrides | New classes only, with the same interpreter bookkeeping |
| `tools/providers/records/handlers.py` :4-71 | `noqa`, imports, new base `_RunTenantPartitionHandler`, six classes re-based | Class creation only |
| `tools/registry/runtime.py` :8-77 | `noqa` comments; `RegisteredTool` field `wiring_tenant_id: str \| None = None`; `ToolRegistry.register` keyword parameter with `None` default | Changes the shape of `RegisteredTool` and the signature of `register`; nothing is registered at import |

Searches and their limits:

- An added-line search of the patch for `register_integration`, `_CATALOG`, `_REGISTRATION`, `.register(`, `globals(` and
  `setattr(` has no match. No hunk writes the integration catalog. The only decorators on added lines are the two in
  `host_tenant_gate.py`.
- `git grep` for `__init_subclass__` and `metaclass` in the base modules searched (`tools/core/handler.py`,
  `tools/tool_executor.py`, `runtime/execution/host_task.py`) has no match.
- `git grep` for `__subclasses__`, `gc.get_objects` and logger enumeration over `reference_substrate`,
  `tests/integration/providers/sandbox_host/qualification`, `runtime/sandbox` and the catalog module showed no match, so no reader
  of the interpreter or logging bookkeeping named above was found in that scope.

**Conclusion by reading:** no import-time hunk was found to register, decorate or mutate a shared object in the sense above; the
effects found are class creation, module-name binding and one new logger. **Not established:** effects of the module bodies that
these new imports load transitively (they were not read for this note); the absence of an enumerating reader outside the searched
scope; anything that only a run on the Linux root environment would show.
