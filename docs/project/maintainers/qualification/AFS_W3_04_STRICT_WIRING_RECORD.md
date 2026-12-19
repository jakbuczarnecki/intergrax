# AFS-W3-04 strict wiring record (FC-2, T-IGX-043-B)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-04).
Branch `afs-w3-04-strict-wiring`, based on `origin/development` `b24b655304c8045b843a7842a0b5e9487f1c338a`.
Starting point: the verification record on PR #1455 lists 12 red STRICT wiring tests. Reproduced at head: 13 red in the five named
files, plus `test_capacity_event_bridge_records_backpressure` (capacity, the saturation test) and
`test_nt19_a_persistent_sdk_failure_is_bounded_by_max_retries[langchain-ollama]` (A5-002): 15 red in total.

## Disposition of each failure

| Test | Verdict | Cause and change |
|---|---|---|
| `test_security_plugin_adoption_wiring.py` (3: `allows_valid_security_plugin`, `discovery_disabled_security_evidence_empty`, `fails_on_failed_memory_plugin_load`) | test stale | STRICT now fails closed without an embedding binding (FC-3), without a tenant for tenant-scoped memory and skill policy fragments, and without an explicit sandbox root. `_strict_env` disables RAG, websearch and tenant-scoped memory (the repo convention of `test_environment_snapshot_wiring.py`); the two tests that compose the full wiring pass `tenant_id` and `INTERGRAX_SANDBOX_ROOT`. No assertion changed. |
| `test_tool_skill_bootstrap_evidence.py` (4) | test stale | Same STRICT fixture change for the two `fails_on_*_load_failure` tests (still `pytest.raises(ToolCatalogBootstrapError / SkillCatalogBootstrapError)`). The two non-STRICT skill tests enabled skill ids that no plugin registers (rejected target, rejected collision beta); enabling an unknown skill id now raises `SkillResolutionError` (fail closed). They no longer enable the unregistered ids; the existing assertions are kept, but enabling only alpha makes the profile filter hide beta from `skill_wiring.registry`, so `registry.has(beta)` alone is vacuous. The collision test therefore adds a scan of the unfiltered catalog (`not any(beta in e.skill_ids for e in skill_catalog_snapshot().values())`, as the invalid-target test does) with an alpha positive control. Non-vacuity: with the negative scan temporarily pointed at the alpha id (which is in the catalog) `.venv/Scripts/python.exe -m pytest tests/unit/applications/test_tool_skill_bootstrap_evidence.py -k rejected_skill_plugin_remains_non_active -q --no-header` exits 1, 1 failed (`assert not True`); restored: the file exits 0, 14 passed. Enabling only alpha made the registry assertion for beta vacuous; the catalog scan restores a non-vacuous check, so no check is lost. |
| `gr12/test_gr12_a2_mandatory_cla04_composition.py` (4) | test-support stale | `tests/unit/applications/task_control_product_host_test_support.py` builds a PRODUCT host. Current fail-closed wiring needs an OTLP endpoint (WP2-OBS), a sandbox root (A4-032b), and the explicit `disable_human_decision_persistence=True` acknowledgement (convention of the other STRICT host tests). The helper supplies a loopback OTLP endpoint (`PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT`), a sandbox root under `tmp_path` and the acknowledgement. Test bodies unchanged. |
| `test_plugin_qualification_authority_wiring.py::test_environment_wiring_threads_qualification_bundle_to_policy_runtime` (1) | test stale | `_strict_env` as above, plus `tenant_id` and sandbox root. |
| `test_package_wiring.py::test_strict_product_package_closure_passes` (1) | environment only | Fails with `ModuleNotFoundError: qdrant_client` (the STRICT package-gate profile uses Qdrant). Passes unchanged with the `vector-qdrant` extra installed. No code change. |
| `tests/unit/runtime/capacity/test_ecp_depth_gate.py::test_capacity_event_bridge_records_backpressure` | test stale | `RuntimeEvent` now requires `execution_id`; the test passes `mint_execution_id()`. |
| `scripts/qualification/campaign_b_w2_alpha/probes/pp_nt19.py::test_nt19_a...[langchain-ollama]` (A5-002) | product regressed | See below. |

No production code regressed for the 14 stale or environment failures: each failing path is current fail-closed behaviour.

### A5-002 product fix

`LangChainOllamaAdapter.stream_messages` (`intergrax/llm_adapters/providers/ollama_adapter.py`) fell back to one buffered `chat.invoke` call
whenever the stream failed before any output, after `_execute_streaming` had already spent the retry budget. A persistent
stream failure therefore ran a second, independent budget through `_execute` and did not raise
(`DID NOT RAISE`; up to `2 * (max_retries + 1)` provider attempts). Fix: when `call_config.max_retries > 0` the stream failure is
re-raised, so the cap holds (a retryable error makes up to `max_retries + 1` stream attempts, a non-retryable one a single attempt).
Consequence: with `max_retries > 0` the adapter loses the buffered `invoke` fallback for pre-output stream failures; it is kept only
with `max_retries == 0`. Collected regression test (in `testpaths`):
`tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py::test_persistent_stream_failure_with_retry_budget_raises_and_is_not_reissued_buffered`
(`max_retries=2`, persistently failing `chat.stream`; asserts `LLMProviderTimeoutError` is raised, `chat.invoke` is never called and
`1 <= chat.stream.call_count <= max_retries + 1`).
RED with the guard neutralized (`if False and self.call_config.max_retries > 0:`): `.venv/Scripts/python.exe -m pytest tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py -q --no-header -rf`:
exit 1, 1 failed, 3 passed (`DID NOT RAISE LLMProviderTimeoutError`). GREEN with the guard restored: same command, exit 0, 4 passed; with
`test_d3_f01_stream_guard.py` added: exit 0, 35 passed, 7 skipped. With `max_retries == 0` the documented single buffered fallback is kept
(`test_failure_before_any_chunk_falls_back_to_one_buffered_call`). Failure after output is still re-raised (unchanged).

## RED/GREEN per finding

Method: red-at-prefix. A detached worktree under `.tmp/session/w304` (removed afterwards) at the parent of the fix commit, the HEAD test
file copied in, run with `PYTHONPATH` set to that worktree and the interpreter confirmed to import the prefix tree. Driver: `.tmp/session/w304/prefix.py` (not committed).
Interpreter for every command: `.venv/Scripts/python.exe -m pytest`. A collection `ImportError` means the symbol the test needs did not exist at the prefix (the feature was absent); it is red, but weaker than a behavioural red.
Fix commits are the T-IGX-043-B parts on `origin/development`. The mapping of finding to fix is taken from the spec,
the findings register and the RW plan. WP2-OBS ids follow `governance/tickets/T-IGX-043-B.md` and its plan: WP2-OBS-01 = A4-036 (queue worker), WP2-OBS-02 = A4-032b (sandbox root), WP2-OBS-03 = the stub vision slug (fixed under FC-3, `bfd73a466`, delivered with AFS-W3-05), WP2-OBS-04 = A4-030 (memory organization and session stores). A4-032a (OTLP endpoint) has no WP2-OBS id. An earlier version of this record mapped -01, -03 and -04 wrongly; the rows below are corrected.

| Finding | Fix commit (prefix = its parent) | RED at prefix | GREEN at head |
|---|---|---|---|
| A4-035 capacity fail closed | `0b7c62042` (`a01b7e415`) | `test_nt_rel_10` (behavioural, `test_nt_rel_red_first_probes.py`) at `a01b7e415`: exit 1, `AssertionError: NT-REL-10 resource saturation fail-closed: in-memory Kubernetes scaler must not substitute when INTERGRAX_KUBERNETES_URL is unset` (`assert 'in_memory' != 'in_memory'`); `test_fc2_capacity_fail_closed.py` alone is a collection error (`CapacityQualification` missing) | capacity files below: 22 passed after the fixture fix |
| A4-036, WP2-OBS-01 queue worker no rewrite | `946a6232a` (`0b7c62042`) | `test_nt_rel_09_broker_backend_must_not_build_an_eager_memory_worker[KAFKA, RABBITMQ]` (behavioural) at `0b7c62042`: exit 1, 2 failed, `AssertionError: ... KAFKA was silently rewritten to an in-process worker (broker_url='memory://', task_always_eager=True)`, same for RABBITMQ; `test_fc2_queue_worker_fail_closed.py` + `test_fc2_wiring_posture.py` alone are a collection error (`UnsupportedQueueBackendError` missing) | 16 passed |
| A4-030, WP2-OBS-04 memory org/session admission | `63efe78a6` (`946a6232a`) | `test_fc2_memory_org_session_admission.py`: exit 2, 1 collection error (`MemoryOrgSessionAdmissionError` missing) | within the 16 passed above |
| A4-032a OTLP endpoint (no WP2-OBS id) | `149031101` (`6495498f7`) | `test_fc2_otlp_composition_fail_closed.py`: exit 1, 2 failed, 2 passed (`DID NOT RAISE ConfigurationError` for PRODUCT and STRICT without endpoint) | 30 passed (with the next row) |
| A4-032b, WP2-OBS-02 sandbox root | `149031101` (`6495498f7`) | `test_fc2_sandbox_composition_fail_closed.py` + `test_ec_v3_w02_sandbox_fail_closed.py`: exit 2, 2 collection errors (`SandboxCompositionError`, `package_gate_metadata_environment` missing) | 30 passed |
| A4-032a/b package-gate OTLP qualification constant (not a WP2-OBS finding) | `149031101` | `test_ec_v3_w02_otlp_fail_closed.py` with the OTLP file: exit 2, collection error (`PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT` missing) | 30 passed |
| WP2-OBS-03 vision stub substitution | `bfd73a466` (`24cd7fc53`) | `test_fc3_vision_fail_closed.py`: collection error at the prefix (`VisionAdapterCapabilityError` etc. missing); behavioural probes below | 18 passed in the fresh run |
| EX-L-08 stream-open errors outside breaker and retry (PR #670, merge `cc5d2d0bd`) | red-first commit `b9e12130a` (product tree = `5ba8c4928`) | PR body: stream-open breaker file 6 failed (circuit-open not raised, factory called once) | `test_rw_runtime_stream_open_breaker.py`: 8 passed in the fresh run |
| EX-D3-01 per-call timeout not enforced (PR #670, merge `cc5d2d0bd`) | `b9e12130a` | PR body: timeout file 31 failed (`None` forwarded timeout); the seven new files 119 failed, 116 passed in total | `test_rw_runtime_timeout_enforced.py`: 59 passed, 6 skipped (`llm-anthropic` extra) in the fresh run |
| A5-002 stream retry cap (Campaign B R24) | this change; prefix `b24b65530` (development) | `pp_nt19.py`: exit 1, 1 failed, 7 passed, 2 skipped (`DID NOT RAISE` for `langchain-ollama`) | 42 passed, 9 skipped (with the two d3 files) |

Saturation and drain negatives: `test_capacity_event_bridge_records_backpressure` (backpressure signal reaches the collector) was red at head and is green; `test_fc2_capacity_fail_closed.py` covers refusal without a cluster and the not-fully-qualified intent-only Celery path; the queue-worker file covers refusal of the eager worker in production mode.
The persistent-failure retry cap is `test_nt19_a...` (outside `testpaths`) and the collected d3 f08 test above.
Drain negative tests: closed by the section "Drain negative tests" below (AFS-W3-04 drain residual).

### Behavioural RED for A4-035 and A4-036

Same method as below (temporary prefix worktree, probe file copied in, interpreter confirmed to import the prefix tree).

- A4-035 behavioural RED at `a01b7e415` (parent of `0b7c62042`): `test_nt_rel_10` (in `tests/unit/architecture/test_nt_rel_red_first_probes.py`) exit 1.
  `resolve_kubernetes_backend()` with `INTERGRAX_KUBERNETES_URL` unset returns kind `in_memory` (`assert 'in_memory' != 'in_memory'`), so the in-memory scaler is silently substituted.
  At HEAD the probe takes the `posture` branch and expects `CapacityBackendNotConfiguredError`; it passes.
- A4-036 behavioural RED at `0b7c62042` (parent of `946a6232a`): `test_nt_rel_09_broker_backend_must_not_build_an_eager_memory_worker` (same file, committed form), exit 1, 2 failed.
  Kafka and RabbitMQ with `production_mode=False` build a Celery worker with `broker_url='memory://'`, `task_always_eager=True` (Celery modules faked). At HEAD both raise `UnsupportedQueueBackendError` and no worker is built; the probe passes.
  `test_nt_rel_09_kafka_rabbitmq_must_not_be_silently_rewritten_to_eager_celery` alone is a text scan: it fails at the prefix on the comment text "fall back to eager Celery" and would fail on a leftover comment after a fix, so it is no behavioural evidence.

### Behavioural RED at the parent for A4-030, A4-032b, WP2-OBS-03

The rows above for these three findings are collection errors, weaker than the stage contract wants. The probe file
`tests/unit/architecture/test_afs_w3_04_behavioural_red_probes.py` (8 tests) imports no post-fix symbol and asserts the unsafe behaviour
itself (pattern of `test_nt_rel_10`). Method: temporary worktree `D:/Projekty/_wt/intergrax/af-w3-04-prefix` created at the parent of
each fix, the probe copied in, the HEAD interpreter run with `PYTHONPATH` set to that worktree (confirmed: `intergrax.__file__` is under the prefix tree).

| Finding | Parent | Probe at the parent (exit 1) | Assertion that failed (the defect) | HEAD |
|---|---|---|---|---|
| A4-030 | `946a6232a` | 3 failed (`-k a4_030`) | PRODUCT with organization memory and no store composes with `organization_profile_store=None`, silently skipped; PRODUCT on the document store composes an `InMemoryOrganizationProfileStore`; PRODUCT with persistent memory required composes `InMemorySessionStorage` (admission isolated) | 3 passed |
| A4-032b | `6495498f7` | 2 failed (`-k a4_032b`) | side-effect tools with `SandboxProfile(root=None)` compose a manager at the relative default `build\sandbox_sessions` and create it; side-effect tools with no `SandboxProfile` return `None` (no isolation) | 2 passed |
| WP2-OBS-03 | `24cd7fc53` | 3 failed (`-k wp2_obs_03`) | unconfigured Triton and Hugging Face adapters return one fabricated `object.stub` detection; `StubVisionInferenceAdapter.slug == "yolo_ultralytics"` (masquerades as the real engine) | 3 passed |

All were real behavioural defects at the parent; none was forced. At HEAD the whole file: 8 passed. The prefix worktree is temporary and not part of this change.

## GREEN at head (full commands, exit codes, counts)

All run from the repository root of this branch.

| Command | Exit | Result |
|---|---|---|
| `.venv/Scripts/python.exe -m pytest tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py tests/unit/runtime/capacity/test_ecp_depth_gate.py -q --no-header` | 0 | 22 passed (7 + 15) |
| `.venv/Scripts/python.exe -m pytest tests/unit/applications/test_fc2_queue_worker_fail_closed.py tests/unit/applications/test_fc2_wiring_posture.py tests/unit/applications/test_fc2_memory_org_session_admission.py -q --no-header` | 0 | 16 passed |
| `.venv/Scripts/python.exe -m pytest tests/unit/applications/test_fc2_otlp_composition_fail_closed.py tests/unit/applications/test_ec_v3_w02_otlp_fail_closed.py tests/unit/applications/test_fc2_sandbox_composition_fail_closed.py tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py -q --no-header` | 0 | 30 passed |
| `.venv/Scripts/python.exe -m pytest tests/unit/applications/test_security_plugin_adoption_wiring.py -q --no-header` | 0 | 11 passed |
| `.venv/Scripts/python.exe -m pytest tests/unit/applications/test_tool_skill_bootstrap_evidence.py -q --no-header` | 0 | 14 passed |
| `.venv/Scripts/python.exe -m pytest tests/unit/applications/test_plugin_qualification_authority_wiring.py -q --no-header` | 0 | 7 passed |
| `.venv/Scripts/python.exe -m pytest tests/qualification/governance/gr12/test_gr12_a2_mandatory_cla04_composition.py -q --no-header` | 0 | 12 passed |
| `.venv/Scripts/python.exe -m pytest tests/unit/applications/test_package_wiring.py -q --no-header` | 0 | 7 passed (environment had `qdrant-client` via `uv run --extra vector-qdrant`) |
| `.venv/Scripts/python.exe -m pytest scripts/qualification/campaign_b_w2_alpha/probes/pp_nt19.py tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py -q --no-header` | 0 | 42 passed, 9 skipped (gemini import skipped; environment had `llm-langchain-ollama` extra) |
| `.venv/Scripts/python.exe -m pytest tests/unit/runtime/capacity/test_ecp_depth_gate.py -q --no-header` (after fixture fix) | 0 | 15 passed |

The rows above are the history of the original delivery. `test_ecp_depth_gate.py` did not compile at `cb8551a9f` and was repaired by `1d050987a` (#1493), so "15 passed" there does not describe the merged code; the fresh run below does.

Regression check for the ollama change: `.venv/Scripts/python.exe -m pytest tests/unit/llm_adapters/test_native_ollama_adapter.py tests/unit/llm_adapters/test_ollama_compatibility_optional.py tests/unit/llm_adapters/test_ollama_tool_calling.py tests/unit/llm_adapters/test_ollama_structured_output.py tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py tests/qualification/pdc_x/d3/test_d3_r022_capability_flags.py -q --no-header`:
exit 1, 19 failed, 139 passed, 2 skipped. All 19 failures are in `test_d3_f02_refusal_paths.py` for the claude, mistral, gemini and cohere adapters and fail on
`ModuleNotFoundError` / `ImportError` (`anthropic`, `mistralai`, `cohere`, `google.genai` not installed). They do not reach the diff (no Ollama path) and are environment-only; not repaired.

## Fresh run at current head

Base `88602c17a` (`origin/development`) plus the probe file and this record. One run, `uv run --extra llm-langchain-ollama pytest <13 files> -q --no-header -rs`
(via `igx_bounded.py`): exit 0, 149 passed, 6 skipped, 30.8 s. The only skips are 6 cases of `test_rw_runtime_timeout_enforced.py`
(`optional extra llm-anthropic`); `test_d3_f08_langchain_ollama_stream.py` was collected and passed in full (no skip).

| File | Collected | Result |
|---|---|---|
| `tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py` | 7 | passed |
| `tests/unit/runtime/capacity/test_ecp_depth_gate.py` | 15 | passed |
| `tests/unit/applications/test_fc2_queue_worker_fail_closed.py` | 5 | passed |
| `tests/unit/applications/test_fc2_memory_org_session_admission.py` | 7 | passed |
| `tests/unit/applications/test_fc2_otlp_composition_fail_closed.py` | 4 | passed |
| `tests/unit/applications/test_fc2_sandbox_composition_fail_closed.py` | 7 | passed |
| `tests/unit/model_inference/test_fc3_vision_fail_closed.py` | 18 | passed |
| `tests/unit/architecture/test_nt_rel_red_first_probes.py` | 3 (5 with the A4-036 behavioural probe added by the follow-up) | passed |
| `tests/unit/architecture/test_afs_w3_04_behavioural_red_probes.py` (new) | 8 | passed |
| `tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py` | 65 | 59 passed, 6 skipped |
| `tests/unit/llm_adapters/test_rw_runtime_stream_open_breaker.py` | 8 | passed |
| `tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py` | 4 | passed |
| `tests/unit/hosting/shutdown/test_drain_negative_real_controller.py` | 4 | passed |

No product failure appeared; no product code changed in this item.

## Drain negative tests

Production drain path: `HostedApplicationShutdownExecutor` (`intergrax/hosting/shutdown.py`: stop-intake, drain, cancel phases under one budget) over `BackgroundActiveWorkController` (`intergrax/background_tasks/active_work.py`) and the queue gate `InFlightExecutionAdapter` (`intergrax/fastapi_core/execution/adapters/in_flight_adapter.py`). Refusal at the gate was already covered by `test_queue_worker_active_work_wiring.py` and `test_rw_recovery_drain_wait_for_idle.py`; drain timeout was covered only with fakes (`test_shutdown_executor.py`). New file `tests/unit/hosting/shutdown/test_drain_negative_real_controller.py` (4 tests) drives the executor with the real controller and the real gate holding a stuck request:

- drain timeout with stuck work is bounded, recorded as a `TIMED_OUT` DRAIN phase, `timed_out` and `forced` are set, the request stays counted (`active_work_after == 1`) and is not dropped, and late work is refused after drain and cancel;
- `wait_until_complete` timeout surfaces `timed_out` and leaves work counted;
- a drain over finishing work does not report idle while the request runs, refuses late work (never started), and completes with the request finished;
- `cancel_active_work` is bounded, keeps intake closed and keeps stuck work counted.

No product defect was found: the tests were green from the start (`uv run pytest tests/unit/hosting/shutdown/test_drain_negative_real_controller.py -q --no-header`: exit 0, 4 passed). Non-vacuity by temporary mutation (each reverted; failing counts):

| Mutation | Exit | Result |
|---|---|---|
| gate `stop_intake` does nothing | 1 | 3 failed, 1 passed |
| controller `wait_for_idle` returns at once | 1 | 1 failed, 3 passed |
| gate does not count in-flight work | 1 | 4 failed |
| executor does not record the drain timeout | 1 | 1 failed, 3 passed |

The AFS-W3-04 residual "saturation and drain negative tests pass" is closed. The wait-until-complete test is covered by the in-flight-count mutation only.

## Residuals

- No red-at-prefix residual remains: every FC-2 finding named here has a behavioural red (sections above); the old collection-error rows are kept only as history.
- The probe `pp_nt19.py` has no `/_wt/` path guard in this tree (unlike `pp_ten.py`); it ran from a worktree outside `_wt`.
- The 38-file plan set was not re-run as a whole; the five named files, the capacity and FC-2 files and the adapter regression files above were.
