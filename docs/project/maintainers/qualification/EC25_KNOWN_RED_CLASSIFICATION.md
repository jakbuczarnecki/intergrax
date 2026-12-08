# EC-25 known-red classification

Mandate: `M-003`. Base revision: `dc99bebea` (`development`, includes #1254 and #1260). Host: Windows 11,
`uv sync --extra dev-ci --extra dev-unit-cert --frozen`. Source rows:
[KNOWN_RED_REGISTER.md](arch_freeze_program/KNOWN_RED_REGISTER.md) (not edited here). Complements
[EC25_EVIDENCE_RECEIPT.md](EC25_EVIDENCE_RECEIPT.md). It closes neither EC-25 nor any register row, and
no CI job or qualification gate was run.

Every command below is `uv run --no-sync pytest <paths>`.

## Fixed in this change

| Red | Root cause | Command paths | Result |
|---|---|---|---|
| 8 tests in the scenario runtime baseline | Test defect: they build a lab host without a stub LLM, so the default `ollama` adapter is resolved and the `llm-ollama` extra is absent. They now use the existing `_stub_scenario_llm` fixture. | `tests/unit/applications/test_scenario_runtime_baseline.py` | Before: 8 failed, 17 passed. After: 25 passed. |
| Same file: the test process did not exit | Test defect: compositions were never closed; non-daemon `dependency-admission-boundary` threads kept the interpreter alive. An autouse fixture now closes them. | same | After: only `MainThread` remains and the process exits. |
| `test_mongodb.py` (not a register row; same cause as `KR-07`) | Stale tests: `create_mongodb_document_store()` returns the catalog entrypoint; document I/O is `as_document_store()`. | `tests/unit/integrations/providers/document_store/test_mongodb.py` and the next row's file | Before: 26 failed (`AttributeError`). After: 39 passed (both files). |
| LKW MongoDB backend (found while diagnosing `KR-07`) | Product defect: `resolve_managed_workspace_document_store` returned the catalog entrypoint as a `DocumentStore`. | `tests/unit/applications/local_workspace_application/test_lkw_document_store_factory.py` (new) | Passed with a mocked collection. No live MongoDB run. |
| `KR-07` (durable diagnostics external proof) | Same stale use in `harden_4f_mongo_support.py` and `harden_2a_concurrency_proof_worker.py`. | none | Code fixed; both modules import. **Not proven**: the proof needs a live MongoDB. |

## Register rows

Owner is the register's owner node. Nodes `PT-*` and `T-AF2-*` belong to ARCH-FREEZE.

| Row | Owner | State | Command paths and result, or reason not run |
|---|---|---|---|
| `KR-01`, `KR-02` | unassigned (CI sync line) | Not run | Environment candidates (`pyarrow`, `psycopg` not synced). Unproven. |
| `KR-03` | ARCH-FREEZE | Green | `tests/unit/agents/test_reference_harness_strict.py`: passed (batch A). |
| `KR-04` | ARCH-FREEZE | Green (listed files) | `tests/unit/agents/test_acp_token_budget_enforcement.py`, `..._reactions.py`, `test_acp_token_usage_metering.py`: passed (batch A). |
| `KR-05` | unassigned (secret) | Not run | Needs secret provisioning. |
| `KR-06` | unassigned | Not run | Needs Docker (C10/C15). |
| `KR-07` | ARCH-FREEZE | Code fixed, unproven | See above. |
| `KR-08`, `KR-09`, `KR-10` | ARCH-FREEZE | Not run | Evidence pins and rebinds owned by ARCH-FREEZE. |
| `KR-11` | ARCH-FREEZE | Retired | Not run. |
| `KR-12` | ARCH-FREEZE | Not run | Needs Docker and PostgreSQL (C10/C15). |
| `KR-13` | ARCH-FREEZE | Red: outside this change's paths | `tests/unit/platform_proofs/scenarios/ai_incident_investigation`, `tests/unit/decision_system/qualification/test_ai_incident_adapter.py`, `tests/integration/decision_system/test_ai_incident_investigation.py`, `tests/integration/platform_proofs/test_ai_incident_investigation_agent_platform_e2e.py`: 78 failed, 235 passed, 9 skipped. Main cause (57 error lines): `platform_proofs/scenarios/ai_incident_investigation/application/scenario.py:415` reads `ScenarioRuntimeComposition.nexus_loop`, which no longer exists. The rest are assertion and validation failures that were not diagnosed. The main defect is under `platform_proofs/`, outside the paths of this change. |
| `KR-14` | ARCH-FREEZE | Green | `tests/unit/runtime/events/test_trace_bridge.py` (batch A) and the finalized-trace test in the scenario baseline file: passed. |
| `KR-15` | ARCH-FREEZE | Not run | `compat_x` re-pin is theirs. |
| `KR-16` | ARCH-FREEZE | 1 red: environment | `tests/integration/rag/document_loaders/test_fixture_dataset_ingestion.py::test_docx_ingestion`: failed, provider `python_docx` needs extra `rag-langchain-loaders`; 2 tests of the file skip for missing extras. The image handler file passed. Not proven green with the extra. |
| `KR-17`, `KR-18` | ARCH-FREEZE | Green | The two register node ids: passed (batch A). |
| `KR-19` | ARCH-FREEZE | Not run | No node ids in the register. |
| `KR-20` | ARCH-FREEZE | Partly green | `tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py`: passed (batch C). `trace_x` gates not run. |
| `KR-21` | environment | Not run | Optional extras. |
| `KR-22` | unassigned | Green | `...test_audit_launchers_cross_platform.py::test_launcher_05_freeze_without_accepted_blocked`: passed (batch C). |
| `KR-23`, `KR-24` | ARCH-FREEZE | Green | `test_mcp_catalog_e2e_hung_server_qualification.py` and `test_mcp_surface_opt_in.py`: 30 passed (325 s). `test_mcp_surface_opt_in_runtime.py`: passed (batch C). Open PR #1221 also edits the latter file. |
| `KR-25` | environment | 27 red: environment candidate | The two materialization files with `--basetemp=.tmp/m` in an agent worktree: 27 failed on `FileNotFoundError` for deep paths. A short base temp was not run, so unproven. |
| `KR-26` | ARCH-FREEZE | Not run | `validators.py` already accepts the `freeze_normal_at_` prefix (read, not replayed). |
| `KR-27` | ARCH-FREEZE | Green | `tests/qualification/pdc_x/p6_debt/test_p6debt_ollama_single_manifest.py`: passed (batch B). |
| `KR-28` | ARCH-FREEZE | Green (listed files) | `tests/acceptance/llm_routing/test_mid_run_budget_routing_e2e.py`, `test_production_metering_routing_e2e.py`: passed (batch B). |

Batch A (`KR-03`, `04`, `14`, `16`, `17`, `18`): 49 passed, 1 failed, 2 skipped. Batch B shared a run with
the pre-fix `test_mongodb.py`. Batch C (`KR-20`, `22`, `23`, `25`): 105 passed, 27 failed (all `KR-25`).

## Open pull requests

The file lists of #1218, #1221, #1230, #1231, #1234, #1241 and #1242 were compared with this change; none
edits a file changed here. No red recorded above was found to be repaired by them. Their own reds are not
listed here and were not run.
