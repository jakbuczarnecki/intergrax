# WP-I row verdicts at M3 `ef79ae447d20f71099aea0a045c25c93f777cbe8` (AFS-W7-05-P289)

Independent row auditor, families DEBT (6) and REL (11), 17 rows (AFS-W7-10, AFS-W7-17; N7). The auditor implemented, recorded and produced evidence for none of these rows before this audit, and edited no register, test or product file. Records and registers were read at `development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`; code at M3 (`git diff --shortstat ef79ae447d 524805e7c0 -- . ':(exclude)docs'` is empty). No row status is changed by this file.

## 1. Evidence sources

| Key | Source |
| --- | --- |
| CI | `ci full` run 51918289595 at `b7606d2721`, success, all `gate-tests-shard` jobs (`pytest tests/unit ... -m "gate and not no_ci"`). Carry-forward: `git diff --stat b7606d2721 ef79ae447d -- . ':(exclude)docs'` lists only `tests/qualification/ebh_7/_constants.py`; no product or unit-test input differs. |
| Q | Local run at M3 code: `test_afs_w7_05_equal_owner_claim.py`, `..kafka_offset_commit.py`, `..kafka_producer_delivery.py`, `test_afs_w7_10_idempotency_claim.py`, `test_confluent_kafka_consumer_transient_poll.py`, `test_document_store_worker_loop_resilience.py` (all `tests/unit/queueing/`): 183 passed, exit 0. |
| D3 | Local run, `tests/qualification/pdc_x/d3/`: f01, f02, f03, f07, f08, f13, r004, r006_r015, r011: 138 passed, 7 skipped, 30 failed. All 30 failures are absent optional provider packages (`mistralai`, `cohere`, `google.genai`, `langchain_ollama`) in f01, f02, f08. Rerun of those three files with the extras `llm-mistral`, `llm-langchain-ollama`, `llm-gemini`, `llm-cohere-native`: 94 passed, 0 failed, 0 skipped. |
| L | Local runs: `test_tool_life_x_batch_a_deadline_hierarchy.py` 9 passed; `test_rw_runtime_timeout_enforced.py` 65 passed; `test_fc2_sandbox_composition_fail_closed.py` 7 passed; prod_q IG-F01 and S2b 2 passed; `test_xd_05_host_background.py` 4 passed; `test_rw_supply_strict_validator_refuses_weak.py` with `test_rw_supply_host_strict_security_composition.py` 15 passed. |
| C | Read-only checkers on an export of `ef79ae447d`: compatibility seam inventory OK, 169 entries (exit 0); enterprise debt register check OK (exit 0); `eder_freeze_counters.py --check` exit 1: 1073 rows, one undisposed (`TRIAGE_PENDING`), partial 1, unassessed 0. |
| X | Closing round for FRZ-DEBT-05: the 48 files of section 4, run once at M3 code, one area per pytest call (21 calls), admission check on, with the extras `dev-ci`, `llm-mistral`, `llm-langchain-ollama`, `llm-gemini`, `llm-cohere-native`. 20 calls exit 0. Totals over 21 calls: 592 passed, 4 failed, 1 skipped. The failures are all in the COMPAT-X pin file and the skip is the live Chroma test (section 4). |

Local JUnit files are kept in the auditor worktree under `.tmp/w7rows/` and are not committed.

## 2. Verdicts

| Row | Verdict | Class | Evidence | Carry-forward | Closing action |
| --- | --- | --- | --- | --- | --- |
| FRZ-DEBT-01 unresolved architecture blocker = 0 | PASS | - | C: register check OK; `register.jsonl` rows with `frz_arch_freeze_impact=BLOCKS` are 71 `EXCEPTION_ACCEPTED` and 37 `CLOSED_VERIFIED`, none open. The one open row (`EDER-D-0569`) is `CONDITIONS`. Deferred findings DF-052 and DF-139: the later entries record the rows settled. DF-140 (test coverage) and DF-143 (stage-audit standing; its debt rows are excepted) are process items, not architecture blockers. | Register read at `524805e7c0`. | none |
| FRZ-DEBT-02 unresolved transitional authority = 0 | EXCLUDED (X-1) | - | `OD-AF-35` O9 (DEBT-02 excluded, not passed; NT-DEBT-02-1 not implemented, the property is not mechanically gated); `OD-AF-64` point 8 (the exclusion holds at the final candidate), ratified by `OD-AF-67`. | Decision record, not SHA-bound evidence. | none for the row |
| FRZ-DEBT-03 temporary compatibility seam = 0 | PASS | - | C: 169 entries, of which 156 `bundle.py::create_*` are durable by `OD-AF-60` and the rest are covered by `OD-AF-35` O4. The uninventoried surfaces found earlier are removed (`docling_converter_factory.py` and the four `websearch/providers` re-exports are absent at M3) or durable (`docling_server_parser.py`, `document_loader_config.py`, `OD-AF-63`; `search_hit.py`, `response_schema.py`, `PRIOR_AGENT_OUTPUTS_KEY`, `OD-AF-62`, `OD-AF-63`). A new wording scan of `intergrax/`, `agents/`, `applications/` found no uncovered surface declared temporary as a compatibility seam (see section 5 for three transitional markers that are not seams). | CI (both `test_rw_debt03_*` architecture tests are gate-marked); checker run at M3. | none |
| FRZ-DEBT-04 PARTIAL inside frozen scope = 0 | NOT DETERMINABLE | P | Two records still say PARTIAL. (a) `EDER-D-0569`: counter partial = 1 (section 3). (b) `PDC-D6-R024`, not among the 15 items of `OD-AF-47` ruling 1: `PDC_EXCEPTION_REGISTER.md` `EX-D6-05` "the row stays PARTIAL"; debt register section 6 `F-D6-10`. The code gap of (b) is closed: `assert_product_host_security_configuration` (`security_assembly_resolver.py`) is called from host startup in `harness_host_runtime.py`, with negative tests (L: 15 passed, an independent confirmation at M3). The PDC matrix PARTIAL column is a generated planning snapshot and was not used as the count. | L at M3. | One record change under AFS-W7-10: close `EDER-D-0569` as in section 3, and close `EX-D6-05` / `F-D6-10` with `PDC-D6-R024` rated (D6 owner, T-IGX-051-B), citing this run. |
| FRZ-DEBT-05 DEFERRED inside frozen scope = 0 | PASS | - | Register: no `DEFERRED` disposition (C). Exceptions out of scope are named by `OD-AF-47` ruling 4 and `OD-AF-48`. Ruling 4 closes the repaired exceptions only after independent confirmation by tests at M3; that confirmation now exists. The "Facts at M3" table of the exception register cites 69 test files: the 14 collected by the unit gate shards (CI), and 55 others, of which one is a fixture and 54 were run by this auditor (L, D3, X). Every file cited for an exception passed. The four failures of X are in a file the register names as not cited for ownership (`EX-D4-05`); the one skip is a live test no exception relies on (`EX-L-04` states it does not assert the property). | CI; runs at M3 code. | none |
| FRZ-DEBT-06 every N/A or outside-scope item evidence-backed | PASS | - | C: 195 rows `SUPERSEDED` (67) or `WITHDRAWN` (128), all classified `NA-EVIDENCED` by the counter (none undisposed for lack of evidence); out-of-scope PDC items and exceptions cite `OD-AF-47` / `OD-AF-48`. Observation carried: part of the `path@sha` citations name a record that does not exist at that sha; the record exists at head. | Register read at `524805e7c0`. | none |
| FRZ-REL-01 timeout ownership explicit | PASS | - | L: deadline hierarchy 9 passed, LLM enforced timeout 65 passed; D3 f03 passed. R-P7-04 stays a stated limitation. | Runs at M3. | none |
| FRZ-REL-02 retry ownership explicit | PASS | - | `provider_retry_budget.py:8` and `local_provider_retry_budget.py:11` derive from `contracts/retry_budget.py`; no `intergrax/` import of `step_retry_budget`; `test_r1_step_retry_budget_does_not_mint_attempt` (CI). Duplicate dormant budgets accepted as `EDER-F-0143`. | CI. | none |
| FRZ-REL-03 idempotency ownership explicit | PASS (A) | - | Q; L (IG-F01, S2b); CI (`test_nt_prd_08_2_*`). Residuals `EDER-D-0364`, `-0344`, `-0296` are `EXCEPTION_ACCEPTED` (`OD-AF-40`, delegated ruling, `OD-AF-47` ruling 6). Live duplicate submission is X-1 (`OD-AF-27`). | Q and L at M3; section 6. | none |
| FRZ-REL-04 cancellation propagates | PASS | - | D3 r011 (23 passed); L xd_05; CI (`test_mcp_scenario_07_client_cancellation`). | Runs at M3. | none |
| FRZ-REL-05 external operation termination explicit | PASS (A) | - | `external_operation_seams.py:20,26` `supports_native_cancel=False`, `:28` remote termination stated; D3 r011; L IG-F01. Residuals as REL-03, section 6. Live termination is X-1. | Runs at M3. | none |
| FRZ-REL-06 provider failure typed | PASS | - | D3 r006_r015, f13, f01, f02, f08 (all passing with the provider extras). | Runs at M3. | none |
| FRZ-REL-07 no hidden infinite retry or fallback | PASS | - | CI (`test_nt_rel_red_first_probes.py`, OTLP composition); L sandbox composition; D3 f08, r004. | CI; runs at M3. | none |
| FRZ-REL-08 bounded concurrency and admission | PASS (A) | - | CI (`test_fc2_capacity_fail_closed.py`, `test_fc2_queue_worker_fail_closed.py`). Distributed admission on live infrastructure is X-1. | CI. | none |
| FRZ-REL-09 queue, backpressure, overload | PASS (A) | - | CI (NT-REL-09 probes); Q (Kafka offset, delivery, transient poll). Live broker behaviour is X-1. | CI; Q at M3. | none |
| FRZ-REL-10 saturation deterministic | PASS (A) | - | CI (NT-REL-10 probe, `test_fc2_capacity_fail_closed.py`). Live backend saturation is X-1. | CI. | none |
| FRZ-REL-11 throttling cannot unbound retry or bypass | PASS (A) | - | CI (NT-REL-07 probe); D3 r004, f08, r006_r015. Live provider throttling is X-1. | CI; runs at M3. | none |

## 3. `EDER-D-0569` (the undisposed row)

- What it is: an A7 `LIMITATION` entry (`G4-0457`), LOW, owner EBH-7: "Auditor did not fully re-execute the suite; GHA run is external to the repo". `lifecycle_state=TRIAGED`, `disposition=TRIAGE_PENDING`, impact `CONDITIONS`, task `AFS-W6-11`.
- Its closure condition: "Closes on the independent B6 re-execution of the suite at the freeze pin recorded by AFS-W6-11, incl. replay dispatch; verified at AFS-W7-10."
- Recorded coverage: no decision or disposition closes it. `OD-AF-40` point 4 leaves it for a later step; the M3 pin record says it stays undisposed until verified at AFS-W7-10; DF-174 explains the script exit code; the AFS-W2-03 acceptance text let it stay PARTIAL only until AFS-W6-11's evidence.
- Verification as AFS-W7-10 row auditor: the condition is met. Replay dispatch run 51930252239 (`workflow_dispatch`, head `cdadac49d8`, `TEST_EXECUTION_SHA` = M3) is success; `EBH_7_B6_T3_VERDICT_RECORD.md` (AFS-W7-05-P272) records 769 tests, 760 passed, 9 registered skips, 0 failed, artifact sha256 `d4a4d2947be9ea8c8e67e7b8aeff66638e969004e127b36505e6964854237b68`, verdict PASS; `OD-AF-77` recognises the AI auditor as independent for that audit at M3. Limit, stated openly: the B6 auditor did not run pytest itself; the re-execution is the dispatch run, judged by the auditor from its artifact. This verifier reads that as satisfying the condition. B6 acceptance is a separate Operator matter and is not part of this closure condition.
- Exact closing action: update the row in `enterprise_debt_register/register.jsonl` to closed (`CLOSED_VERIFIED`), `closure_evidence` = the B6 verdict record at its `path@sha` plus run 51930252239 and the artifact sha256, `independent_audit_ref` = this file or the B6 record; remove it from `partial_inventory.jsonl`; regenerate dependent register views; `check_enterprise_debt_register.py` and `eder_freeze_counters.py --check` must both exit 0.
- Owner: the AFS-W7-10 record owner (the integrator or register writer of the closure flow), not this auditor and not the Operator.

## 4. FRZ-DEBT-05 closing run

Result (all at code identical to `ef79ae447d` outside `docs/`):

| Area | Files | Result |
| --- | --- | --- |
| `tests/integration/agent_distribution` | 2 | 11 passed |
| `tests/integration/eval` | 1 | 2 passed |
| `tests/integration/rag` | 3 | 6 passed, 1 skipped (`test_chroma_live_qualification.py:332`, needs `INTERGRAX_RUN_CHROMA_LIVE=1`; live, X-1) |
| `tests/qualification/compat_x` | 1 | 4 passed, **4 failed** (section 5) |
| `tests/qualification/control_planes/ctrl_x` | 1 | 8 passed |
| `tests/qualification/mcp_server_x` | 3 | 65 passed |
| `tests/qualification/pdc_x/d1_repair`, `d4`, `d5`, `d7`, `p6_repair` | 6 | 79 passed |
| `tests/unit/agent_distribution` | 1 | 14 passed |
| `tests/unit/applications` | 10 | 71 passed |
| `tests/unit/core`, `eval`, `hosting` | 4 | 17 passed |
| `tests/unit/llm_adapters` | 3 | 149 passed |
| `tests/unit/queueing` | 6 | 88 passed |
| `tests/unit/rag`, `runtime`, `tools` | 7 | 78 passed |

Source of the list: files cited in "Facts at M3" of `PDC_EXCEPTION_REGISTER.md` that are not in the unit gate shards. Already run here and left out of the list: `test_xd_05_host_background.py`, the two `test_rw_supply_*strict*` files, `test_document_store_worker_loop_resilience.py`, `test_d3_f02_refusal_paths.py`, `test_rw_runtime_timeout_enforced.py`. `tests/fixtures/g09_tenant_evaluation_registry.py` is a fixture, not a test file. Run per area, one pytest at a time.

```text
tests/integration/agent_distribution/test_ac6_trust_lifecycle_e2e.py
tests/integration/agent_distribution/test_enterprise_projection_rehydration_e2e.py
tests/integration/eval/test_nexus_eval_runner.py
tests/integration/rag/test_graph_reingest_qualification.py
tests/integration/rag/test_same_source_reingest_serialization.py
tests/integration/rag/vectorstore/test_chroma_live_qualification.py
tests/qualification/compat_x/test_compat_x_rp4_pin_negatives.py
tests/qualification/control_planes/ctrl_x/test_ctrl_x_r1_evaluation_plane.py
tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_composition_exposure.py
tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py
tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py
tests/qualification/pdc_x/d1_repair/test_d1_repair_emergency_authorization.py
tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py
tests/qualification/pdc_x/d5/test_d5_comparison.py
tests/qualification/pdc_x/d5/test_d5_evidence_and_tenant.py
tests/qualification/pdc_x/d7/test_d7_recurrence.py
tests/qualification/pdc_x/p6_repair/test_p6r_d8_worker_bootstrap.py
tests/unit/agent_distribution/test_emergency_revocation_response.py
tests/unit/applications/contracts/test_host_deployment_profile_business_agents_flag.py
tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py
tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py
tests/unit/applications/test_harness_host_recurrence_wiring.py
tests/unit/applications/test_rw_recovery_durable_cas_projection.py
tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py
tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py
tests/unit/applications/test_rw_tenant_online_evaluation_observation.py
tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py
tests/unit/applications/test_wf_tenant_evaluation_fail_closed.py
tests/unit/core/plugins/test_rw_supply_installed_file_digest.py
tests/unit/eval/test_eval_runner.py
tests/unit/hosting/shutdown/test_shutdown_executor.py
tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py
tests/unit/llm_adapters/test_rw_runtime_refusal_normalization_matrix.py
tests/unit/llm_adapters/test_rw_runtime_stream_open_breaker.py
tests/unit/llm_adapters/test_rw_runtime_typed_error_contract_v1.py
tests/unit/queueing/test_afs_w3_23_p9_queue_crash_recovery.py
tests/unit/queueing/test_rw_recovery_no_double_execution.py
tests/unit/queueing/test_rw_recovery_producer_identity.py
tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py
tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py
tests/unit/queueing/worker/test_ecs_s5_42_p36_wake_row_lease_renewal.py
tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py
tests/unit/rag/vectorstore/test_integration_vectorstore_bootstrap.py
tests/unit/runtime/long_running/test_rw_recovery_uncertain_reconciler.py
tests/unit/runtime/nexus/test_rw_tenant_artifact_read_binding.py
tests/unit/runtime/security/test_rw_supply_audit_trail_tamper_evidence.py
tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py
tests/unit/tools/providers/vector_store/test_vector_store_tools.py
```

## 5. Findings for the deferred register

- Transitional markers with no register or exception row, not seen by the seam checker patterns: `intergrax/runtime/execution/agentic.py:7-8` (RuntimeRequest "TRANSITIONAL"), `intergrax/prompts/inventory/default_inventory.py:16` and `models.py:60` ("transitional"), `intergrax/contracts/tracing/events.py:138-139` (names a "Nexus compatibility re-export").

- Red at M3 (pre-existing, not repaired here): `tests/qualification/compat_x/test_compat_x_rp4_pin_negatives.py`, 4 failed (`test_the_pinned_exclusions_are_satisfied_by_the_inventory` and the three RP5 exclusion pins, each on `_pinned() <= _inventory()`). Pinned wire-exclusion ids in `uaep_step_bridge.py` and `tool_loop.py` are absent from the inventory. Both source files changed in the FRZ-DEBT-03 removals (`088c969ddf`, `8d5b8a6c83`, 2026-12-25) after the last COMPAT-X re-pin (`67d5041eea`); line-moved ids are the likely cause, not verified further. `ci full` does not run `tests/qualification/compat_x` (DF-198). It bears on no DEBT or REL verdict; the owner of the COMPAT rows should judge it.

## 6. Residual re-read for FRZ-REL-03 and FRZ-REL-05 (independent review of section E, `AFS_W7_05_9D91C812_NONRUN_EVIDENCE.md`)

- `git diff --stat 9d91c812 ef79ae447d` over the section E code paths (history continuity contract, composition and adapters, external operation seams, `tests/qualification/prod_q`) shows only two `prod_q` test files (3 lines). The section E code statements for `EDER-D-0364`, `-0296` and `-0344` still hold.
- The three rows are `EXCEPTION_ACCEPTED` at `524805e7c0`. The section E observation on `EDER-D-0296` (older W7-17 text says a ruling is outstanding; `OD-AF-47` ruling 6 accepts it) is already recorded as DF-134.
- No residual changes a REL verdict.

## 7. Counters

| Family | PASS | PASS (A) | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
| --- | --- | --- | --- | --- | --- | --- |
| DEBT (6) | 4 | 0 | 1 | 0 | 0 | 1 (P: DEBT-04) |
| REL (11) | 5 | 6 | 0 | 0 | 0 | 0 |
| Total (17) | 9 | 6 | 1 | 0 | 0 | 1 |

## 8. Owed by the Operator

Nothing for these 17 rows. The one open row (DEBT-04) closes with a record change inside the campaign; `EDER-D-0569` and DEBT-04 are to be re-ruled after that change. Row statuses, B6 acceptance and ENTRY / CLOSED stay with the Operator and are not claimed here.
