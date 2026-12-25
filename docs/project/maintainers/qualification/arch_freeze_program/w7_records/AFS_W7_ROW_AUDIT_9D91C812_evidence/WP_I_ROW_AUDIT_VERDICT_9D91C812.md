# AFS-W7-05-P79 - independent row audit WP-I (families DEBT and REL) at the M3 candidate 9d91c8120c

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

## 1. Header

- Package WP-I; families DEBT (FRZ-DEBT-01..06) and REL (FRZ-REL-01..11); owning tasks AFS-W7-10 and AFS-W7-17; item AFS-W7-05-P79.
- Audited SHA (`NEW`): `9d91c8120c83b6de36e1d7f164f78e351ee97002`. Delta base (`OLD`): `026479a835588a281517cf302e390e6770b725bc`.
- Documents and debt register read at `development` `1b75241d537db26073154cef4e86d534bcd75bc6`.
- Run index: branch `afs-w7-05-p70-run-index` at `2767e7304731afb86bbdded982fa1ef046fc3fde` (`AFS_W7_05_9D91C812_RUN_INDEX.md`). Non-run record: branch `afs-w7-05-p71-nonrun-evidence` at `5eb703010a6962aecfd39922f7a37d9c232d8937`.
- M3 is not pinned. These verdicts are prepared for a pin at exactly `NEW` and become W7 row verdicts only then.
- Independence: I wrote none of the code, tests, documents or evidence audited here.
- This file changes no row status.

## 2. Counts

| Measure | Count |
|---|---|
| Rows | 17 |
| PASS | 12 |
| FAIL | 1 |
| NOT DETERMINABLE | 4 |
| Outside W7 | 0 |
| Recorded exclusions (X-1 live sub-rows, no verdict) | 6 (REL-03, -05, -08, -09, -10, -11) |

A PASS on an X-1 row covers the architecture part only.

## 3. Verdict table

Abbreviations: `AF` = `docs/project/maintainers/qualification/arch_freeze_program`; run names are those of the run index; "own" = `WP_I_targeted.xml` (section 8); "CI shard" = `gate-tests-shard` of `ci full` run 51553389970 (success at `NEW`), used only for gate-marked files without a local JUnit. Numbers in parentheses are passed test cases read from the JUnit.

| FRZ_ID | verdict | evidence at NEW | delta reading | gap class and closing action |
|---|---|---|---|---|
| FRZ-DEBT-01 (unresolved architecture blocker = 0) | PASS | Register at the documents SHA: 108 rows with impact `BLOCKS`, 71 `EXCEPTION_ACCEPTED` with an acceptance record and 37 `CLOSED`, none open. `check_enterprise_debt_register.py` exit 0; register nodes (12) in the governance-fast JUnit of run 51549282721. A4-003 (`EDER-F-0112`) is `CLOSED`. | Register rows that changed after `NEW` are INFO/LOW and none has impact `BLOCKS`. | none. The verdict does not depend on the open OD-AF-56 effect question. See section 9 on DF-140. |
| FRZ-DEBT-02 (unresolved transitional authority = 0) | NOT DETERMINABLE | `OD-AF-35` O9 rules "EXCLUDED X-1" with the limitation "excluded, not passed ... not mechanically gated at M3'''" (`AF/operator_decisions/OD-AF-35-...-2026-12-20.md:54,60`). That pin is `aabbddf4`. The specification X-1 row does not list the row, and no later ruling read carries the exclusion to a later pin. NT-DEBT-02-1 is not implemented. Partial support only: dependency ownership `tests/unit/test_dependency_governance.py` (6, own); PDC-D8-R017 is now one definition plus a re-export (`intergrax/applications/contracts/application_artifacts.py`). | No change that implements NT-DEBT-02-1 was found. | O: Does the `OD-AF-35` O9 X-1 exclusion of FRZ-DEBT-02 apply to a freeze at `9d91c8120c`, or must NT-DEBT-02-1 and the transitional-authority closure be delivered first? |
| FRZ-DEBT-03 (temporary compatibility seam = 0) | FAIL | `scripts/maintenance/check_compatibility_seam_inventory.py`: 169 inventoried seams, all owner `T-IGX-051-H`; 156 are `integrations/providers/**/bundle.py::create_*` "Compatibility shim" functions. `OD-AF-35` O4 ratifies about 13 (the 13 other entries). `test_rw_debt03_compatibility_seam_inventory.py` (4, own) proves only that no seam is outside the inventory. | Gate file and inventory unchanged `OLD`..`NEW`. | MEDIUM, section 4. |
| FRZ-DEBT-04 (PARTIAL inside frozen scope = 0) | NOT DETERMINABLE | `OD-AF-47` ruling 1 takes 15 partial PDC items out of scope; per-entry records cover D7-R008 and D8-R010. `PDC-D6-R024` (blocker YES) is still `PARTIAL` (`PDC_DOMAIN_REQUIREMENTS_MATRIX.md:146`) and is not among the 15; `EX-D6-05` leaves it open. Its stated gap (no product caller) is closed in code (`intergrax/applications/_shared/security_assembly_resolver.py:351-377`, called at `harness_host_runtime.py:390,783`); sup_08 (`test_rw_supply_host_strict_security_composition.py:57`, 7, run g_apps) and sup_09 (`test_rw_supply_strict_validator_refuses_weak.py:47`, 5, own) pass. `eder_freeze_counters.py --check`: PARTIAL 1 (`EDER-D-0569`, closes on the B6 re-execution at the pin). | Supports closure of the D6-R024 remainder. | P: record the disposition of `PDC-D6-R024` and `EX-D6-05` from the evidence above and close `EDER-D-0569` with the pin, then rerun the counter. |
| FRZ-DEBT-05 (DEFERRED inside frozen scope = 0) | NOT DETERMINABLE | Register: no `DEFERRED` row. Per-entry records for D7-R006..R008, D8-R010 (`AF/w7_records/AFS_W7_D2_02_R14_PER_ENTRY_SCOPE_RECORD.md`); batch of eight under `OD-AF-35` O5. Of the 10 exceptions read NOT-REPAIRED at `OLD`, 8 are covered by `OD-AF-47` ruling 4 or `OD-AF-48`; EX-L-03 is repaired and passes at `NEW` (`test_afs_w7_10_idempotency_claim.py:41,56,74`, 3, own). EX-D4-04 is repaired in code but `OD-AF-47` ruling 4 requires independent confirmation by tests at M3, and `tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py` (marked unit, not gate) has no run at `NEW`. The exception confirmation record is for `OLD` and states it is to be repeated at the new M3. | Tenant repair `88d3b89810`, `012401bcf7`, `163e2082c8`; queue repair `1ebfa861df`. | E: run `test_afs_w7_10_sandbox_run_tenant.py` at `NEW` and repeat the 37-exception confirmation reading at `NEW`. |
| FRZ-DEBT-06 (every N/A or outside-scope item evidence-backed) | PASS | 195 `SUPERSEDED`/`WITHDRAWN` rows: each has a basis statement and at least one existing evidence path; all 67 `superseded_by` targets exist; 6 rows read in full. The eight O5 entries have their evidence list (`AF/w7_records/AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md`). | Register `N/A` count unchanged by the documents commits. | none. LOW observation: 175 of 273 `path@sha` citations name a record file that does not exist at that sha (added by the citing change); 85 rows cite a document that does not mention their id (mainly `OPERATOR_DELEGATED_RULINGS_2026-12-15.md`, counts only), so the basis is only in the row itself. |
| FRZ-REL-01 (timeout ownership explicit) | NOT DETERMINABLE | Passing: LLM enforced timeout (65, llmad_0); deadline authority (50 across `deadline_authority` files) and narrow child deadline (7, x_unit_runtime); `test_d3_f03` timeout admission (4, pdcx_4); hook guard timeout (3, rt); MCP (179, mcp_server_x); R-P7-04 carried as a stated limitation in the checklist. Not run anywhere at `NEW`: `tests/unit/runtime/nexus/tools/test_tool_life_x_batch_a_deadline_hierarchy.py` (marked unit only; nodes at :161, :177, :197, :215, :245), which holds the tool deadline hierarchy the checklist cell calls certified. | `tools/invoker.py` delta adds only the run tenant id; no timeout change. | E: run `test_tool_life_x_batch_a_deadline_hierarchy.py` at `NEW`. |
| FRZ-REL-02 (retry ownership explicit) | PASS | Owner record `AF/w7_records/AFS_W7_D2_01_OWNER_FIELDS_R10_REL01_RECORD.md` section 2, checked: `provider_retry_budget.py:8` and `local_provider_retry_budget.py:11,75` derive from `contracts/retry_budget.py`; no `intergrax/` import of `step_retry_budget`. `test_r1_step_retry_budget_does_not_mint_attempt` (`test_npsc5e_r1_execution_retry_attempt_semantics.py:222`, gate, CI shard runtime). Three scopes are listed, not merged; this audit accepts the owner record. | `contracts/retry_budget.py` and `runtime/reliability` unchanged. | none. Note: a further `RetryBudget` at `intergrax/fastapi_core/execution/governance/contracts.py:41` is not named in the record; it falls under the accepted `EDER-F-0143` (dormant/duplicate retry budgets). |
| FRZ-REL-03 (idempotency ownership explicit) | PASS | prod_q IG-F01 (1, prod_q_1) and S2b (1, prod_q_0); `test_nt_prd_08_2_*` (`test_rw_gates_production_only_bypass.py:194,218,236`, 4, own); queue claim `test_afs_w7_10_idempotency_claim.py` (3) and `test_afs_w7_05_equal_owner_claim.py` (34, own); ledger (52, x_unit_queueing); sqlite idempotency (1, x_integration_runtime). Residuals `EDER-D-0364` and `-0344` accepted by `OD-AF-40`, `-0296` by the delegated ruling and `OD-AF-47` ruling 6. | Queue repair `500d5c24fd`..`5508b7b932` (one key, one task; offset commit after recorded outcome; rejected publish fails; peer claim kept), covered by the own run. | none. Accepted limitations stay: HTTP re-entry not proven, exactly-once not claimed, OD-D03-A-02..10 not ratified, history-evidence inventory not implemented. X-1 excluded: live provider duplicate submission (checklist:84). |
| FRZ-REL-04 (cancellation propagates) | PASS | `test_d3_r011_cancel_outcome.py:62` (23, pdcx_1); XD-05 drain (2) and host background (4, pdcx_0); harness root cancellation (6, x_unit_runtime); MCP cancellation nodes (mcp_server_x); `test_mcp_scenario_07_client_cancellation` (gate, CI shard rest). | No production change to cancellation paths; sandbox delta is the tenant guard. | none. `PDC-D7-R020` maps to the row without a node of its own (matrix: reused certification, not blocker). |
| FRZ-REL-05 (external operation termination explicit) | PASS | `external_operation_seams.py:20,26` `supports_native_cancel=False`, :28 region remote termination stated; `test_d3_r011_cancel_outcome.py:62` declared capability equals observed outcome; unresolved intent blocks re-dispatch (prod_q IG-F01, prod_q_1); d6 amendment (16, pdcx_1). Residuals as REL-03. | Listed continuity, composition and execution-contract paths unchanged. | none. X-1 excluded: termination of live external operations (checklist:85). |
| FRZ-REL-06 (provider failure typed) | PASS | `test_d3_r006` (12, pdcx_4); `test_d3_f13` (3, pdcx_2); D3 F01 (38 nodes), F02 (52), F08 (4): first-run reds came from missing extras and pass in depfix_2 / p86_d3f02. | `llm_adapters` unchanged. | none. Note: 14 Gemini stream-guard nodes of F01 were skipped in pdcx_2 and not rerun with extras. |
| FRZ-REL-07 (no hidden infinite retry/fallback) | PASS | NT-REL-07 `test_nt_rel_red_first_probes.py:109` and the other probes (5, own); `test_fc2_sandbox_composition_fail_closed.py` (7, own); OTLP composition (gate, CI shard applications); D3 F08 (4, depfix_2); D3 R004 bounded failover (11, pdcx_3); `EDER-F-0144`, `-0145` `CLOSED_VERIFIED`; duplicate budgets `-0143` accepted. | Queue redelivery changes pass the own run. | none. |
| FRZ-REL-08 (bounded concurrency and admission) | PASS | `test_fc2_capacity_fail_closed.py:94-179` (7, own); queue worker fail closed (gate, CI shard applications); dependency admission in the tool invoker (19, run 51553970662 ebh7 artifact); enterprise resilience W2-C (7, llmad_1). | `runtime/capacity`, `runtime/governance` unchanged. | none. X-1 excluded: distributed admission capacity on live multi-instance infrastructure (checklist:86). |
| FRZ-REL-09 (queue, backpressure, overload) | PASS | NT-REL-09 probes `:16,:61` (own); Kafka offset commit (100), producer delivery (15), transient poll (12) (own). | Queue repair is in this row; covered. | none. X-1 excluded: live broker behaviour under load (checklist:87); Kafka/RabbitMQ integration reds are KR-53/KR-54 (services absent). |
| FRZ-REL-10 (saturation deterministic) | PASS | NT-REL-10 `test_nt_rel_red_first_probes.py:35` (own); `test_fc2_capacity_fail_closed.py:106,130,138` (own); tool dependency admission (19, run 51553970662). | Task queue store changes add fail-closed raises on unreadable records. | none. X-1 excluded: saturation of live backends (checklist:88). |
| FRZ-REL-11 (throttling cannot unbound retry or bypass) | PASS | NT-REL-07 `:109` (own); D3 R004 (11, pdcx_3); D3 F08 (depfix_2); `test_d3_r006` (12, pdcx_4). | `llm_adapters` unchanged. | none. X-1 excluded: throttling responses of live providers (checklist:89). |

Run index notes that apply: llmad_0, mcp_server_x_1 and prod_q_1 ended on a tree with modified files under `platform_proofs/scenarios/ai_incident_investigation/output/`; no test module relied on here reads that folder, so their results are carried over. The two `s5_27` red nodes without a register row are not relied on.

## 4. FAIL rows

### FRZ-DEBT-03 - MEDIUM

- Cause key: `DEBT03-UNRATIFIED-BUNDLE-SHIMS`.
- Reproduction at `NEW`: `uv run python scripts/maintenance/check_compatibility_seam_inventory.py` prints `inventoried seams: 169`; 156 keys of `SEAM_INVENTORY` are `bundle.py::create_*` shims.
- The criterion is "temporary compatibility seam in frozen scope = 0". The 156 entries are listed as temporary debt, are neither removed nor ratified as permanent, and the `EDER-D-0005` decision (`AF/eder_triage/EDER_PRE_G2_OPERATOR_DECISIONS_Q1_Q4_AFS_W2_03_P26.md`, Q1) accepts no removal while not declaring DEBT-03 met.
- Known-red row: none (the gate is green; it checks ownership, not zero).
- Closing action: an Operator ratification of the 156 as permanent surfaces (as O4 did for 13), or their removal.

## 5. Operator questions

- FRZ-DEBT-02: Does the `OD-AF-35` O9 X-1 exclusion of FRZ-DEBT-02 apply to a freeze at `9d91c8120c`, or must NT-DEBT-02-1 and the transitional-authority closure be delivered first?
- Already put to the Operator and unanswered (DF-176): the effect of the `OD-AF-56` exceptions. No verdict here depends on the answer (the seven rows are INFO or LOW and none has impact `BLOCKS`); family requirement N7 does.

## 6. Document edits owed and unsupported claims

1. `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, checklist and matrix entries of FRZ-DEBT-02: add, once section 5 is answered, "OD-AF-35 O9: excluded X-1, limitation: NT-DEBT-02-1 not implemented" or the delivery reference.
2. Same file, rows FRZ-REL-06..11 (lines 240-245): the text "run at final M3: OPEN - E" is superseded by the runs of section 3; add the dated state at the pinned M3.
3. Same file, row FRZ-REL-01 (line 235): "canonical tool timeout/deadline hierarchy certified" has no run at `NEW` until the batch A file is run.
4. Same file, row FRZ-REL-02 (line 236), or `AFS_W7_D2_01_...`: name the `RetryBudget` at `intergrax/fastapi_core/execution/governance/contracts.py:41`.
5. The W7-17 non-run record, sections 0 and 5, predates `OD-AF-47` ruling 6 which accepts `EDER-D-0296` (DF-134).

Section E of the non-run evidence record, reviewed independently: the listed continuity, composition, provider-invocation, execution-contract, `llm_adapters`, prod_q and middleware paths have an empty diff `OLD`..`NEW`; the cancellation capability values and the three `nt_prd_08_2` tests match. It does not examine `intergrax/queueing/` or the governed contractor `fastapi_router.py`; both were read for this audit.

## 7. Family requirements (closure condition N7, frozen debt register)

| Requirement | State | Evidence |
|---|---|---|
| Register frozen: PARTIAL = 0 | Not met | counter at the documents SHA: PARTIAL 1 (`EDER-D-0569`); exit 1; 1073 rows, ACCEPTED-RESIDUAL 620, FIXED 257, N/A-EVIDENCED 195, UNDISPOSED 1 (`D-0569`) |
| DEFERRED disposed | Met in the register | no `DEFERRED` row; PDC deferrals see FRZ-DEBT-05 |
| Every N/A evidenced | Met, with the LOW observation of FRZ-DEBT-06 | 195 rows |
| Residual qualification accepted | Not determinable | the effect of the `OD-AF-56` exceptions (seven rows and DF-040) is an open Operator question (DF-176) |

## 8. Own runs

Targeted re-run at `NEW`, one pytest process, 12 test files:

`uv run --extra dev-ci --extra dev-unit-cert pytest tests/unit/queueing/test_afs_w7_05_equal_owner_claim.py tests/unit/queueing/test_afs_w7_10_idempotency_claim.py tests/unit/queueing/test_afs_w7_05_kafka_offset_commit.py tests/unit/queueing/test_afs_w7_05_kafka_producer_delivery.py tests/unit/queueing/test_confluent_kafka_consumer_transient_poll.py tests/unit/architecture/test_nt_rel_red_first_probes.py tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py tests/unit/architecture/test_rw_debt03_compatibility_seam_inventory.py tests/unit/architecture/test_rw_gates_production_only_bypass.py tests/unit/applications/test_rw_supply_strict_validator_refuses_weak.py tests/unit/applications/test_fc2_sandbox_composition_fail_closed.py tests/unit/test_dependency_governance.py -q -rs -p no:randomly`

- Exit 0; `207 passed in 79.43s`.
- `WP_I_targeted.xml` (hostname replaced by `redacted`), sha256 `75739bc545d4db3693be7eeaf9f6e08097c76e186d59fdfafe8657750027dc4d`.
- `WP_I_targeted.log` (local path line removed), sha256 `c01b6a7267b2ad1b94a9717a50601808f27f61b283578b6149b153282a2a7c6a`.

Scripts, no tests:

| Command (`uv run python ...`) | Tree | Exit | Result line |
|---|---|---|---|
| `scripts/maintenance/check_compatibility_seam_inventory.py` | `NEW` | 0 | `compatibility seams: OK`, `inventoried seams: 169` |
| `scripts/gates/check_pdc_partial_inventory.py` | `NEW` | 0 | no error line (does not judge `PDC-D6-R024`) |
| `scripts/governance/check_enterprise_debt_register.py` | `NEW` | 0 | `OK: enterprise debt register check` |
| `scripts/qualification/eder_freeze_counters.py --check` | register of the documents SHA | 1 | `freeze_ready=false`, PARTIAL 1 |

## 9. Not checked

- No live-environment property (X-1).
- CI shard results are relied on by shard success, not by test case name (marked "CI shard" in section 3).
- DF-140 (stale source-freeze pins, class BLOCKER, owner AFS-G2-01) is a deferred finding about evidence pins, not a row of the debt register; its remaining coverage was not verified here.
- The 195 `N/A` rows were checked mechanically; 6 were read in full.
- Whether the earlier delegated acceptance records took effect by an Operator merge was not traced.
- `OD-PDC-SCOPE-04/05` amendment question of the per-entry record (marked open there) is not decided here.

## Leg 2 (2026-12-24): rows re-rated on the addendum 3 evidence

Item AFS-W7-05-P97. Evidence: branch `afs-w7-05-p88-class-e-runs-2` at `8e934240c32155b0d6c51f8788e1157950b4aa57`, `AFS_W7_05_9D91C812_RUN_INDEX_ADDENDUM_3.md`, runs E and F. Read in the preserved originals, whose digests match addendum section 8: `p88_unit_tools.xml` (`25ec3b414762...`, 11 tests, 0 failures, 0 errors, 0 skipped) and `p88_unit_runtime_deadline.xml` (`4740434c7264...`, 9 tests, 0 failures, 0 errors, 0 skipped). Tree: fresh linked worktree at the candidate, clean before and after (addendum section 2); no `-m` expression, nothing deselected. Limit: one local Windows run per file, no Linux run; neither row asks for more. No test was run in this leg. Only these two rows are re-rated.

| row | leg 1 verdict | leg 2 verdict | evidence file and node | reason |
|---|---|---|---|---|
| FRZ-REL-01 | NOT DETERMINABLE (E) | PASS | `p88_unit_runtime_deadline.xml`: all 9 nodes of `test_tool_life_x_batch_a_deadline_hierarchy.py` passed, among them `test_parent_expired_before_tool_invocation`, `test_parent_budget_shorter_than_tool_timeout`, `test_tool_timeout_shorter_than_parent_budget`, `test_retry_backoff_bounded_by_remaining_parent_budget`, `test_queue_wait_bounded_by_remaining_parent_budget`, `test_queue_wait_then_physical_timeout_uses_remaining_not_contract` | The tests read at the candidate assert the hierarchy: an expired parent does not execute, the shorter of parent budget and tool timeout wins, backoff and queue wait stay inside the parent budget. With the leg 1 evidence the closing action is met. R-P7-04 stays a stated limitation. Document edit 3 of section 6 is no longer owed. |
| FRZ-DEBT-05 | NOT DETERMINABLE (E) | NOT DETERMINABLE (E) | Run part met: `p88_unit_tools.xml`, 11 of 11, including `test_run_of_another_tenant_is_refused_the_session`, `test_every_sandbox_operation_fails_closed` (5), `test_codecraft_writes_only_into_a_session_of_the_run_tenant` (3). Reading part (below): 6 exceptions have a cited test with no run at the candidate | `OD-AF-47` ruling 4 closes a repaired exception only after independent confirmation by tests at M3. |

### Exception confirmation reading at the candidate (FRZ-DEBT-05)

Basis: `AFS_W7_10_EXCEPTION_CONFIRMATION_M3.md` (reading at `OLD`), repeated against test results at `NEW` (run index JUnit, addendum 3, the leg 1 own run; gate-marked files without a local JUnit rest on the successful `ci full` shard of run 51553389970). Of the cited production paths compared, only `harness_host_runtime.py` changed `OLD`..`NEW` (two added lines).

| Reading at `NEW` | Count | Exceptions |
|---|---|---|
| Confirmed repaired by tests at `NEW` | 23 | EX-L-01, L-02, L-03, L-05, L-07, L-08, L-11, L-13, D1-01, D1-02, D1-04, D2-01, D2-05, D2-07, D3-01, D3-03, D3-04, D4-04, D5-05, D6-02, D6-05, D8-03, G-06 |
| Not confirmable: a cited test has no run at `NEW` (not gate-marked, so no gate shard runs it) | 6 | EX-L-06, L-09, D1-07, D2-06, D7-03, D8-04 |
| Not repaired, out of scope with return conditions (`OD-AF-47` ruling 4, `OD-AF-48`) | 8 | EX-L-10, D2-02, D4-01, D4-05, D6-01, D6-03, D7-01, D8-01 |

Notes on the confirmed group:

- EX-L-03: `test_afs_w7_10_idempotency_claim.py` (3, leg 1 own run).
- EX-D4-04: the sandbox run tenant file above, `test_afs_w7_10_orchestration_sandbox_tenant.py` (5) and `test_afs_w7_10_session_manager_key.py` (3, addendum 3 run B), `test_afs_w7_10_lab_sandbox_tenant.py` (CI shard). These tests show that a session is refused to a run of another tenant; they do not show a tenant refusal at the host execution port.
- EX-L-13: confirmed on the gate file `test_rw_gates_trace_bridge_schema.py` (CI shard); the second cited node in `test_scenario_runtime_baseline.py` has no run at `NEW` in the JUnit read.
- EX-G-06: independent B6 audit PASS at `NEW` (`AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md`).

Closing action (E): run the seven files below at `9d91c8120c` with JUnit, then confirm these six exceptions. EX-D1-07 has one further cited file that did pass (`test_d1_repair_durable_projection_inputs.py`, 2).

| Exception | File |
|---|---|
| EX-L-06 | `tests/unit/queueing/test_rw_recovery_no_double_execution.py` |
| EX-L-09 | `tests/unit/agent_distribution/test_rw_tenant_install_cas.py` |
| EX-D1-07 | `tests/unit/applications/test_rw_recovery_durable_cas_projection.py` |
| EX-D2-06 | `tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py` |
| EX-D7-03 | `tests/unit/queueing/test_rw_recovery_producer_identity.py`, `tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py` |
| EX-D8-04 | `tests/unit/runtime/nexus/test_rw_tenant_artifact_read_binding.py` |

Leg 1 asked for this reading but did not name these files; the reading identifies them.

Package counts after leg 2: 17 rows; PASS 13, FAIL 1 (FRZ-DEBT-03), NOT DETERMINABLE 3 (FRZ-DEBT-02, FRZ-DEBT-04, FRZ-DEBT-05); recorded X-1 exclusions 6; no row status changed.

## Leg 3 (2026-12-24): FRZ-DEBT-05 re-rated on run-index addendum 4

Item AFS-W7-05-P105. Only FRZ-DEBT-05 is re-rated. Record read at branch `afs-w7-05-p103-debt05-runs`, commit `6a1680dcf51d214c4b4b4ea50157754f443df2a7`, `AFS_W7_05_9D91C812_RUN_INDEX_ADDENDUM_4.md`; JUnit read in the preserved originals, whose digests match its section 7. No test was run in this leg.

| row | previous verdict | new verdict | record and place read | reason |
|---|---|---|---|---|
| FRZ-DEBT-05 | NOT DETERMINABLE (E) | NOT DETERMINABLE (E) | addendum 4 sections 2 to 5; `p103_unit_queueing.xml` (14), `p103_unit_agent_distribution.xml` (4), `p103_unit_applications.xml` (13), `p103_unit_runtime.xml` (6); `PDC_EXCEPTION_REGISTER.md` section "Facts at M3" | The leg 2 closing action is met. Three other repaired exceptions still cite tests that have no run at the candidate and are not gate-marked. |

**The six exceptions of leg 2 are confirmed.** 37 of 37 nodes passed, with no failure, error or skip, in a fresh linked worktree at the candidate, clean before and after. The per-file node counts equal those of the exception confirmation record, and the assertions read at the candidate match the repairs: EX-L-06 (a timed-out stop does not allow a second consumer), EX-L-09 (install into an occupied slot refused; the tenant refusal passed earlier), EX-D1-07 (lifecycle and bindings compared), EX-D2-06 (unscoped memory refused on fail-closed hosts), EX-D7-03 (every production enqueue site classified, identity passed or fail closed), EX-D8-04 (a read by another run refused). Limit: one local Windows run per file.

**Correction of the leg 2 reading.** Leg 2 compared results with the tests cited in `AFS_W7_10_EXCEPTION_CONFIRMATION_M3.md` and did not compare them with the tests the exception register cites per exception in "Facts at M3". That comparison was made now, for every cited test, against the run index JUnit (`.tmp/proof/w7-05-p70`), addendum 3, addendum 4 and the leg 1 own run. Three exceptions counted as confirmed in leg 2 are not fully confirmed:

| Exception | Repair without a test result at `NEW` | Cited tests with no run | What did pass |
|---|---|---|---|
| EX-L-03 | renewal of the queue row lease while the handler runs | `tests/unit/queueing/worker/test_ecs_s5_42_p36_wake_row_lease_renewal.py` (3 cited nodes), `tests/unit/queueing/test_document_store_worker_loop_resilience.py` (long handler node) | compare-and-set recovery, live lease left alone, ledger claim renewal, idempotency claim |
| EX-D4-04 | a strict host opens the sandbox session under its composed tenant | `tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py` (`test_ten_01a` to `01d`) | the lab application path, refusal of a run of another tenant |
| EX-D1-02 | both strict launchers require composed trust admission | `tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py` (3 cited nodes) | revocation recheck at service level |

Reading at `NEW` after this leg: 26 confirmed repaired, 3 not confirmable (EX-L-03, EX-D1-02, EX-D4-04), 8 not repaired and out of scope with return conditions; 37 in total. The other cited tests of the repaired exceptions that have no local JUnit are gate-marked and rest on the successful `ci full` shards, as before. `OD-AF-47` ruling 4 closes a repaired exception only after independent confirmation by tests at M3, so the row is not met for these three.

Closing action (E): run at `9d91c8120c`, with JUnit, the four files of the table above; if the cited nodes pass, the three exceptions are confirmed. No other repaired exception has a cited test without a result or a gate shard.

Package counts after leg 3: 17 rows; PASS 13, FAIL 1 (FRZ-DEBT-03), NOT DETERMINABLE 3 (FRZ-DEBT-02, FRZ-DEBT-04, FRZ-DEBT-05); recorded X-1 exclusions 6; no row status changed.
