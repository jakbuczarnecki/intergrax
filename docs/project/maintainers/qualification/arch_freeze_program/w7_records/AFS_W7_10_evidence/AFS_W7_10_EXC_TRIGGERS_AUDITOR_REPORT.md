> Note (AFS-W7-10, 2026-12-21): this is the independent auditor's report on whether the reopen or closing triggers of the FRZ-DEBT-05 exceptions occurred at M3, published unchanged except for the removed local checkout path. It is an auditor report, not test or run proof; the facts used in the register are re-checked there against code and tests. Where the register's corrected fact or test cell differs from this report, the register wins; the test cells were re-searched in AFS-W7-10 round 3 (see `AFS_W7_10_TEST_CELL_M3_RESULTS.md`).

# FRZ-DEBT-05 audit: have the reopen/closing triggers of the accepted exceptions occurred?

- **Pin:** `git rev-parse HEAD` = `026479a835588a281517cf302e390e6770b725bc`, as required. I changed nothing and ran no tests. "Repaired" below means the code and its test file exist at this commit. It is not a test result of mine.
- **Scope:** the register has 61 entries. I skipped EX-D7-02 and EX-D8-02 as told, so 59 are judged.
- **Result:** 37 FIRED, 20 NOT FIRED, 2 AMBIGUOUS. Operator rulings also settle many of these; the table marks them.
- **Main finding:** most fired entries were repaired by tickets T-IGX-051-A..F and -N. The exception register and the residual file still carry the pre-repair reasons.

**Path root:** the repository root at the pin (local checkout path removed).

| Short name | File |
|---|---|
| EXC | `docs/project/maintainers/qualification/platform_domain_completeness/PDC_EXCEPTION_REGISTER.md` |
| RES | `docs/project/maintainers/qualification/PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md` |
| MEP | `docs/project/maintainers/qualification/arch_freeze_program/MEP-AF2_v2.1.md` |
| REC | `docs/project/maintainers/qualification/AFS_W3_11_RECOVERY_RECORD.md` |
| ODR | `docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` |
| KNOWN_RED | `docs/project/maintainers/qualification/arch_freeze_program/KNOWN_RED_REGISTER.md` |
| OD-AF-nn | `docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/` |
| S/ | `intergrax/applications/_shared/` |

DS-EXC is the Operator decision at ODR:36, with its per-item lists at MEP:300-309.

## 1. Lead entries

**EX-L-10: FIRED**
- **Trigger (EXC:62):** "A host composition enabling recurrence is commissioned (F-D7-05)".
- **Commissioned:** `governance/tickets/T-IGX-180-A.md:8-14` says "Wire ... `recurrence.py` into the canonical host composition", closing the gap "(F-D7-05) for recurrence". This is PR #983, commit b830484000.
- **Composed:** `S/harness_host_auxiliary_wiring.py:49-83` and `intergrax/runtime/long_running/wiring.py:84-136`. All 8 host factories call it.
- **Limit:** it is opt-in, and no shipped host configures rules.
- **Repaired part:** the release-retry cap, `scheduler.py:63,98,420` (default 5, process-local).
- **Still open:** no overlap guard (`docs/project/architecture/BACKGROUND_TASKS.md`), and one-shot tasks "keep their previous behaviour" (`scheduler.py:338`, G-27).
- **Conflict:** OD-AF-38 ruling 6 puts D7-R006..R008 outside the frozen scope, but the code is reachable by configuration.
- **Corrected wording:** "Recurrence is composed opt-in in the canonical host (T-IGX-180-A); no shipped host configures rules. Claim release is capped at 5 attempts per process. Still open: no overlap guard, and one-shot tasks keep their previous behaviour (G-27)."
- **Also untrue:** RES:48 ("not shipped") and the EX-D7-02 sentence "`wiring.py` has no recurrence parameter" (EXC:170). The `BACKGROUND_TASKS.md` line (about 125) "retried at every tick (no cap)" is stale too.

**EX-D8-01: FIRED, SETTLED BY AF-PKG2-D03 (ODR:390, option c) and OD-AF-28 R9**
- **Trigger (EXC:181):** "Operator decision that host composition of D8 is a PDC-X claim, then a composition ticket (store, governance port, audit recorder, sweep trigger, evidence producer)."
- **Legal host:** `applications/legal_application/host/retention_wiring.py:34-71`, `factory.py:220-253`.
- **LKW host:** `applications/local_workspace_application/host/artifact_retention.py:91-123,174`, `background_worker_factory.py:135-177`.
- **Sweep and evidence:** `intergrax/runtime/task/worker_bootstrap.py:311-333`, `intergrax/runtime/nexus/artifacts/retention.py:285-331`.
- **Missing part:** the governance port. No host passes `artifact_governance=`; `worker_bootstrap.py:267` only passes it through.
- **Corrected wording:** "The legal and local-workspace hosts compose an artifact store, an audit recorder, a retention sweep and its evidence producer. No host supplies an artifact governance port. The dispute-simulation, governed-contractor and research hosts compose no artifact store (OD-AF-28 R9)."
- **Record conflict:** ODR:391 still shows AF-PKG2-D03-A1 as "OPEN (proposed; not decided)", while OD-AF-28 R9 rules "A1 as proposed".

**EX-D6-04: AMBIGUOUS**
- **Trigger (EXC:157):** "Re-run the R017 evidence in an environment with the `mcp` extra now that MCP-SERVER-X is CLOSED (roadmap line 572); the P8 auditor decides."
- **Deciding words:** "Re-run the R017 evidence" and "the P8 auditor decides".
- **Precondition met:** MCP-SERVER-X is closed (`mcp_server_x/MCP_SERVER_X_FINAL_CLOSURE_REPORT.md`). The three MCP test files were green with the extra, 32 passed (KNOWN_RED:43,107).
- **Not found:** any record naming that run as the PDC-D6-R017 re-run, or any auditor decision. The matrix row still says BLOCKED (`PDC_DOMAIN_REQUIREMENTS_MATRIX.md:139`).
- **Corrected wording:** "Block lifted: MCP-SERVER-X is closed. The three MCP files passed with the `mcp` extra at b7b6dce70 (KR-23). The R017 re-rating by an independent auditor is not recorded."

**EX-D5-02: NOT FIRED**
- **Trigger (EXC:143):** "A ticket that routes `EvalRunner`/`NexusEvalRunner` through `execute_eval_run` and persists through `eval_evidence_export`."
- **Facts:** neither runner does this (`intergrax/eval/eval_runner.py:21-75`, `nexus_eval_runner.py:20`).
- **Reason partly untrue:** `execute_eval_run` now has production callers (`intergrax/runtime/adaptive/agent_design_search/candidate_evaluator.py:174`, `search_evaluator.py:454`, `intergrax/runtime/architecture/golden_dataset_admission.py:85`).
- **Corrected wording:** "`EvalRunner` and `NexusEvalRunner` do not use `execute_eval_run`. That function and `compare_eval_runs` are used by agent design search and golden-dataset admission. `build_eval_run_evidence_report` and `read_eval_run_evidence` have no production caller."

**EX-D7-01: FIRED; one half of the trigger is not done**
- **Trigger (EXC:169):** "Operator commissions the worker-side drain feature (a controller over `WorkerRuntime` and `DocumentStoreTaskWorker` plus re-pointing XD-05 at the product class)."
- **Built:** `intergrax/background_tasks/active_work.py:3-73`, `worker_runtime.py:83-93,133`, REC:26-27.
- **Not done:** XD-05 still uses its own `_WorkerActiveWork` (`tests/qualification/pdc_x/xd/test_xd_05_host_background.py:101-125`).
- **Corrected wording:** "The worker drain controller is delivered. The XD-05 proof still drives a test-side controller, not the product class."
- **Also untrue:** `BACKGROUND_TASKS.md:163`, "graceful worker shutdown with host drain is not implemented".

**EX-D7-03: FIRED, SETTLED BY DS-EXC ("durable producers set an identity", MEP:307)**
- **Trigger (EXC:171):** "Producers adopt `TaskRequest.identity` at the real enqueue sites (Operator decision)."
- **Facts:** `tests/unit/queueing/test_rw_recovery_producer_identity.py` pins six adopted sites and two system-tick sites with no caller identity (`artifact_retention.py:174`, `worker_bootstrap.py:333`).
- **Corrected wording:** "Six enqueue sites set `TaskRequest.identity`. Two system-tick producers have no caller identity and are listed as such in the gate."
- **EDER counterpart:** the reopen clause of EDER-D-0141 ("or it becomes reachable in production") is also met.

**EX-D4-01: FIRED**
- **Trigger (EXC:129):** "A product active-work adapter over the D7 worker runtime exists, then a runner seam plus a runner-level drain test."
- **Facts:** all three exist: `S/queue_active_work.py:36-71`; `intergrax/hosting/runner.py:198-345`, composed at `S/hosted_asgi_serving.py:373`; `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py:173,271`.
- **Corrected wording:** "The runner drains through a composed active-work controller. The flush-services seam (`flush_services_factory`) has no caller in `hosted_asgi_serving.py`."

**EX-L-06: FIRED**
- **Trigger (EXC:58):** "The worker-side drain controller is commissioned".
- **Facts:** `colocated_worker.py:77-78,145-154,168-170,179-207`; commit 3225fdb64 (REC:25).
- **Corrected wording:** "Repaired: `start()` refuses while the previous worker thread is alive. `stop()` returns False and keeps the reference when the thread does not end."

## 2. Remaining entries

### Global

| Id | Trigger | Facts | Verdict | Corrected wording |
|---|---|---|---|---|
| EX-G-01 | EXC:24 "Operator lifts the C10/C15 restriction (not delegated), then the `dist_scale_x` P4/P6 stages are reopened." | "C10/C15 kept (DP-62)" (MEP:31,99,646). OD-AF-26 R1 (line 23) narrows this entry. | NOT FIRED | Add: "Per OD-AF-26 R1: single node, single writer; a per-touchpoint fail-closed guard is not claimed." |
| EX-G-02 | EXC:25 "Operator decides to implement APP-HOST-6/7/9E under a new ADR." | OD-AF-35 O5: "post-freeze roadmap". | NOT FIRED; SETTLED BY OD-AF-35 O5 | none |
| EX-G-03 | EXC:26 "Operator decides to implement either under its own ADR." | The same O5 batch (D1-R019, D3-R020). | NOT FIRED; SETTLED BY OD-AF-35 O5 | none |
| EX-G-04 | EXC:27 "`PROD-Q` live slice per integration (Operator authorization; outside PDC-X)." | OD-AF-24 ratifies Path B and leaves live PROD-Q sub-obligations. The container run ordered by OD-AF-45 is environmental proof for tests. I found no live slice record, but did not search every integration folder. | NOT FIRED (search limited) | none |
| EX-G-05 | EXC:28 "The MCP-SERVER-X owner records the dispositions, or the Operator reopens them under PDC-X." | The 5 reds are resolved and disposed by AFS-W3-22 (KNOWN_RED:30,94), not by the named owner. | AMBIGUOUS on "MCP-SERVER-X owner"; moot in substance | "The 5 `roadmap_replay_x` nodes were resolved under AFS-W3-22 (KR-10) at 4315504b7." |
| EX-G-06 | EXC:29 "The Operator commissions a new EBH-7 L3 replay at a new pin (outside PDC-X, not delegated)." | Replay run 50340215596 at pin `4ca3faaa`: 757 passed, 0 failed, 9 skipped (`w7_records/AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md:139-141`). | FIRED | "Replayed at M3' `4ca3faaa` with PASS; it does not carry over to a later pin." |
| EX-G-07 | EXC:30 "See EX-G-01." | As EX-G-01. | NOT FIRED | none |

### Legacy (L)

| Id | Trigger | Facts | Verdict | Corrected wording |
|---|---|---|---|---|
| EX-L-01, EX-L-11 | EXC:53,63 "An owner decision on which side of the `get_steps` signature is canonical, or the scenario suite is retired" | `get_steps(self, context)` is canonical (`intergrax/agents/uaep_protocol.py:22`). Scenario agents follow it (`platform_proofs/scenarios/ai_incident_investigation/application/investigator_agent.py:223`). KR-13 is resolved. | FIRED; SETTLED BY DS-EXC | "Repaired: `get_steps(context)` is canonical, and a gate test pins it." |
| EX-L-02 | EXC:54 "A governed per-tenant object-key namespace for agent tools is commissioned" | `intergrax/tools/providers/storage/service.py:35,148-204` | FIRED; SETTLED BY OD-AF-28 R1 | "Repaired: storage tools require a tenant and bind keys under `tenants/`." |
| EX-L-03 | EXC:55 "Worker leases or heartbeats on queue rows are commissioned" | `document_store_task_queue.py:1071,1347-1400`, `lease_heartbeat.py:19` | FIRED | "Recovery uses compare-and-set and lease renewal. Over a plain `DocumentStore` the write is unconditional, and without a lease a crash and a slow writer cannot be told apart." |
| EX-L-04 | EXC:56 "A backend other than in-memory is used with the hierarchical index" | The index is off by default (`intergrax/rag/profiles/rag_profile.py:271`), and no code turns it on. | NOT FIRED; SETTLED BY DS-EXC (dormant) | "`list_collections` now exists on the chroma, qdrant, milvus, pgvector and in-memory stores. The index stays off by default; other backends are not qualified with it." |
| EX-L-05 | EXC:57 "Root cause established under the extras profile; a stale-publication defect would be a new finding" | `docs/project/maintainers/qualification/AFS_W3_12_TRUST_ISOLATION_RECORD.md`: "no stale-publication defect was observed" | FIRED | "Root causes established and repaired (test doubles; G-23). The reingest and takeover tests are recorded green under the extras profile." |
| EX-L-07 | EXC:59 "A parametrized matrix over every shipped adapter method" | `tests/unit/llm_adapters/test_rw_runtime_refusal_normalization_matrix.py` | FIRED | "Delivered for tool and stream-tool methods and Bedrock codecs. The message methods are pinned in `test_d3_f02_refusal_paths.py`." |
| EX-L-08 | EXC:60 "Stream-open resilience is commissioned, or the D3 claim is corrected in the register" | `intergrax/llm_adapters/base/base_llm_adapter.py:502` | FIRED | "Repaired: the stream open and its first event run inside the guarded attempt." |
| EX-L-09 | EXC:61 "The TENANT-X campaign requires a tenant for every host; an owner decision on install-over-occupied" | `S/evaluation_assembly_resolver.py:51`; `intergrax/agent_distribution/admin_service.py:754,986,1205` | FIRED (tenant part: fail-closed hosts only) | "Fail-closed hosts refuse an online registry without a tenant. Installing over an occupied slot is refused. Lab hosts may stay without a tenant." |
| EX-L-12 | EXC:64 "EX-L-14" | See EX-L-14. | NOT FIRED | none |
| EX-L-13 | EXC:65 "An owner is named and the root cause established" | Owner T-AF2-RW-GATES (KR-14, FIXED); `intergrax/runtime/events/trace_bridge.py:290` | FIRED | "Repaired: a diagnostic that no rule classifies is no longer treated as a step start." |
| EX-L-14 | EXC:66 "The C10/C15 restriction is lifted (not delegated) and a Neo4j run is available" | The restriction is kept. I did not re-verify the cited code behaviour. | NOT FIRED; SETTLED BY DS-EXC (accepted, scoped) | none established |

### D1 to D3

| Id | Trigger | Facts | Verdict | Corrected wording |
|---|---|---|---|---|
| EX-D1-01 | EXC:76 ticket for the attestation-bearing install request and "the production composition that supplies the verifier, with a forged-ref negative test" | `S/production_agent_capability_runtime.py:374-380`; `test_rw_supply_attestation_and_revocation.py` | FIRED | "The production composition supplies and enforces the verifier. A stored record without attestation material is not refused for that at activation (RES-AB-5)." |
| EX-D1-02 | EXC:77 (abridged) wiring ticket that injects the revocation source and coordinator, and passes `assert_revision_trust_admissible` to both launchers | `S/production_agent_capability_runtime.py:374-376`; `S/strict_production_serving_launcher.py:393-412`; `S/deploy_activate_pipeline.py:112-150` | FIRED | "Both launchers require composed trust admission. In strict serving the operator supplies the revocation state; the lab composition's is empty and is refused at strict startup." |
| EX-D1-03 | EXC:78 "A revocation-feed subscriber or documented operator procedure that invokes the now-authorized entry point." | Closed-world gate `scripts/gates/not_composed_declarations.py`: no caller. Docs have only a one-line flow (`docs/project/architecture/AGENT_DISTRIBUTION.md:2631`). | NOT FIRED | none; but MEP:308 accepts it "with an operator procedure", and I found none |
| EX-D1-04 | EXC:79 "Operator decision on the no-target rule." | `admin_service.py:1776-1786,1839-1850` | FIRED; SETTLED BY DS-EXC / Q-AB-04 | "A revoked serving revision with no trusted target is stopped." |
| EX-D1-05 | EXC:80 "Host composition that routes the retire facade to the registry, with a test ..." | The gate declares `mark_retired` not composed. | NOT FIRED | none |
| EX-D1-06 | EXC:82 "A host wiring of the skill lifecycle verbs." | The gate declares them not composed. | NOT FIRED | none |
| EX-D1-07 | EXC:81 "A decision to restore full comparison of the durable inputs, with a different-slug refusal test." | `S/durable_registry_projection_input_store.py:32-44,104-114` | FIRED | "Repaired: lifecycle fields and the full manifest are compared as they are." |
| EX-D2-01 | EXC:95 "Operator decision on the trust-class model ...; then a ticket" | `intergrax/context/formatter.py:54`: `system` only for `HOST_AUTHORITY_SOURCES`, else `user` | FIRED; SETTLED BY DS-EXC | "Untrusted fragments reach the model as `user`. History already stored as `system` is replayed unchanged." |
| EX-D2-02 | EXC:96 "Operator decision on classification source and default; then a feature ticket." | Default is RESTRICTED (`intergrax/context/contracts.py:293`); producers set INTERNAL. | FIRED for the default; SETTLED BY DS-EXC | "The default is the most restrictive class, and the main producers set a class. No content classifier or redaction exists." |
| EX-D2-03 | EXC:97 "The Operator accepts the composition as a feature ..." | OD-AF-29 R21f and EDER-D-0118/0120 keep the exception. | NOT FIRED; SETTLED BY OD-AF-29 R21f | none |
| EX-D2-04 | EXC:98 "Operator picks bind or reclassify; then a feature or a matrix revision." | `intergrax/runtime/context/citation_chain.py:10-22` has no consumer. Manifest entry: `contract_manifest.json:8`. | NOT FIRED; SETTLED BY DS-EXC (outside frozen scope) | none |
| EX-D2-05 | EXC:99 (abridged) "The Operator wants ledger fidelity ...; then a planner ticket with the same cost function." | `intergrax/context/planner.py:152` | FIRED | "Repaired: history cost includes the tool-call payload." |
| EX-D2-06 | EXC:100 (Operator decision on unscoped memory under a strict profile; exact text not re-read) | `S/memory_provider_admission.py:147` | FIRED; SETTLED BY DS-EXC | "Fail-closed hosts refuse unscoped memory composition." |
| EX-D2-07 | EXC:101 (Operator decision on orphan tool messages; exact text not re-read) | `tests/unit/llm/test_rw_trust_orphan_tool_call_id_strict.py` | FIRED; SETTLED BY DS-EXC | "An unmatched `tool_call_id` is refused." |
| EX-D3-01 | EXC:112 "An Operator decision to build per-provider timeout forwarding ... or to remove `timeout_sec`" | `intergrax/llm_adapters/base/base_llm_adapter.py:83,565`; `providers/_per_call_client.py` | FIRED; SETTLED BY Q-RUN-02 | "The timeout is enforced per call, and an adapter that cannot enforce it fails closed. Live-provider qualification is not claimed." |
| EX-D3-02 | EXC:113 "A production caller supplies `AgentContract.required_llm_features` / `llm_profile_source` ..." | Only the pass-through at `S/llm_resolver.py:222`; no production supplier. | NOT FIRED | none |
| EX-D3-03 | EXC:114 "An Operator decision to introduce a typed provider-error contract ..." | `intergrax/llm_adapters/contracts/provider_error.py`; `base_llm_adapter.py:594` | FIRED | "A typed provider-error contract is mapped at the adapter boundary." |
| EX-D3-04 | EXC:115: the register itself says the original condition is met; the remainder is EX-L-01 | See EX-L-01. | FIRED | "Closed with EX-L-01." |

### D4 to D8

| Id | Trigger | Facts | Verdict | Corrected wording |
|---|---|---|---|---|
| EX-D4-02 | EXC:130 "A product component or port that watches an owned child process and requests the restart, plus a crash proof ..." | "does not spawn OS child processes" (`docs/project/architecture/APPLICATION_HOSTING.md:135`) | NOT FIRED; SETTLED BY DS-EXC (NOT_CLAIMED) | none |
| EX-D4-03 | EXC:131 "Operator decision to move the lab MCP tools under the composition root; then delete the exception from the gate." | The lab still builds its own server (`applications/lab_application/host/factory.py:235-247`). It is in the manifest (`contract_manifest.json:9`). I did not locate the gate's exception line. | NOT FIRED; SETTLED BY DS-EXC (outside frozen scope) | none |
| EX-D4-04 | EXC:132 "`SandboxHostBackend` gains tenant-scoped session creation, or a host is composed per tenant; then open the session per tenant ..." | First option not met: `create_session()` takes no tenant (`intergrax/integrations/contracts/sandbox_host.py:40`). Second option met: fail-closed hosts refuse an untenanted session (`intergrax/runtime/sandbox/hosted_session.py:25-31`, `S/sandbox_host_wiring.py:18-32`). | FIRED through "or a host is composed per tenant" | "Fail-closed hosts open the session with the composed tenant. `harness`/`bootstrap` remain lab-only defaults. The remote backend receives no tenant." |
| EX-D4-05 | EXC:133 "Operator decision on the ownership of the remaining key and of the LKW deployment model; then a ticket ..." | The key moved to `intergrax/applications/contracts/business_agent_deployment.py:18`. The LKW model is still at `S/lkw_hybrid_daemon_wiring.py:19`. | FIRED; key SETTLED BY AF-PKG2-D05 (ODR:393) | "The business-agent key is owned by the application side. `LkwHybridDaemonDeployment` remains in `_shared`." |
| EX-D5-01 | EXC:142 "Operator decision to add the evaluator..., or an edit of R005 that removes the word 'groundedness'." | OD-AF-28 R18: "keep the EX-D5-01 wording (groundedness not claimed)". The word is still in the matrix (`PDC_DOMAIN_REQUIREMENTS_MATRIX.md:109`). | NOT FIRED; SETTLED BY OD-AF-28 R18 | none |
| EX-D5-03 | EXC:144 | The gate still requires promotion records (`scripts/gates/check_mvp_promotion_gates.py:14,70,231`). | NOT FIRED; SETTLED BY AF-PKG-D4/D10 | EXC is right; RES:78 is stale |
| EX-D5-04 | EXC:145 "Operator decision on the comparison contract and a Governance ticket for the call site." | `EvalComparison` has a tenant but no agent reference (`intergrax/contracts/evaluation_contracts.py:481-501`). Promotion evaluation is called only from scripts. | NOT FIRED; SETTLED BY DS-EXC (outside frozen scope) | "`EvalComparison` carries a tenant, checked against both runs, but no agent reference." |
| EX-D5-05 | EXC:146 "The TENANT-X campaign changes the CTRL-X pin and requires a tenant for every host." | `intergrax/runtime/architecture/online_evaluation_models.py:18-34`; `S/evaluation_assembly_resolver.py:51` | FIRED (tenant mandatory on fail-closed hosts only) | "The base observation has an optional `tenant_id`. Fail-closed hosts require it for the online registry." |
| EX-D6-01 | EXC:154 "An Operator decision to build tamper evidence (hash chain ...) or real replication." | `intergrax/runtime/security/security_audit_trail.py:53-85,157-170,265,342` | FIRED (hash chain) | "The trail is hash-chained and verifiable. A truncated tail or a full rewrite is not detected, and there is no replication." |
| EX-D6-02 | EXC:155 "A production host factory composes these controls (with an integration test through the real host), or the rows are downgraded in the matrix." | `S/harness_host_runtime.py:389,781`; `test_rw_supply_host_strict_security_composition.py` | FIRED | "The host runtime composes the D6 controls and fails closed for the PRODUCT profile." |
| EX-D6-03 | EXC:156 "Operator decision to require a digest check of the installed distribution ..." | `intergrax/core/plugins/installed_digest.py:129-140`; `admission.py:244-307`; `S/environment_wiring.py:216` | FIRED | "Strict composition checks the installed-file digest; `__pycache__` is not covered." |
| EX-D6-05 | EXC:158 "Closes only when the validator is wired into host startup with a negative test (T-IGX-051-B), before FCS." | Host startup calls `validate_strict_security_configuration` through `S/security_assembly_resolver.py:351-377`. Negative test: `test_rw_supply_strict_validator_refuses_weak.py`. | FIRED (closing condition met) | "The validator runs at host startup for the PRODUCT profile, through `assert_product_host_security_configuration`." |
| EX-D8-03 | EXC:183 "Operator decision on the storage tool contract (tenant on the wiring context or retire the raw tools)." | `intergrax/tools/registry/wiring.py:119`; presign refused at `storage/service.py:254-264` | FIRED; SETTLED BY OD-AF-28 R1 | "The tenant is on the wiring context, and the raw presign tool refuses." |
| EX-D8-04 | EXC:184 "Operator decision on principal or run binding in `ArtifactAccessContext`." | `intergrax/runtime/nexus/artifacts/governed_access.py:123-135` | FIRED; SETTLED BY DS-EXC | "Reads are run-bound by default." |

## 3. Table of all entries

| Verdict | Entries |
|---|---|
| FIRED, ruling already recorded (16) | EX-L-01, L-02, L-11, D1-04, D2-01, D2-02, D2-06, D2-07, D3-01, D3-04 (via L-01), D4-05 (key only), D7-03, D8-01, D8-03, D8-04, G-06 (commissioned and run) |
| FIRED, no separate entry-level ruling found (21) | EX-L-03, L-05, L-06, L-07, L-08, L-09, L-10, L-13, D1-01, D1-02, D1-07, D2-05, D3-03, D4-01, D4-04, D5-05, D6-01, D6-02, D6-03, D6-05, D7-01 |
| AMBIGUOUS (2) | EX-G-05, D6-04 |
| NOT FIRED, settled by a ruling (11) | EX-G-02, G-03, L-04, L-14, D2-03, D2-04, D4-02, D4-03, D5-01, D5-03, D5-04 |
| NOT FIRED (9) | EX-G-01, G-04, G-07, L-12, D1-03, D1-05, D1-06, D3-02, D5-02 |
| Skipped as instructed (2) | EX-D7-02, D8-02 |

**Not fully traced**
- **EX-G-04:** search was limited.
- **EX-L-14:** code not re-checked.
- **EX-D4-03:** gate exception line not found.
- **EX-D2-06, EX-D2-07:** trigger wording not re-read.
- **OD-AF-24, 26, 35, 36, 44, 45:** not read in full; I searched 24, 26, 35 and 45 for exception ids and keywords only.
- **EDER:** I compared rulings only for D1-03, D2-03, D3-02, D5-02, D5-03, D7-03 and L-10.

## 4. Entries that need an Operator ruling

1. **All 37 fired entries.** REC:71 reserves status moves to the Operator for the rows it covers. "May the 37 fired entries move from accepted exception to closed, with the corrected wording above, except the parts named in questions 2 to 5?"
2. **EX-L-10.** "Recurrence is now composed opt-in. Are the missing overlap guard and the G-27 one-shot behaviour accepted as limits outside the frozen scope (OD-AF-38 ruling 6), or must they be fixed before the freeze?"
3. **EX-D7-01.** "Must XD-05 be re-pointed at the product drain controller before closing, or do the runner-level drain tests suffice?"
4. **EX-D8-01.** "Is a host without an artifact governance port acceptable for the freeze? And is AF-PKG2-D03-A1 (ODR:391) to be marked decided by OD-AF-28 R9?"
5. **EX-D4-05.** "Does AF-PKG2-D05 also cover `LkwHybridDaemonDeployment` staying in `_shared`, or must it move?"
6. **EX-D6-04.** "Does the KR-23 run count as the R017 re-run, and who records the decision now that the P8 audit is closed?"
7. **EX-D1-03.** "DS-EXC accepts this 'with an operator procedure', and none was found. Must it be written before the freeze?"
8. **EX-G-05.** "Does the AFS-W3-22 disposition (KR-10) replace the one expected from the MCP-SERVER-X owner?"

EX-D5-02 needs only a wording correction by its row owner.

DONE: 59 of 59 in-scope entries have a verdict, with the tracing limits listed in section 3.