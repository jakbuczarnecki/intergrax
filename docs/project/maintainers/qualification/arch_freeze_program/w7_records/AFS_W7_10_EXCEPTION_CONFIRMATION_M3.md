# AFS-W7-10: exception reading at 026479a8 (37 FIRED exceptions), published observation

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10, FRZ-DEBT-05). Published 2026-12-22.

**This is an observation at `026479a835588a281517cf302e390e6770b725bc` by an independent reader. It is not the final confirmation.** Under [OD-AF-48](../operator_decisions/OD-AF-48-W7-REPAIR-BEFORE-NEW-FREEZE-2026-12-22.md) that M3 is not final, so every verdict here is observed at 026479a8, to be repeated at the new M3. Publication closes no exception, changes no exception status, rating or row status cell, and is not evidence that any later repair works. The register is [`PDC_EXCEPTION_REGISTER.md`](../../platform_domain_completeness/PDC_EXCEPTION_REGISTER.md). The raw logs and probe scripts named below are local and untracked; they are not published.

## Residual of EX-D1-02: four shipped hosts cannot serve

The verdict CONFIRMED-REPAIRED for EX-D1-02 below covers what it names: both strict launchers require trust admission. It does not state that the shipped hosts can serve. A separate read-only start of the hosts (observed at `d61a2f21e1`, a later head than the pin; local, untracked record; not observed again) found that four hosts cannot serve from any shipped start mode: the Local Workspace (LKW) host, the LKW background worker, the Research host and the Legal host. In reference mode, activation is refused because no revision trust admission is composed (`RevisionTrustAdmissionNotComposedError`); in default mode, the three web hosts serve no request. This record decides nothing about it.

## The six exceptions named by OD-AF-48: state on 2026-12-22

| Id | Verdict below (at 026479a8) | State now | Exception closed |
|---|---|---|---|
| EX-L-03 | NOT-REPAIRED | repair carried by the W7 package (`1ebfa861df`, `tests/unit/queueing/test_afs_w7_10_idempotency_claim.py`); awaiting confirmation at the new M3 | no |
| EX-D4-04 | NOT-REPAIRED | repair carried by the W7 package (`88d3b89810`, `012401bcf7`, `163e2082c8`); awaiting confirmation at the new M3 | no |
| EX-D6-01 | NOT-REPAIRED | accepted by OD-AF-48 as a limitation with a proposed return condition; not repaired | no |
| EX-D6-03 | NOT-REPAIRED | accepted by OD-AF-48 as a limitation with a proposed return condition; not repaired | no |
| EX-D2-02 | NOT-REPAIRED | accepted by OD-AF-48 as a limitation with a proposed return condition; not repaired | no |
| EX-D4-01 | NOT-REPAIRED | accepted by OD-AF-48 as a limitation with a proposed return condition; not repaired | no |

## One statement below that is out of date

The EX-G-06 row says acceptance of B6 stays open until the Operator rules on independence. The independence question was ruled after this reading (OD-AF-47 ruling 5); B6 acceptance is not declared, and the replay is observed at 026479a8, to be repeated at the new M3.

## The reading, as written

The text below is the reader's own, unchanged except that the absolute prefix of its local evidence folder is removed.

- Pin: `026479a835588a281517cf302e390e6770b725bc`, branch `audit-w7-10-exc-m3`. No repository file was edited or committed.
- `S/` = `intergrax/applications/_shared/`. "Run" = my own run at M3. Raw evidence: `.tmp/session/w7/exc_confirm/` (`xml1..3`, `log1..3`, `probe/`).
- NEW = absent from the list of gaps named to the Operator (OD-AF-47 ruling 4). Where the exception register already discloses the fact, the row says so.
- "area" in the Run column = the whole set of files I ran in that test directory; I did not mutate product code. Whether a test would fail on regression is judged by reading it.

**Counts: CONFIRMED-REPAIRED 27, NOT-REPAIRED 10, CANNOT-CONFIRM 0. Sum 37.**

### NOT-REPAIRED (10)

| Id | Verdict | Gap | Repaired part, evidence |
|---|---|---|---|
| EX-L-03 | NOT-REPAIRED (NEW, reproduced) | `intergrax/queueing/providers/document_store/document_store_task_queue.py` `_reserve_idempotency` (about :670-700): the reservation row holds only a task id, with no time stamp or grace. A second enqueue replaces it while the first writer is still between its two writes. `probe/reservation_race.py`: one key, 2 distinct task ids, 2 claimed. No test covers it. The register says a crash and a slow writer cannot be told apart without a lease, but not that one key can be enqueued twice. | Recovery is compare-and-set and skips live leases: `test_rw_rec_02_recovery_is_compare_and_set` passed. |
| EX-L-10 | NOT-REPAIRED (named) | Recurring tasks have no overlap guard; a one-shot can end unexecuted when the authority service fails; no shipped host enables recurrence. | Release cap: `intergrax/runtime/long_running/scheduler.py:63,98,420`. long_running 51 passed, 1 skipped (PostgreSQL, not evidence). |
| EX-D2-02 | NOT-REPAIRED (NEW; register discloses it) | No content classifier and no redaction. Producers set `INTERNAL` whatever the content, which passes the egress ceiling: `intergrax/context/providers/legacy_bridge.py:96`, `intergrax/context/source_fragments.py:75`, `intergrax/runtime/nexus/context/fragment_bridge.py:66` and others. No test asserts what producers set. | Default is `RESTRICTED` (`intergrax/context/contracts.py:293`); unclassified fragments are withheld; context area 17 passed. MEP-AF2_v2.1.md:299 scoped the repair to this default. |
| EX-D4-01 | NOT-REPAIRED (NEW; register discloses it) | The flush half: `flush_services_factory` (`intergrax/hosting/runner.py:315-339`) has no production caller and no product flush service exists. The original text names this seam; its reopen condition names only the active-work adapter, seam and drain test, which are met. | Active-work half: `S/queue_active_work.py`, composed at `S/hosted_asgi_serving.py:377`; `test_rw_rec_04_engine_waits_for_idle_through_runner_seam` passed. |
| EX-D4-04 | NOT-REPAIRED (NEW, shown by probe) | A host does not refuse another tenant, so its one sandbox session is still shared. `intergrax/tools/providers/sandbox/service.py:28-47` and `_session.py` never compare tenants. `probe/test_probe_d404.py`: (1) a STRICT wiring composed for `tenant-a` ran a sandbox call under a `tenant-b` context in the same backend session `remote-1`; (2) a PRODUCT host composed for one tenant completed a `tenant-b` task at its execution port. The tenant guard on that port is wired only in `applications/governed_contractor_application/host/factory.py:428`. Limits: two separate steps, not one end-to-end run; fake backend, OTLP exporter stubbed; HTTP authentication not exercised. | The session opens under the host tenant and a host without one is refused: `S/environment_wiring.py:262-279,545-575`; hosted_session_per_tenant 4 passed, a4b_tenant_required 13 passed. No test sends a second tenant to one host. |
| EX-D4-05 | NOT-REPAIRED (named) | `LkwHybridDaemonDeployment` is still in the shared module `S/lkw_hybrid_daemon_wiring.py:19`. | The key moved to `intergrax/applications/contracts/business_agent_deployment.py:18`. |
| EX-D6-01 | NOT-REPAIRED (NEW; register discloses only part) | `verify_chain` has no product caller. The check the host runs, `verify_replication` (`S/security_audit_trail_wiring.py:93`), does not read stored entries, so a running host does not detect deleted rows. The reopen condition required detection by `verify_replication`. Not in the register: the missing caller. Disclosed there: truncated tail, full rewrite, no replica. Also stale: docstring `multi_region_audit_trail.py:7`. | Hash chain: `intergrax/runtime/security/security_audit_trail.py:40-175,233,508`; tamper tests 23 passed. |
| EX-D6-03 | NOT-REPAIRED (NEW, reproduced; register and code disclose it) | A planted `__pycache__` file with a matching time stamp passes the digest check and runs: `probe/pyc_probe.py` printed "digest unchanged: True, executed: planted". `test_sup_06f_bytecode_cache_is_outside_the_digest` pins the limit. | Altered installed files are refused: `S/environment_wiring.py:209-219`, `intergrax/core/plugins/installed_digest.py:129`; 9 passed. |
| EX-D7-01 | NOT-REPAIRED (named) | `tests/qualification/pdc_x/xd/test_xd_05_host_background.py:101` still uses its own controller. | Product controller exists: `intergrax/background_tasks/active_work.py`; xd 4 passed. |
| EX-D8-01 | NOT-REPAIRED (named) | No host supplies the artifact governance check. | Store, audit recorder and sweep are composed; legal 11 passed, Local Workspace 12 passed. |

### CONFIRMED-REPAIRED (27)

| Id | Verdict | Code | Tests and my run | Limit |
|---|---|---|---|---|
| EX-L-01 | CONFIRMED-REPAIRED | `get_steps` definitions across the tree take one `context: RuntimeExecutionContext` | architecture area 57 passed (the gate scans all definitions); incident suite 289 passed | 9 skipped incident tests are not evidence |
| EX-L-02 | CONFIRMED-REPAIRED | `intergrax/tools/providers/storage/service.py`: tenant required, tenant prefix, `..` refused, audit sink required, presign refused | `test_d8_governed_port.py`; d8 16, `test_rw_tenant_storage_workspace_keys.py` 20 passed | |
| EX-L-05 | CONFIRMED-REPAIRED | graph re-ingest path | integration_rag 6, unit_rag 16 passed | |
| EX-L-06 | CONFIRMED-REPAIRED | `intergrax/queueing/providers/document_store/colocated_worker.py:77,149,187` | `test_rw_recovery_no_double_execution.py::test_rw_rec_01_stop_then_start_never_two_consumers`; file 3 passed | |
| EX-L-07 | CONFIRMED-REPAIRED | refusal normalisation in every shipped adapter | `test_rw_runtime_refusal_normalization_matrix.py` (fails on an adapter with no cell); d3 52 passed | no live provider |
| EX-L-08 | CONFIRMED-REPAIRED | `base_llm_adapter.py` `_execute_streaming` (about :502-565) | `test_rw_runtime_stream_open_breaker.py`; 8 passed | |
| EX-L-09 | CONFIRMED-REPAIRED | `S/evaluation_assembly_resolver.py:51`; `intergrax/agent_distribution/admin_service.py:754` | `test_rw_tenant_install_cas.py` 4 passed | the original lists G-13..G-22 only generally; I judged the parts it identifies |
| EX-L-11 | CONFIRMED-REPAIRED | same as EX-L-01 | same as EX-L-01 | same as EX-L-01 |
| EX-L-13 | CONFIRMED-REPAIRED | `intergrax/runtime/events/trace_bridge.py:289` | `test_rw_gates_trace_bridge_schema.py`, `test_execute_scenario_task_persists_finalized_trace_for_orchestration` passed | |
| EX-D1-01 | CONFIRMED-REPAIRED | `S/production_agent_capability_runtime.py:374-380`; refusal at `deploy_activate_pipeline.py:145` | d1_repair 38 passed | a stored record without attestation material is not re-checked at activation (disclosed, RES-AB-5) |
| EX-D1-02 | CONFIRMED-REPAIRED | `S/strict_production_serving_launcher.py:385-416`; both launchers require trust admission | d1_repair 38 passed | as EX-D1-01 |
| EX-D1-04 | CONFIRMED-REPAIRED | `intergrax/agent_distribution/admin_service.py:1776-1870` | `test_rw_supply_attestation_and_revocation.py` 22 passed (03a, 03c) | nobody calls emergency revocation: EX-D1-03, named |
| EX-D1-07 | CONFIRMED-REPAIRED | `S/durable_registry_projection_input_store.py:32-44,104-114` | `test_rw_recovery_durable_cas_projection.py` 2, `test_d1_repair_durable_projection_inputs.py` 2 passed | |
| EX-D2-01 | CONFIRMED-REPAIRED | `intergrax/context/formatter.py:54`, `provider_lifecycle.py:295` | `test_rw_trust_untrusted_never_system_role.py` 11 passed | history already stored as `system` replays unchanged (disclosed); `investigation_proof.py:260` not opened |
| EX-D2-05 | CONFIRMED-REPAIRED | context `planner.py:152` | `test_trust_fail_closed.py` 4 passed (planner ledger tests) | |
| EX-D2-06 | CONFIRMED-REPAIRED | `S/memory_provider_admission.py` | `test_rw_tenant_strict_unscoped_memory.py` 11 passed | |
| EX-D2-07 | CONFIRMED-REPAIRED | `validate_tool_call_correlation` on all merge paths | `test_rw_trust_orphan_tool_call_id_strict.py::test_unmatched_tool_call_id_is_refused`; file 3 passed | |
| EX-D3-01 | CONFIRMED-REPAIRED | `base_llm_adapter.py:566-595`; each adapter forwards the timeout or fails closed | `test_rw_runtime_timeout_enforced.py` (fails on an adapter with no declared mechanism) 65 passed | no live provider |
| EX-D3-03 | CONFIRMED-REPAIRED | `base_llm_adapter.py:594` typed provider errors | `test_rw_runtime_typed_error_contract_v1.py` 65 passed | |
| EX-D3-04 | CONFIRMED-REPAIRED | `platform_proofs/scenarios/ai_incident_investigation/application/runtime_composition.py:238` | `test_fixture_strict_adapter_parity.py` 5, `test_r7_scenario_authority_and_rebuild.py` 6 passed | |
| EX-D5-05 | CONFIRMED-REPAIRED | `intergrax/runtime/architecture/online_evaluation_models.py:18-34`; `S/evaluation_assembly_resolver.py:51` | `test_rw_tenant_online_evaluation_observation.py` 4, `test_wf_tenant_evaluation_fail_closed.py` 7, pdc_x d5 14 passed | tenant optional on the base model; fail-closed hosts require it |
| EX-D6-02 | CONFIRMED-REPAIRED | `S/harness_host_runtime.py:389-394,781-797` | `test_rw_supply_host_strict_security_composition.py` 10 passed; d6 135 passed | acts only for the PRODUCT profile; a STRICT host of another profile is not gated |
| EX-D6-05 | CONFIRMED-REPAIRED | `S/security_assembly_resolver.py:351-377` | `test_sup_08a_product_host_without_signing_secret_is_refused`; `test_rw_supply_strict_validator_refuses_weak.py` 5 passed | as EX-D6-02 |
| EX-D7-03 | CONFIRMED-REPAIRED | producer identity on queue producers | `test_rw_recovery_producer_identity.py` 2 (scans for new producers), `test_rw_recovery_producer_identity_behaviour.py` 9 passed | two system ticks carry no identity by documented choice |
| EX-D8-03 | CONFIRMED-REPAIRED | same as EX-L-02; workspace service :133-190 | d8 16 passed | |
| EX-D8-04 | CONFIRMED-REPAIRED | `intergrax/runtime/nexus/artifacts/governed_access.py:108-146,388-390` | `test_rw_tenant_artifact_read_binding.py` 6 passed | |
| EX-G-06 | CONFIRMED-REPAIRED | repair `e5d428da6d` | the two formerly failing K/O gate files: 36 passed in my run. Full replay on GitHub, run 50872814980: success; its JUnit parsed by me: 757 passed, 9 skipped, 0 failed; execution SHA = M3 | I did not rerun all 766. Acceptance of B6 stays OPEN until the Operator rules on independence |

### Test totals (my runs)

| Round | Passed | Failed | Skipped |
|---|---|---|---|
| 1 | 1083 | 24 | 9 |
| 2 | 226 | 0 | 1 |
| 3 | 182 | 0 | 0 |
| Sum | 1491 | 24 | 10 |

- Rounds overlap, so 1491 counts some nodes twice.
- The 24 failures (20 in pdc_x/d3, 4 in unit/applications) came from provider packages missing in my environment. They passed after `uv sync --offline --locked` with the extras.
- The 10 skips are not used as evidence.
- Probes are not counted: three scripts in `probe/`.
- Test runs rewrote five tracked files under `platform_proofs/scenarios/ai_incident_investigation/output/` in my worktree; I restored them.
