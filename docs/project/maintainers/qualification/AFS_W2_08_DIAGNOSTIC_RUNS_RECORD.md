# AFS-W2-08 diagnostic runs record (PARTIAL)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-08).

**Status: PARTIAL. AFS-W2-08 is NOT complete. No acceptance is claimed.** Current run status and the classification of CI run 48979344634 are in section 3e. Several required runs are NOT-RUN (section 3). PT-V02 was completed by the follow-up (section 3a). PT-V03 (`harness_01` and `ebh_5` not run as whole directories), PT-V04, PT-V05, PT-B01 and PT-B02 are incomplete, and the checkpoint verification of specification section 1.8 has not been run. PT-V06 is withdrawn by the specification (section 3a). The B1/B2 manifest classifies itself as `PARTIAL_DIAGNOSTIC` (canonical case sets are larger than the manifest rows).

- **Execution SHA:** `5eb10df00618bea26e2d68900f7263032d2aca4b` (`origin/development`), clean worktree, recorded 2026-12-10. Diagnostic, non-certifying (C-RUN).
- **Venv:** fresh `uv` default sync. Runs written with `--extra mcp` add the `mcp` extra to the local venv only.
- **Logs:** under `.tmp/proof/afs-w2-08/<run>/` (paths below), cited by SHA-256 and not committed.
- **Known-red register:** `arch_freeze_program/known_red_register.v1.json`.

## Partial delivery: acceptance for this PR

This PR delivers AFS-W2-08 partially. It is acceptable when:

1. every executed run is recorded with full command, SHA, exit code and digest (section 1);
2. every NOT-RUN run is listed with owner and follow-up (section 3);
3. every observed failure is classified (KR-09, KR-10, KR-21) or assigned to a W3 task (section 2; AFS-W3-18, AFS-W3-04);
4. AFS-W2-08 and AFS-G2-01 stay open (section 4).

It does not satisfy the AFS-W2-08 acceptance ("all runs recorded; 0 unassigned failures; PT-V04, PT-B01, PT-B02 complete").

Sections 1 to 3 describe the first delivery at `5eb10df00`. Where section 3a (follow-up) differs, section 3a is current.

## 1. Executed runs

Every command is written out in full. All run from the worktree root. Digest is SHA-256 of the cited log file.

### PT-V02 and PT-V04

| Run | Full command | Exit | Log (under `.tmp/proof/afs-w2-08/`) | SHA-256 |
| --- | --- | ---: | --- | --- |
| PT-V02, default venv | `uv run pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py::test_f3_streamable_http_parent_cancel_during_catalog_child` | 4 | `pt-v02/run.log` | `927da7860eb485821ece5d81567c89971c263bff221250087f5cb9515f1dbc8a` |
| PT-V02, `--extra mcp` | `uv run --extra mcp pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py::test_f3_streamable_http_parent_cancel_during_catalog_child` | 0 | `pt-v02/run_mcp_extra.log` | `f4fccd7578a936244519a12bf1750f38237e5e9b985368aeb01c9eecccb567fc` |
| PT-V02 C-1 module, whole C-2 module, MCP deadline/resilience module, `--extra mcp` | `uv run --extra mcp pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py tests/unit/applications/test_mcp_deadline_and_resilience.py` | 0 (53 passed) | `pt-v02/run_mcp_extra_full.log` | `bd0dd271d7b98f4e7a52e2855a10f60773c47b72d599be595a07a30dfb4a849b` |
| PT-V03 `harness_01` gates module (named file, part of the WP-5 set) | `uv run --extra mcp pytest tests/qualification/harness_01/test_harness_01_gates.py -q --tb=line` | 0 (41 passed) | `pt-v03/gates.log` | `2b938569a3d42d8e130565e7cd29ba20180c3b13b325a830c23fc0d3a328eae3` |
| PT-V04 runner | `uv run python scripts/qualification/run_pt_v04_s1_baseline.py` | 1 | `pt-v04/run.log` | `eaa0c0bb9f922a19e6bbe3954d0c83ffe399f16a7566ea0cd683687545bb0446` |
| PT-V04 runner JSON (`complete: false`), copied from the runner output `.tmp/session/w2-recovery-02/pt-v04/5eb10df00618/` together with the component stdout/stderr files | copied | - | `pt-v04/PT_V04_S1_BASELINE.json` | `64904d895f5dca10e2ca9195669adc9db05f223550f6ccc2464f33b98e8094cb` |

PT-V04 runner components (runner-reported stdout and stderr digests; `<venv-python>` is `.venv/Scripts/python.exe` of the worktree):

| Component | Full command | Exit | stdout SHA-256 | stderr SHA-256 |
| --- | --- | ---: | --- | --- |
| F10_check | `<venv-python> scripts/qualification/render_ebh7_f10_normative_matrix.py --check` | 1 | `69869d5af939fc2bbd7bbfeeff469ecfaf3f82b8179e8f8eea0bfecd9b6fc434` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| PT_V04_pytest_suite | `<venv-python> -m pytest -q --tb=line tests/qualification/roadmap_replay_x/test_roadmap_replay_x_closure_counter_integrity.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py tests/qualification/state_x/test_state_x_p0_baseline.py tests/qualification/trace_x/test_trace_x_p0_baseline.py tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py tests/qualification/tenant_x/test_tenant_x_p0_fast.py` | 1 | `42e81d5f284201fd599514eba67582f81196a4cf4c2f6312177a2baa6a27da86` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| traceability | `<venv-python> scripts/governance/verify_arch_freeze_plan_traceability.py` | 0 | `9c974b844cda6cc7838ce1213f443405003bb451a32f188184601cf4861439f4` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

Results: F10 prints `STALE` (KR-09). Pytest: 3 failed, 187 passed. The 3 failures (`test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero`) are KR-10, the same 3 as the 3150a5202 replay. The runner itself reports `complete: false`, so **PT-V04 is NOT complete** until KR-09 and KR-10 are resolved by their W3 owners and the run is repeated.

### PT-B01 and PT-B02 executed cases

Each case ran as `uv run python <manifest command minus the leading "python">`, written out below; manifest `scripts/qualification/campaign_b_w2_manifest.v1.json`. Overlay probes for R04, R24, R25 were copied from `scripts/qualification/campaign_b_w2_alpha/probes` and `.../scripts` to `.tmp/campaign-b-overlay/`. Logs under `.tmp/proof/afs-w2-08/`.

| Case | Full command | Exit | Log | SHA-256 |
| --- | --- | ---: | --- | --- |
| PT-B01 R00 | `uv run python scripts/governance/verify_arch_freeze_plan_traceability.py` | 0 | `pt-b01/R00.log` | `dfb8160fccbf670330508a3f7a74497a0335a07ae8bfed4beb05d6c15ed25b31` |
| PT-B01 R01a | `uv run python scripts/governance/verify_rw_plan_phase_check3.py` | 0 | `pt-b01/R01a.log` | `19ed735cb18ca1b5e135a50078201944a3e35d3a4fb215d1e398e53686756375` |
| PT-B01 R01b | `uv run python scripts/maintenance/check_agent_registry_bypass.py` | 0 | `pt-b01/R01b.log` | `8f08571a6f7fc58c6290db817b559f22e344081fedb9dcfb1aa97bcf65dd9dc0` |
| PT-B01 R02 | `uv run python -m pytest tests/unit/governance/test_arch_freeze_plan_traceability.py -q --tb=line` | 0 | `pt-b01/R02.log` | `4e479140334f63a4c10edaaba1d5fac8b907e0aab07ff732ade8ca08ccb64532` |
| PT-B01 R03 | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/session/w2-recovery-01/b1/closed-world` | 0 | `pt-b01/R03.log` | `37b6f22c2bee71620477da7b66cd961dc7f6a8a478868db024b4d06b10a521ff` |
| PT-B01 R04 | `uv run python -m pytest .tmp/campaign-b-overlay/probes/pp_ten.py -q --tb=line` | 0 | `pt-b01/R04.log` | `b435ff0ed8d064d82790c6db8ab09921823f63999a11aa429c80f159ebfb7c4e` |
| PT-B01 R05 | `uv run python scripts/governance/lint_iiac_closure_regex.py` | 0 | `pt-b01/R05.log` | `3072f15e7a98c679e25391ed079333ce1287b75921e2357cf08284a892b3b871` |
| PT-B01 R06 | `uv run python -m pytest tests/unit/applications/test_mcp_identity_mode_fail_closed.py tests/unit/applications/test_mcp_rc_audit_corrections.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py -q --tb=line` | 2 | `pt-b01/R06.log` | `53f69ccdad7af05761151ae3aa0352016540c62b611c20f2b8e79087f903bd03` |
| PT-B01 R06 `--extra mcp` | `uv run --extra mcp pytest tests/unit/applications/test_mcp_identity_mode_fail_closed.py tests/unit/applications/test_mcp_rc_audit_corrections.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py -q --tb=line` | 0 | `pt-b01/R06_mcp_extra.log` | `185667a10b7d4608865324e8a2db7d1377eb9a70f0aeaa3e867b360bc6e4e530` |
| PT-B01 R07 | `uv run python -m pytest tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q02_restart_resume_closed_world_parity tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q10_semantic_owner_discovery_exact_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q03_configured_execution_paths_closed_world_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q13_semantic_owner_duplicate_matrix -q --tb=line` | 0 | `pt-b01/R07.log` | `5269224792792cddde8d8e8c76cdf07163afb262cab7976f6c3a6719a70f06bf` |
| PT-B01 R09 | `uv run python -m pytest tests/qualification/tenant_x/test_tenant_x_p0_fast.py -q --tb=line` | 0 | `pt-b01/R09.log` | `e218361fbc59047e751f68fd5df30cf609e1b3a97182b0aa1d7c95c751df6dea` |
| PT-B01 R10 | `uv run python -m pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py -q --tb=line` | 2 | `pt-b01/R10.log` | `d59626b60ed113d69fa56200bf3cc1a4586f7dca01620e742291b5b339cd9054` |
| PT-B01 R10 `--extra mcp` | `uv run --extra mcp pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py -q --tb=line` | 0 | `pt-b01/R10_mcp_extra.log` | `c0dee42c0122c9fa2267f374bbda921923e87fd496b3a6f6afefbd7b89859c90` |
| PT-B01 R11 | `uv run python -m pytest tests/qualification/trace_x/test_trace_x_p0_baseline.py -q --tb=line` | 0 | `pt-b01/R11.log` | `f1c4757b801bba7f6e8bc14369f81a6d9d251406a4c024a312754b80bdee698b` |
| PT-B01 R12 | `uv run python -m pytest tests/integration/decision_system/test_concurrent_finalization.py -q --tb=line` | 0 | `pt-b01/R12.log` | `b6767be27e6b68fe156bb45d455d29b985bb6887a8877ee42beb485a47fa3f58` |
| PT-B01 R13 | `uv run python -m pytest tests/qualification/ent_audit_x/unit/test_od_ent_02_verifiers.py tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py tests/unit/governance/test_iiac_negative_guards.py::test_n09_implementer_must_not_publish_unbound_pass_records -q --tb=line` | 0 | `pt-b01/R13.log` | `a75091500594199673234e7ecda4dbb18214c4d0e35de4fff881dce3feafce6b` |
| PT-B01 R14 | `uv run python -m pytest tests/qualification/state_x/test_state_x_p0_baseline.py -q --tb=line` | 0 | `pt-b01/R14.log` | `66877b4ab7d479923007e39c3a4798ca20fe85914e19ee65808c59f8408aaf96` |
| PT-B01 R17 | `uv run python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` | 1 | `pt-b01/R17.log` | `6a342d082d8ea71ec64d88ab4d688518904046fe5bee09ac12255fde1a97d479` |
| PT-B02 R20 | `uv run python scripts/governance/verify_rw_plan_phase_check3.py` | 0 | `pt-b02/R20.log` | `19ed735cb18ca1b5e135a50078201944a3e35d3a4fb215d1e398e53686756375` |
| PT-B02 R21 | `uv run python scripts/governance/verify_arch_freeze_plan_traceability.py` | 0 | `pt-b02/R21.log` | `dfb8160fccbf670330508a3f7a74497a0335a07ae8bfed4beb05d6c15ed25b31` |
| PT-B02 R22 | `uv run python -m pytest tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q --tb=line` | 0 | `pt-b02/R22.log` | `71ec9d281a71648b7753e95f2c6c7cddcdbc914616c65494d9419342b9be9952` |
| PT-B02 R23 | `uv run python scripts/docs/check_docs_domain_pairs.py` | 0 | `pt-b02/R23.log` | `0f87599017b1218b8ecf1888104815c415e251b4dca53aa4e2d9681a9580a7f3` |
| PT-B02 R24 | `uv run python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=line` | 0 | `pt-b02/R24.log` | `946b846a723f929599b899dd143c43cfe041e248615b0fd287645112404ac89a` |
| PT-B02 R25 | `uv run python -I .tmp/campaign-b-overlay/scripts/r25_impact12.py .tmp/campaign-b-overlay/r25-out` | 0 | `pt-b02/R25.log` | `e55633a12affbf508c94bf7efb8c8238b19dd050da7f2e992cdd77957ad16ec9` |
| PT-B02 S01 | `uv run python -m pytest tests/unit/architecture/test_ebh_2d_d_application_contract_surface_recertification.py::test_whole_surface_forbids_contract_to_implementation_edges -q --tb=line` | 0 | `pt-b02/S01.log` | `8808e9a41fc7d399fa4546e54ac79924d6643cf5e26da6efbc8da2fdbdbeb4f4` |
| PT-B02 S02 | `uv run python -m pytest tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py -q --tb=line` | 0 | `pt-b02/S02.log` | `e560559c76502ebcfaf6c0853eaade2c5a8d8ddfd303eccbc30810f8c4574a39` |

Outcomes: R06 and R10 exit 2 (`fastmcp` missing), R17 exit 1 (F10 `STALE`); every other case exit 0. CORRECTION: R04 exit 0 in the first run was 13 skipped because the probe pack requires the worktree path to contain `/_wt/` (guard `_scrub_env_and_check_worktree`); the skips are NOT caused by `langchain_core`. It is not a measured pass. R24 is 6 passed, 4 skipped (the skips are `google.genai` and `langchain_core` absent, see the reruns below). Counts: R02 242 passed, R07 4, R09 64, R11 48, R12 1, R13 37, R14 37, R22 8, S01 1, S02 9; R25 `exit0=12 nonzero=0`; R06 with extra 92 passed; R10 with extra 48 passed. R00, R21, R01a, R20, R03, R05, R23 are script checks that reported OK.

## 2. Failure classification

F10 `STALE` (V04, R17) = KR-09. The 3 roadmap_replay_x reds = KR-10. `fastmcp` collection errors (V02, R06, R10) = KR-21 (ENV); V02, R06, R10 pass with `--extra mcp`. `langchain_core` skips (R24) = KR-21.

**New, unclassified in the register (2 groups):** the extra and `_wt` reruns below produced failures that match no KR row. They are probe-confirmed defects (probe semantics: FAIL = defect confirmed). **Assignment (orchestrator's decision): the R04 tenant probes `nt12a`, `nt12b`, `nt13a`, `nt15c`, `nt15e` go to AFS-W3-18 (Tenant isolation); the R24 retry-bound failure `test_nt19_a_persistent_sdk_failure_is_bounded_by_max_retries[langchain-ollama]` goes to AFS-W3-04 (A5-002, bounded retry on a persistent SDK stream failure; scope "stream-open errors, retry cap").** The known-red register is NOT edited in this PR: its gate test `tests/unit/docs/test_known_red_classification.py` hard-codes 28 rows and requires every non-closed row to map to `AFS-W3-22`, so rows owned by AFS-W3-18/19 cannot be added without changing that gate (elevated path, independent review). Follow-up (orchestrator): register rows KR-29.. plus the gate change, or confirm the assignment stays in this record. [Correction 2026-12-12: the R24 retry-bound failure assigned to AFS-W3-04 here is fixed by `e0707da88` (AFS-W3-04, PR 1477); see section 3f. The result recorded above is unchanged.]

| Run | Full command | Exit | Result | Log | SHA-256 |
| --- | --- | ---: | --- | --- | --- |
| PT-B01 R04 in `D:/Projekty/_wt/intergrax/afs-w2-08-r04` (detached-free own branch `afs-w2-08-r04-probe` at 5eb10df00, overlay copied to its `.tmp/campaign-b-overlay`) | `uv --directory D:/Projekty/_wt/intergrax/afs-w2-08-r04 run --extra llm-langchain-ollama python -m pytest .tmp/campaign-b-overlay/probes/pp_ten.py -q --tb=line` | 1 | 5 failed, 8 passed: `test_nt12a_tier1_routing_record_not_shared`, `test_nt12b_tier3_routing_record_not_shared`, `test_nt13a_profile_projection_no_silent_drop`, `test_nt15c_debug_app_callers_static_enumeration`, `test_nt15e_erl_ahi_tenant_reference_scan` | `pt-b01/R04_wt_langchain_extra.log` | `3743bd55aa01a91619ae86b6cf9531ebf08afef8ad2c7842002fa02755dfc9bb` |
| PT-B01 R04 in this worktree with the extra (still guard-skipped) | `uv run --extra llm-langchain-ollama python -m pytest .tmp/campaign-b-overlay/probes/pp_ten.py -q --tb=line` | 0 | 13 skipped (path guard) | `pt-b01/R04_langchain_extra.log` | `89a8911b37fee0fae3dbb1b42e5a3a210cc9a1c7f6e1564615e4611fd2ee720a` |
| PT-B02 R24 with the extra, this worktree | `uv run --extra llm-langchain-ollama python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=line` | 1 | 1 failed (`test_nt19_a_persistent_sdk_failure_is_bounded_by_max_retries[langchain-ollama]`, DID NOT RAISE), 7 passed, 2 skipped (`google.genai` absent) | `pt-b02/R24_langchain_extra.log` | `5beedf8c6063b1ef6fc99ac3a2fa4e5ee3bb17b69b81208c3ff3eddd008db1d9` |
| PT-B02 R24 with the extra, `_wt` worktree | `uv --directory D:/Projekty/_wt/intergrax/afs-w2-08-r04 run --extra llm-langchain-ollama python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=line` | 1 | same: 1 failed, 7 passed, 2 skipped | `pt-b02/R24_wt_langchain_extra.log` | `8dfe998e51fdac4c582c2621deb79d461e22012fad8a7bdb5653111f69c0cdb7` |

The earlier statement "0 unclassified failures" no longer holds; PT-B01 and PT-B02 are therefore incomplete on two further counts (R04 and R24 failures assigned above but not yet in the register). The 2 `google.genai` skips in R24 are the same kind of absent optional extra (`llm-gemini`) as KR-21, but KR-21 does not name `google.genai`; they are skips, not failures, and the register row needs that name added (orchestrator follow-up).

## 3. NOT-RUN items (AFS-W2-08 not complete)

Heavy-test mode is an Operator-set process flag; it was not set here.

| Run | Exact command | Status | Reason | Owner and follow-up |
| --- | --- | --- | --- | --- |
| PT-V02 C-3 | none (no C-3 node id is published; ledger `PT-V02` RESIDUAL) | NOT-RUN | no published command or node id | Spec owner: publish the C-3 node id (spec correction proposal); then run with `--extra mcp` |
| PT-V03 (WP-5 set: `harness_01`, `ebh_5`, "etc."), member `harness_01` full | `uv run pytest tests/qualification/harness_01` | NOT-RUN (only `test_harness_01_gates.py` ran, section 1) | whole qualification area (14 test files); needs Operator heavy mode | Operator: heavy-mode run |
| PT-V03 member `ebh_5` | `uv run pytest tests/qualification/ebh_5` | NOT-RUN | whole area directory (12 test files; ledger: 243 passed in the #1201 run); needs Operator heavy mode | Operator: heavy-mode run |
| PT-V03 "etc." members | none (the ledger records no published command for the "etc." part of the WP-5 set) | NOT-RUN | WP-5 membership beyond `harness_01` and `ebh_5` is not published | Spec owner: enumerate the WP-5 set (spec correction proposal) |
| PT-B01 R08 | `uv run python -m pytest tests/qualification/tenant_x -q --tb=line` | NOT-RUN | whole area directory; needs Operator heavy mode | Operator: heavy-mode run |
| PT-B01 R15 | `uv run python -m pytest tests/qualification/dup_x tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_closure_counters_computed -q --tb=line` | NOT-RUN | whole `dup_x` area; needs Operator heavy mode | Operator: heavy-mode run |
| PT-B01 R16 | `uv run python -m pytest tests/qualification/trace_x -q --tb=line` | NOT-RUN | whole area directory; needs Operator heavy mode | Operator: heavy-mode run |
| PT-B02 S03 | `uv run python -m pytest tests/qualification/harness_01 -q --maxfail=3 --tb=line` | NOT-RUN | whole area directory; needs Operator heavy mode | Operator: heavy-mode run |
| PT-V05 AR-13 part | none tracked (measured semantic-wrapper run) | NOT-RUN | depends on AR-13, not granted | Operator: AR-13 decision, then a run command defined |
| PT-V05 AR-11 full unit set, gate-matrix and semantic tests | none tracked | NOT-RUN | the ledger records these as not re-run and without a published command | Spec owner: define the command; then run |
| PT-V06 | none (the 115-ticket approval-validator replay) | NOT-RUN | no ticket-approval validator suite or replay command exists at HEAD (`tests/unit/governance/test_ticket_approval_validator.py` is absent). Earlier recorded results (ledger `ARCH_FREEZE_NODE_LEDGER.md` lines 349 and 361): `verify_ticket_approvals.py --all` exit 1, 492 checked, 114 failed, 55 accepted through legacy exceptions (line 349); at the later pin 499 checked, 117 failed, 53 accepted through `legacy_approval_exceptions.json` (line 361). Not a PASS, and not reproduced here | Spec correction proposal: amend AFS-W2-08 to drop or redefine PT-V06 (Operator decision) |

PT-V05 evidence recorded (executed, section 1): AR-12 impact-map baseline loop = tracked script `scripts/qualification/campaign_b_w2_alpha/scripts/r25_impact12.py`, run as PT-B02 R25 (`uv run python -I .tmp/campaign-b-overlay/scripts/r25_impact12.py .tmp/campaign-b-overlay/r25-out`, exit 0, `exit0=12 nonzero=0`, log `pt-b02/R25.log`); the small ENT-AUDIT/IIAC checks = B1 R13 (37 passed, log `pt-b01/R13.log`). Only the AR-13 part and the AR-11 full set remain NOT-RUN, so PT-V05 stays incomplete.

## 3a. Follow-up at `a31d38eee`

Base: `origin/development` `a31d38eee8d326e17106a0204c8d6a50323ac985`. Recorded 2026-12-11. Logs under `.tmp/proof/afs-w2-08/followup/`. PT-V02 and PT-V04 ran on branch commit `c918da76e`, which adds only the register rows and the gate row count to that base.

| Run | Full command | Exit | Result | Log | SHA-256 |
| --- | --- | ---: | --- | --- | --- |
| PT-B01 R04, scratch worktree under `_wt/`, overlay in `.tmp/campaign-b-overlay` | `uv --directory D:/Projekty/_wt/intergrax/w208-probe run --extra llm-langchain-ollama python -m pytest .tmp/campaign-b-overlay/probes/pp_ten.py -q --tb=short -rs` | 1 | 5 failed, 8 passed (nt12a, nt12b, nt13a, nt15c, nt15e) | `R04.log` | `a25215ead33c12088ae234f0c67d35dd49ba35cd1ad79fb282eb4e2a8076942f` |
| PT-B02 R24, same worktree | `uv --directory D:/Projekty/_wt/intergrax/w208-probe run --extra llm-langchain-ollama python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=short -rs` | 0 | 8 passed, 2 skipped (`google.genai` absent) | `R24.log` | `f766354df4b326aa6840a9a864620f060978f2469a08136afba234aa6f34dce7` |
| PT-V02 C-1, whole C-2 module, C-3 | `uv run --extra mcp pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py -q --tb=short` | 0 | 48 passed | `ptv02.log` | `f825e424689fb9ecc5aa8b95d8ce318dbfa24bea201c1658d60eceafac456747` |
| PT-V04 runner | `uv run python scripts/qualification/run_pt_v04_s1_baseline.py` | 1 | F10 `STALE` (KR-09); 3 failed, 187 passed (the same 3 KR-10 nodes); traceability exit 0; `complete: false` | `ptv04.log` | `0ad288bcb53fa3595746b58c0c7e676596efa7e78234d0428e3d6374a3e2b1db` |
| PT-V06 historical replay at `5311e7cce` (`cd6ee42f7~1`, scratch worktree) | `uv --directory D:/Projekty/_wt/intergrax/w208-v06 run python scripts/governance/verify_ticket_approvals.py --all` | 1 | 501 checked, 254 failed, 53 accepted only through legacy exceptions | `ptv06.log` | `3e46714424ae77e50f0c7d49faa600be52bc4e22c2010952ec1d8337b6c3f4f3` |

**nt19 (R24).** Green: the bounded-retry defect is fixed (`e0707da88`, AFS-W3-04). Not registered.

**R04 reds (correction of section 2).** The five nodes are registered as KR-34 to KR-37 (all FIX-OPEN, `AFS-W3-22`; fixing area AFS-W3-18; KR-29 to KR-33 were registered by PR #1421, merged as `a4a78af51`). Section 2 called all five "probe-confirmed defects"; that was too strong:

- nt12a and nt12b (KR-34): stale probe code (`TypeError`, missing `adapter` argument), not an observation of shared state. `uv run pytest tests/unit/applications/test_wb_llm_resolver_canonical.py::test_nt_wb_02_routing_record_is_per_adapter tests/unit/applications/test_wb_llm_resolver_canonical.py::test_nt_wb_27_shared_adapter_record_is_tenant_scoped tests/unit/applications/test_wb_llm_resolver_canonical.py::test_nt_wb_28_foreign_tenant_consume_returns_nothing -q --tb=short` passed (3).
- nt13a (KR-35): the dropped values are declared non-projections with consumer modules; `uv run pytest tests/unit/contracts/test_wb_profile_projection.py -q --tb=short` passed (4). The criterion (Q-WB-03) is open.
- nt15c (KR-36): static heuristic, possible false positive.
- nt15e (KR-37): the tenant identity gap in the provider-invocation record is observed statically and is open.

**Command definitions.**

- PT-V02 C-3: `C-3` is audit condition F-11 (`iiac_evidence/TOOL-LIFE-X/audit/AUD-TOOLLIFE2/FINDINGS.json`); its regression module is `test_tool_life_x_c0_no_boundary_submit_failure_terminal.py`. Run and green above. **PT-V02 is complete.**
- PT-V05: the tracked orchestrator `scripts/enterprise_audit/run_qual_wave.py` has stages for the AR-11 unit and integration sets, the 63 ENT-A semantic wrappers (`semantic_acceptance`) and the gate matrix (`semantic_matrix`). Command: `uv run python -m scripts.enterprise_audit.run_qual_wave --profile pre-qual --log-dir .tmp/proof/afs-w2-08/qual-wave` (clean tree). `--dry-run` exit 0; the real run is recorded below. Binding this command to the AR-13 "measured semantic-wrapper run" is this record's reading of the tracked names, not a published definition.
- PT-V03: the specification (point corrections 2026-12-11, items D1, D2, D3 and D6) now names the complete sets `tests/qualification/harness_01` and `tests/qualification/ebh_5`, each run as a whole directory; the legacy "etc." adds no run. This supersedes the "etc." row of section 3.

**PT-V06 (withdrawn).** The same specification correction withdraws PT-V06 because #1345 retired its subject: it is not run and does not count as PASS evidence. This supersedes the PT-V06 row of section 3. The replay in the table above is kept as history only; it is not PASS evidence, and it was not a faithful reproduction of the earlier results (the validator checks mandates against the current trusted ref, which no longer holds them). It opens no W3 task and no register row.

**PT-V05 run at `e5c49370a`** (branch head with `development` merged, clean tree). The tracked launcher marks its own pytest children, so no variable was set. Command: `uv run python -m scripts.enterprise_audit.run_qual_wave --profile pre-qual --log-dir .tmp/proof/afs-w2-08/qual-wave`. Exit 1, status `FAIL`, `ENT-A acceptance collect 69 != 63`, no stage executed. SHA-256: `console.log` `ab361f53f71c1579714da975f6a55522868bd43c60e51333c97c1a6e5279ef63`, `qual_wave_report.json` `32fba9c151f6d4e1a9344b663d519dedd56694397fc1942a9cca3dc35198ba9b`. Registered as KR-38. Not repeated: nothing that could change the result has changed. **PT-V05 stays incomplete.**

**Decision AF-PKG-D9** (register rows proposed in PR #1558, not merged at the time of writing) authorizes running the missing tests in Operator mode. The runs below were not executed: `IGX_OPERATOR_HEAVY_TESTS` was not set in the implementer process, and an agent may not set it (`igx-autonomy`; the bash guard refuses it). They need a process in which the Operator has set the variable.

**Remaining Operator heavy-mode runs** (`IGX_OPERATOR_HEAVY_TESTS=1`, Operator-set):

| Run | Command |
| --- | --- |
| PT-V03 `harness_01` | `uv run pytest tests/qualification/harness_01` |
| PT-V03 `ebh_5` | `uv run pytest tests/qualification/ebh_5` |
| PT-B01 R08 | `uv run python -m pytest tests/qualification/tenant_x -q --tb=line` |
| PT-B01 R15 | `uv run python -m pytest tests/qualification/dup_x tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_closure_counters_computed -q --tb=line` |
| PT-B01 R16 | `uv run python -m pytest tests/qualification/trace_x -q --tb=line` |
| PT-B02 S03 | `uv run python -m pytest tests/qualification/harness_01 -q --maxfail=3 --tb=line` |

Also open, not heavy runs: PT-V04 completion waits for the KR-09 and KR-10 fixes and a repeat run; Checkpoint verification (specification section 1.8: the governance test set and the full quality gate, green in a run whose tested tree equals the tree of the diagnostic SHA) is also required for AFS-W2-08. It has not been run, and the specification publishes no command for it (section 1.8 and decision AF-SPEC-C2 name the two sets only; no tracked file defines a command for checkpoint verification).

**Merge with `origin/development` (2026-12-11, includes `a4a78af51`).** With KR-38 the register holds 38 rows: FIX 28, ENV 10; FIX-OPEN 11, FIXED 16, NARROWED 1, PENDING-ENV 6, PROVEN-ENV 4. Apart from PT-V05, the runs above were not repeated after the merge.

## 3b. Re-check at `f717a5ad7`

Base: `origin/development` `f717a5ad790be648cd0b2bf023577c7b1d9715ff` (clean worktree), recorded 2026-12-11. Logs under `.tmp/proof/afs-w2-08/f717a5ad7/`, not committed. The Operator heavy-mode flag was not set (an agent may not set it); the directory runs of section 3a remain open. Result: **AFS-W2-08 stays open; no acceptance is claimed.**

| Run | Full command | Exit | Result | Log | SHA-256 |
| --- | --- | ---: | --- | --- | --- |
| PT-V04 runner | `uv run python scripts/qualification/run_pt_v04_s1_baseline.py` | 1 | F10 `STALE` (KR-09); 4 failed, 186 passed; traceability exit 0; `complete: false` | `ptv04.log` (runner outputs in `.tmp/session/w2-recovery-02/pt-v04/f717a5ad790b/`, pytest stdout `7f52c6a4d5a09298c9d76973efc40f33a5333f9deefa9958f06fec0f3b7509d8`) | `b9888d647bef4b5e759dab8e4fa2eb188db8e6eb23a18981e7d14ad7e6e4941c` |
| PT-V05 wave | `python scripts/hooks/igx_bounded.py run --name afs-w208-qualwave --limit 14400 --stall 3600 -- uv run python -m scripts.enterprise_audit.run_qual_wave --profile pre-qual --log-dir .tmp/proof/afs-w2-08/f717a5ad7/qual-wave` | 1 | `FAIL`: the KR-38 preflight now passes; stages `l1` 341 passed, `l2` 42 passed, `semantic_acceptance` 66 passed and 3 failed; later stages not run | `qual-wave/qual_wave_report.json` | `620738a79fa1abfa87116c3c71fc905b812aeedc3197cfca17abd035a6aef541` |
| PT-V05 failing nodes (the launcher keeps no node ids; same 69 files, same marker, same env `ENT_AUDIT_X_SEMANTIC=1`) | `env ENT_AUDIT_X_SEMANTIC=1 uv run pytest tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_*.py -m ent_semantic_gate -q --tb=line -rf` | 1 | 3 failed, 66 passed: `test_ent_a_ent_a_prd_01.py::test_acceptance_ent_a_prd_01_semantic_gate`, `test_ent_a_ent_a_prd_02.py::test_acceptance_ent_a_prd_02_semantic_gate`, `test_ent_a_ent_a_reg_03.py::test_acceptance_ent_a_reg_03_semantic_gate` (gate oracle: `ENT-A-PRD-01`, `ENT-A-PRD-02`, `ENT-A-REG-03` exit 1) | `enta.log` | `ed71638085add9f10a2715a5e477f5ed8c157c55f683929bdf2596883541c4fd` |
| Checkpoint verification, quality gate (specification section 1.8): CI `workflow_dispatch` profile `full` on the head SHA | run 48824296387 | failed | `platform-plugin-windows-e2e` success; `gate-tests` cancelled at the 15 min job limit with failures in the progress output (196 `F`, 41 `E` characters counted at about 87 percent); `gate-governance-tier` failed (`getattr`/`setattr` scan, 48 lines, `scripts/observer/autonomy_observer.py`, `scripts/governance/agent_merge.py:2282`, `scripts/hooks/igx_reconcile.py:1656`); `gate-governance-wiring` failed (`check_harness_observability_wiring.py`, `SecurityConfigurationError` `INTERGRAX_CRITICAL_ACTION_SIGNING_KEY` unset); `diag-final-external-proof` failed (`ConfigurationError: OTLP export requires non-empty otlp_export_endpoint`); `durable-diagnostics-external-proof` failed (`test_harden_2c_durable_problem_lifecycle_concurrency_proof.py::test_harden_2c_cross_process_lifecycle_create_race_on_mongodb`, `writer_a=0 writer_b=0`) | `gate-tests.log` | `b0ef63d3faff59184bd022ceebd15cbd84a265aaf36e395f32e69c1f69c36cf9` |
| Checkpoint verification, governance test set: `governance-fast` in the push run on the head SHA | run 48821674463 | failed | 1 failed, 4564 passed, 2 skipped: `tests/unit/governance/test_merge_autonomy.py::test_an_invalid_record_never_overrides_or_replaces_a_valid_one` | n/a (CI) | n/a |

**Classification (AFS-W2-05 rule: a red without ENV or OUT class maps to AFS-W3-22).**

- F10 `STALE`: KR-09. `test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero`: KR-10 (same 3 nodes as before).
- New in PT-V04: `test_roadmap_replay_x_closure_counter_integrity.py::test_b6_03_scoped_disposition_valid_at_head` (scoped path without disposition, last path `..._health_app.py`). Same cause family as KR-10 (product paths without a scoped disposition). Not in the register; assigned to AFS-W3-22 (owner PT-Q04 as KR-10). Register row not added here: the register gate test hard-codes the row count (elevated path).
- ENT-A `PRD-01`, `PRD-02`, `REG-03` semantic gates, the `gate-tests` failures and errors, `gate-governance-tier`, `gate-governance-wiring`, `diag-final-external-proof`, the HARDEN-2C MongoDB create race, and the `test_merge_autonomy` governance test: not in the register under these causes (KR-05, KR-06 and KR-07 name other symptoms). Assigned to AFS-W3-22; per-node triage and register rows belong to that task. The unset `INTERGRAX_CRITICAL_ACTION_SIGNING_KEY` and the empty OTLP endpoint are probably environment (CI job without the setting) and need an ENV proof by AFS-W3-22 before an ENV class. The `getattr` scan names three files added or changed after the previous run.
- KR-38 is resolved at this SHA (the 63 vs 69 preflight passes); PT-V05 still stops at the semantic stage.

**Unmet at this SHA.** PT-V03 `harness_01` and `ebh_5`, PT-B01 R08, R15, R16 and PT-B02 S03 (whole-area directory runs, Operator heavy mode; the commands are in section 3a); PT-V04 (KR-09, KR-10, `test_b6_03`); PT-V05 (stages after `semantic_acceptance`; AR-13 definition); checkpoint verification (governance test set and quality gate are red); AFS-G2-01 stays blocked.

## 3c. CI qualification runs at `c3ee10e61`

Base: `development` `c3ee10e61fbf9b793480ba4fb604054ddf478264`. Dispatched on 2026-12-12 by `igx_gov ci-run` through the `pt_b01`, `pt_b02` and `pt_v03` profiles (PR #1638, #1640). The whole-area directory runs of section 3a ran in CI, not on the workstation. The runs bind the SHA through `qualification_sha.txt` in each artifact, and the artifacts stay in GitHub Actions. The SHA-256 values are those of the downloaded logs.

| Run | CI run | Set | Tests | Failed | Skipped | pytest exit | Log SHA-256 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| PT-V03 `harness_01` | 48949749919 | `tests/qualification/harness_01` | 127 | 0 | 0 | 0 | `5e7338bb6e3b9b563f924798b4a38bad406d004cde609ffbf6464efe2b093193` |
| PT-V03 `ebh_5` | 48949749919 | `tests/qualification/ebh_5` | 243 | 0 | 0 | 0 | `8d9184c14dfb861b6d0fd2842edc26f74e96b2544d598bc91fba4d9c03df965c` |
| PT-B01 R08 | 48949183138 | `tests/qualification/tenant_x` | 213 | 0 | 0 | 0 | `013efab267f142ff1139523eb29188be6d43858abf9fa85a8cb7373dbeb9eaca` |
| PT-B01 R15 (`dup_x` part) | 48949183138 | `tests/qualification/dup_x` | 44 | 0 | 0 | 0 | `1e3c60534f6727d7ac82ec036467e7c05ebd82032de8859d492a12fdfdcb37c6` |
| PT-B01 R16 | 48949183138 | `tests/qualification/trace_x` | 727 | 3 | 4 | **1** | `af2883aab0dbc4e0820a39020de8e03e27a4e22c5c3c118befe250d94973334f` |
| PT-B02 S03 | 48949188575 | `tests/qualification/harness_01` | 127 | 0 | 0 | 0 | `2f12d0e768c9aa9f5fe6284136aabe361afa162b9b654ddc979947a22dffe02b` |

The pytest exit code follows from the junit totals and the log summary line: 0 means every test passed, 1 means tests failed. The CI verdict of each profile run agrees with it: `pt_b01` is `failure`, while `pt_b02` and `pt_v03` are `success`. `--maxfail=3` cut nothing short in S03: it had 0 failures, and the 127 tests run equal the collected count. The GitHub Actions artifacts are kept for 90 days.

For the runs listed here, this section updates the header (line 5). Section 3d classifies the failures of the CI runs at `4cc2afcb9`.

**R16 failures.** All three come from one cause. `applications/local_workspace_application/host/source_scope_authority.py` is unclassified in the restart/resume closed-world parity. The module was added by `057c6c934` (PR #1607, ECS-S5-39).

- `test_trace_x_p6_closed_world_gates.py::test_txp6_q02_restart_resume_closed_world_parity`
- `::test_txp6_q08_no_unclear_restart_resume_paths`
- `::test_txp6_q11_negative_sensitivity_unregistered_restart_path`

Under the AFS-W2-05 rule, a red without an ENV or OUT class maps to AFS-W3-22. Its fix is not part of this record.

**R16 skips.** All four are skips the tests declare themselves, and none of them hides an assertion failure. The two adversarial-bundle skips are a coverage gap: those gates were not checked. The skips are:

- Q1 is historical after Branch B.
- Q30 needs a Pass 2 session.
- The P5-R2 and P6 adversarial bundle manifests are missing.

**R15 coverage.** The `pt_b01` profile runs `dup_x` only. The R15 node `test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_closure_counters_computed` was not part of this run, and it is one of the KR-10 nodes.

**Unmet after these runs.** AFS-W2-08 remains NOT complete, and no acceptance is claimed.

- **PT-B01 is incomplete.**
  - R16 has 3 failures (AFS-W3-22).
  - `test_txp6_q02_restart_resume_closed_world_parity` is also a node of R07. R07 was recorded green at `5eb10df00`. It was not rerun at `c3ee10e61`, where its shared node fails inside R16, so R07 would fail if rerun.
  - R17 is F10 `STALE` (KR-09).
  - R04 has 5 reds (KR-34..37, FIX-OPEN).
  - The R15 replay node (KR-10) is open.
- **PT-B02 is incomplete.** All 9 manifest rows have passed (R24 with 2 declared `google.genai` skips), but at three different SHAs (`5eb10df00`, `a31d38eee`, `c3ee10e61`). The manifest still classifies B1/B2 as `PARTIAL_DIAGNOSTIC`.
- **No single diagnostic SHA is named.** The PT-B01/PT-B02 cases and the checkpoint verification of specification section 1.8 must be green at one diagnostic SHA. That verification has either not been run or is red.
- **PT-V04 is open:** KR-09, KR-10 and `test_b6_03`.
- **PT-V05 is open:** it stops at the semantic stage (AR-13).
- **R24 is open:** the `google.genai` skips and the KR-21 naming follow-up.
- **AFS-G2-01 stays blocked.**

**Complete at `c3ee10e61`:** PT-V03. Both of its directories ran whole, neither was empty, and nothing failed.

**Passing at `c3ee10e61`:** PT-B01 R08, the `dup_x` part of R15, and PT-B02 S03. These are individual cases, not complete profiles.

## 3d. Failure classification of the CI runs at `4cc2afcb9`

Base: `development` `4cc2afcb9f384ca3ab8a3b541b22d408307167a2`. Recorded 2026-12-12 from `gh run view <id> --json jobs` and the failed-job logs (kept under `.tmp/session/af-w2-08/`, not committed). Register compared: `known_red_register.v1.json` on `development` (42 rows, KR-01 to KR-42). The register is not edited here (PR 1664 is changing it). No CI run was dispatched for this section, and no qualification status changes.

**Runs.** Run 48957395618 (`ci`, profile `full`, `4cc2afcb9`) and run 48957401098 (`ci`, profile `pt_b01`, `4cc2afcb9`) are the new runs. The recorded `pt_b01` run 48949183138 (`c3ee10e61`, section 3c) is repeated here for its failures. The recorded `pt_v03` run 48949749919 and `pt_b02` run 48949188575 (both `c3ee10e61`, section 3c) have no failing job.

| Run id | Profile | SHA | Job | Conclusion | Failing node or script | Cause (one line) | Class | Owner task | Known-red row |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 48957395618 | full | `4cc2afcb9` | `gate-governance-tier` (step "Tier boundary and registry audits") | failure | `scripts/maintenance/check_harness_no_getattr.py` (exit 1) | 50 `getattr`/`setattr` violation lines (48 distinct) in 14 files, among them `scripts/observer/autonomy_observer.py` (24 lines), `testing_support/pytest_admission.py` (8), `scripts/governance/agent_merge.py:2349`, `scripts/hooks/igx_reconcile.py:2180`, `scripts/governance/igx_gov/cli.py:47`, `scripts/observer/obs_sources.py:1453`, `scripts/observer/obs_store.py:146` and 7 qualification or test files | product or tooling code, gate finding (no ENV or OUT proof) | AFS-W3-22 (AFS-W2-05 rule); Operator decision pending for 7 files | no register row |
| 48957395618 | full | `4cc2afcb9` | `gate-governance-wiring` (step "Harness wiring and observability audits") | failure | `scripts/maintenance/check_harness_observability_wiring.py` (exit 1; `check_harness_capability_graph_wiring.py` before it printed OK) | `SecurityConfigurationError: critical_action_signing: signing secret is not set in 'INTERGRAX_CRITICAL_ACTION_SIGNING_KEY'` raised from `build_harness_host_runtime` | probably ENV (the audit script sets no key); unproven | AFS-W3-22 (prove ENV or fix) | no register row (KR-05 names another secret, `INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET`) |
| 48957395618 | full | `4cc2afcb9` | `diag-final-external-proof` (step "HARDEN-3F external canonical OTLP proof") | failure | `tests/integration/runtime/test_diag_final_external_otel_e2e.py::test_diag_final_external_otel_spine_proof` | `ConfigurationError: OTLP export requires non-empty otlp_export_endpoint` | ENV by register (PENDING-ENV), unproven | AFS-W3-22 | KR-06 (same node; its symptom text, collector endpoint not reachable, differs from this cause) |
| 48957395618 | full | `4cc2afcb9` | `gate-tests` (step "Full unit regression gate": `pytest tests/unit -m "gate and not no_ci" -n auto -q --tb=line`) | cancelled at the 15 min job limit | no node ids: the cancelled step wrote no failure lines or summary | not determinable; progress output only | unclassified | AFS-W3-22 (per-node triage needs a run that finishes) | no register row (KR-01 to KR-03 name other `gate-tests` causes) |
| 48957395618 | full | `4cc2afcb9` | `durable-diagnostics-external-proof`, `platform-plugin-windows-e2e` | success | none | KR-07 is not reproduced in this job; its row stays FIX-OPEN (the register rule needs more than one green job) | n/a | n/a | KR-07 (unchanged) |
| 48957401098 | pt_b01 | `4cc2afcb9` | `pt-b01-qualification` (verdict step; `ROADMAPREPLAYX_OUTCOME=failure`, `TRACEX_OUTCOME=failure`) | failure | `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_closure_counters_computed` (R15 node) | `AssertionError: assert 1 == 0` (closure counter) | FIX-OPEN | AFS-W3-22 (owner PT-Q04) | KR-10 |
| 48957401098 | pt_b01 | `4cc2afcb9` | same job (R16, `tests/qualification/trace_x`) | failure | `tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q02_restart_resume_closed_world_parity` | `source_scope_authority.py` (module, PR #1607) has no classification in the restart/resume parity | FIX-OPEN | AFS-W3-22 | KR-41 |
| 48957401098 | pt_b01 | `4cc2afcb9` | same job (R16) | failure | `...::test_txp6_q08_no_unclear_restart_resume_paths` | same cause | FIX-OPEN | AFS-W3-22 | KR-41 |
| 48957401098 | pt_b01 | `4cc2afcb9` | same job (R16) | failure | `...::test_txp6_q11_negative_sensitivity_unregistered_restart_path` | same cause | FIX-OPEN | AFS-W3-22 | KR-41 |
| 48949183138 | pt_b01 | `c3ee10e61` | `pt-b01-qualification` | failure | the same 3 `trace_x` nodes (R16); `roadmap_replay_x` was not part of this run | same cause (section 3c) | FIX-OPEN | AFS-W3-22 | KR-41 |
| 48949749919 | pt_v03 | `c3ee10e61` | all jobs | success | none | n/a | n/a | n/a | n/a |
| 48949188575 | pt_b02 | `c3ee10e61` | all jobs | success | none | n/a | n/a | n/a | n/a |

**Counts, mine against the log.**

- `pt_b01` at `4cc2afcb9`: the log reports `1 failed` (`roadmap_replay_x`) and `3 failed, 720 passed, 4 skipped` (`trace_x`); `tenant_x` 213 passed and `dup_x` 44 passed. That is 4 failing nodes, and the table lists 4. The 4 `trace_x` skips are the declared skips of section 3c.
- `pt_b01` at `c3ee10e61`: 3 failed in the log, 3 in the table.
- `diag-final-external-proof`: `1 failed, 1 warning` in the log; 1 in the table.
- `gate-governance-wiring`: 1 script failed (a traceback, no own count). The 10 scripts after `check_harness_observability_wiring.py` in the chain (`check_observability_gates.py` to `check_harness_evaluation_wiring.py`) did not run, because the chain stops at the first failure. Their result is unknown.
- `gate-governance-tier`: the gate prints 50 violation lines and no total. The table counts the same 50 lines (48 distinct, because two lines list two calls and are printed twice) in 14 files. The chain stopped at `check_harness_no_getattr.py` (11th of 24); the 13 scripts after it (`check_ci_gate_test_purity.py` to `check_legacy_tool_plan_booleans.py`) did not run. Their result is unknown.
- `gate-tests`: no failure total exists in the log (the job was cancelled). The progress output at 73 percent shows 192 `F` and 41 `E` characters (10996 dots). These are not failing nodes, and no node id was written, so they are not counted in the table. Run 48824296387 of section 3b showed 196 `F` and 41 `E` at about 87 percent, so the two progress counts do not compare.

**Failures without a register row** (a draft of each row is in the PR description, id left open): (1) the `getattr` gate, (2) the `INTERGRAX_CRITICAL_ACTION_SIGNING_KEY` wiring audit, (3) the cancelled `gate-tests` job. The `diag-final` node has a row (KR-06) whose symptom text needs the new cause; that is the register owner's edit.

**PR 1658 (branch `af-w2-08-full-profile`).** Repair proposed in PR 1658, not merged, for these failures: the wiring audit key (`check_harness_observability_wiring.py`), the `diag-final` strict OTLP proof, and the `getattr` call sites in 7 of the 14 files (`registry_projection_absence_gate.py`, `test_dist_scale_x_review_defects.py`, `test_ecs_s0_03_a4007_import_guard.py`, `test_ecs_s1_07_substitution_and_release.py`, `test_ecs_s1_08_durable_replay_stores.py`, `test_harden_2a_worker_persistence_wrapper_signature.py`, `_tenant_default_detector.py`). Nothing in it is shown green: the `diag-final` proof needs a CI run, and no run at a post-repair SHA exists.

**`getattr` gate.** `scripts/maintenance/check_harness_no_getattr.py` stays red on the 7 remaining files (`scripts/governance/agent_merge.py`, `scripts/governance/igx_gov/cli.py`, `scripts/hooks/igx_reconcile.py`, `scripts/observer/autonomy_observer.py`, `scripts/observer/obs_sources.py`, `scripts/observer/obs_store.py`, `testing_support/pytest_admission.py`) even if PR 1658 lands. It awaits an Operator decision (PR 1658 refused an exemption shape as weakening the gate), so `gate-governance-tier` stays red.

**Runs the specification still requires.**

- **Run and green:** PT-V03 (complete at `c3ee10e61`, section 3c). PT-B02: all rows passed, but at three different SHAs.
- **Run and red:** PT-B01 at `4cc2afcb9` (above); the `full` profile at `4cc2afcb9` (above).
- **Not run:** PT-V04 at a post-repair SHA (last run in section 3b: red); PT-V05 beyond the `semantic_acceptance` stage (section 3b: 3 failed, now KR-42) and its AR-13 definition; the checkpoint verification of specification section 1.8 as one green run (governance test set and full quality gate at one SHA), because no run at a post-repair SHA exists; PT-B01 R04 and R17 at a current SHA (the register holds KR-35 and KR-37 FIX-OPEN for R04; R17 is F10 `STALE` under KR-09); PT-B01 R07 at a current SHA (it shares a node with KR-41).
- **No pass is claimed** for any of these. AFS-W2-08 stays open, AFS-G2-01 stays blocked, and no qualification status changes.

## 3e. Run status and classification of run 48979344634 (AFS-W2-08-D1)

Recorded 2026-12-12. Diagnostics only: no code, test or register change, no run dispatched, nothing run locally. Where an earlier section differs, this section is current. **AFS-W2-08 stays open; no green and no acceptance is claimed.**

### Required runs (last result recorded in this file)

| Run | SHA | Exit / conclusion | State |
| --- | --- | --- | --- |
| PT-V02 | `a31d38eee` (branch commit `c918da76e`) | 0 (section 3a) | complete at that SHA |
| PT-V03 | `c3ee10e61` | pytest 0, both directories (CI 48949749919, section 3c) | complete at that SHA |
| PT-V04 | `f717a5ad7` | 1 (section 3b) | red; not run at a later SHA |
| PT-V05 | `f717a5ad7` | 1 (section 3b) | red at `semantic_acceptance`; later stages not run; AR-13 part not run |
| PT-B01 | R08, R15 `dup_x`, R16 and the R15 replay node: `4cc2afcb9` (CI 48957401098). Other rows: sections 1, 3a, 3b | CI `failure`; R17 exit 1; R04 exit 1 | red and incomplete |
| PT-B02 | rows at `5eb10df00`, `a31d38eee`, `c3ee10e61` | each row's last recorded exit 0 | not run as a whole at one SHA |
| PT-V06 | n/a | n/a | withdrawn by the specification |
| Checkpoint, governance test set | `d0f2a205eba21aa52e36baac7816b1afe5bf15bc` (tree `b15c27b72cd255d1365845a01937c4223a04fa3c`) | `governance-fast` of `push` run 48979818670: `failure` | red |
| Checkpoint, full quality gate | no `development` SHA | **not run** at `d0f2a205e` | no green checkpoint exists |

Governance test set at `d0f2a205e`: 2 failed, 4867 passed, 2 skipped. Failing nodes: `tests/unit/governance/test_ecs_s3_15_disposition.py::test_check_passes_on_pinned_blobs_and_live_register` and `tests/unit/governance/test_ecs_s3_14_exceptions.py::test_tracked_register_has_no_violation_and_outputs_are_current`. Cause not classified; assigned to AFS-W3-22. Artifact `governance-fast-d0f2a205eba21aa52e36baac7816b1afe5bf15bc-48979818670-1`, archive digest `sha256:a39369e487eaab1e3790a733267e247b6a7143211ce42ac283d238b4847406e1` (the JUnit file digest was not computed).

### Full CI run 48979344634 (`ci full`, `workflow_dispatch`, conclusion `failure`)

SHA `d3e29d6d362cc35254c487eb8afd6aeebc1c6934` is the head of branch `af-w2-08-gate-tests-workflow` (PR 1691, open), **not a `development` commit**. No `push` run of `governance-fast` exists for it on `development`, so it is not a checkpoint run under section 1.8.

Source: `gh run view 48979344634 --log-failed`. Successful jobs include `diag-final-external-proof`, `durable-diagnostics-external-proof`, `platform-plugin-windows-e2e` and the `rest` and `runtime-qual-5e` shards. The `gate-tests` job failed only as the aggregate of the shards. Test nodes: 85 (79 failures and 6 errors), equal to the sum of the shard summaries.

No node below has an ENV or OUT proof, so under the AFS-W2-05 rule each maps to AFS-W3-22. "No row" means no matching register row was established here. Paths are under `tests/unit/`.

| Group (job) | Nodes | Count | Cause as observed or reported | Register row | Owner / open repair |
| --- | --- | ---: | --- | --- | --- |
| `getattr` gate (`gate-governance-tier`, `gate-governance-wiring`) | script `check_harness_no_getattr.py`, no pytest node | 0 | the only failure found in the log of either job | KR-43 | AFS-W3-22 |
| NPSC-5F and EE-final drift, nested frozen suites (`runtime-qual-5f-r1`, `-r2`, `-r3`) | `test_npsc5f_r1_final_*` 1, `test_npsc5f_r2_final_*` 3, `test_npsc5f_r3_final_governed_evidence_export` 4 | 8 | protected production drift since the qualified baselines and suites that aggregate it; PR 1701 reports it also on `development`; needs requalification | no row | AFS-W3-22 |
| Same family (`runtime` shard) | `test_npsc5f_final_evidence_plane_qualification` 4, `_p0_*` 1, `_r1_durable_*resignoff` 1, `_r1_event_spine_*` 2, `_r3_final_h1_*` 2, `_r4_final_historical_*` 1, `_r4_final_reconstruction_quality_*` 2, `test_ee_final_*` 1 | 14 | drift as above; `head_matches_origin_development` compares the branch head with `development`; `persist_before_optional_sink` is reported by PR 1701 as a test-fake defect | no row | AFS-W3-22 (PR 1701 covers only the test-fake node) |
| Architecture guards (`runtime` shard) | `gr10_r13_r4` 8 (6 errors), `adr3_imp_05` 2, `dg001b4_pre_b5` 6, `npsc42_h1` 1, `npsc4_1` 1, `eec1` 1, `resilience_w2` 2, `ee_a2_h3` 1, `p0_bypass_inventory` 2, `u1_application_scenario_entry` 1, `repository_quality_gate` 1 | 26 | per PR 1690 and PR 1701: boundary violations, stale guards and test fixtures; not re-verified here | no row | AFS-W3-22-R1 (guard reds) |
| Architecture and EBH (`applications`, `governance-quality`) | `test_npsc1_harness_host_execution_surface` 1, `test_venv_bundle_*` 1, `test_ebh_4_r1_*` 1, `test_ebh_2b_*` 1 | 4 | per PR 1690 and PR 1701 | no row | AFS-W3-22-R1 |
| MCP serving (`applications`, `integrations`) | `test_mcp_catalog_e2e_hung_server_qualification` 11, `test_tool_life_x_l3_r1_consolidated_qualification` 2, `test_tool_life_x_l3_r2_mcp_host_lifecycle_qualification` 6 | 19 | `ConnectError` or missing result; PR 1691 reports a fixture that prints the port before the server listens | no row | AFS-W2-08 P18 |
| LLM guardrail engines (`integrations`) | `test_chained_backend` 2, `test_nemo_guardrails` 1 | 3 | `llm_guard` and `nemo_guardrails` engines not available; PR 1691 reports no extra for them in `pyproject.toml` (ENV not proven; a dependency is an Operator decision) | no row | AFS-W3-22 |
| Other runtime (`runtime` shard) | `test_capacity_events_gate` 3 (`active execution identity required`), `test_dependency_attempt_execution_boundary` 1, `test_obs_dg005_*` 2 (worker failed), `test_tools_side_effect_safety::test_concurrent_governance_allow_executes_once` 1 (`2 == 1`) | 7 | not classified | no row | AFS-W3-22 (not shown to be covered by P18) |
| Other governance-quality | `test_controlled_alignment_matrix` 3, `test_check_docs_domain_pairs` 1 | 4 | not classified | no row | AFS-W3-22 |

Sum: 8 + 14 + 26 + 4 + 19 + 3 + 7 + 4 = 85.

### Open repair work at the time of recording

None of it is merged, and no full run after it was observed.

| Work | State observed | Covers |
| --- | --- | --- |
| AFS-W3-22-R1, guard reds; supersedes PR 1690 and PR 1701 | local branch `afs-w3-22-guard-reds` had no commit over `d0f2a205e`; not pushed. PR 1690 and PR 1701 open | guard and EBH groups |
| AFS-W2-08 P18 | local branch `afs-w2-08-p18`, commit `66f6904a1` (merged with `development` as `a66b69894`); not pushed | MCP fixtures, gate probes, create race |
| PR 1691 | open, head `d3e29d6d3`; Operator-tier path `.github/workflows/unit-tests.yml` | gate-tests shards, history, extras, PostgreSQL service |

## 3f. PT-B02 local rows at `6a326342a` and later diagnostic runs (2026-12-12, AFS-W2-08-P26)

Executed on exactly `6a326342ae59d4c61094ff5940a5c3c972c2d632` (development, includes PR 1740), clean tree, each row once through `scripts/hooks/igx_bounded.py run`, sequentially. Overlay for R24 and R25: the three tracked files under `scripts/qualification/campaign_b_w2_alpha` (`probes`, `scripts`) were copied to `.tmp/campaign-b-overlay` and their git blob hashes compared with the tracked files (no mismatch). R24 ran in the separate worktree `D:/Projekty/_wt/intergrax/af-w2-08-p26-probe` (branch `af-w2-08-p26-probe`, same SHA, overlay copied and compared the same way). Logs are the `igx_bounded` logs `.tmp/session/tasks/p26-<row>.log` of the respective worktree. No row failed.

| Row | Command | Exit | Passed / failed / skipped | Log SHA-256 |
| --- | --- | ---: | --- | --- |
| PT-B02 R20 | `uv run python scripts/governance/verify_rw_plan_phase_check3.py` | 0 | script check, `CHECK3_STRUCTURE_GREEN=YES` (`RW_PLAN_AUDIT=NOT_PERFORMED`) | `2b7a63bfbf1aaf4c521d2890f808ac4e318bfc9470ccfec21529eef403b78e89` |
| PT-B02 R21 | `uv run python scripts/governance/verify_arch_freeze_plan_traceability.py` | 0 | script check, `dangling_open_frz=0` | `9c974b844cda6cc7838ce1213f443405003bb451a32f188184601cf4861439f4` |
| PT-B02 R22 | `uv run python -m pytest tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q --tb=line` | 0 | 8 / 0 / 0 | `74a1620d2080fdc80cd0840b0d15fb91cb9e9fe772fe02044d9fe2382a3fef9f` |
| PT-B02 R23 | `uv run python scripts/docs/check_docs_domain_pairs.py` | 0 | script check, 23 domain pairs, 8 feature pairs | `1c690cec493a899963152da2476d5ace4d6d1921062e9e52995cc5900c62085c` |
| PT-B02 R24 | `uv run --extra llm-langchain-ollama python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=line -rs` (in the `_wt` worktree) | 0 | 8 / 0 / 2 | `888da553dc3ef2a840dc8e5d34643a69cb15db824c6800db8e61ce687de72fbb` |
| PT-B02 R25 | `uv run python -I .tmp/campaign-b-overlay/scripts/r25_impact12.py .tmp/campaign-b-overlay/r25-out` | 0 | `exit0=12 nonzero=0` | `25c96721c0462b9278a92c727d9a9844147788710a2f6270c5446c9c48e5ab30` |
| PT-B02 S01 | `uv run python -m pytest tests/unit/architecture/test_ebh_2d_d_application_contract_surface_recertification.py::test_whole_surface_forbids_contract_to_implementation_edges -q --tb=line` | 0 | 1 / 0 / 0 | `2fd564be0d87ea1d40676940d2813bea1e7b7c36c5146340137d34884a901a82` |
| PT-B02 S02 | `uv run python -m pytest tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py -q --tb=line` | 0 | 9 / 0 / 0 | `f975335b05b74c97bf7b36d83a7862f704c99791fadf86b977414acecae8ea70` |
| PT-B02 S03 | `tests/qualification/harness_01` (whole directory; CI run 49019845521 "ci pt_b02", job pt-b02-qualification 150778587480, head `6a326342ae59d4c61094ff5940a5c3c972c2d632`; not run locally) | CI job conclusion success | 127 / 0 / 0 (job log: `127 passed in 31.96s`) | CI job log, no local hash |

Skips: R24 has 2 skips, both `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py:139`, reason `could not import 'google.genai'` (optional extra `llm-gemini` not installed). A skip is not a pass; these two parametrisations were not exercised. The earlier R24 failure `test_nt19_a_persistent_sdk_failure_is_bounded_by_max_retries[langchain-ollama]` (section 2, DID NOT RAISE, recorded at `5eb10df00` in the main worktree and in `afs-w2-08-r04`) does not occur at `6a326342a`: commit `e0707da88` (AFS-W3-04, PR 1477, "Ollama stream retry cap (A5-002)") makes the adapter re-raise instead of re-issuing a buffered call when `max_retries > 0`. It is an ancestor of `6a326342a` but not of `5eb10df00`; the same test fails at `e0707da88^` and passes at `e0707da88` (single-test runs in separate worktrees, section 3g).

Earlier runs at `2bfbe6943` (AFS-W2-08-P23, before PR 1740; `igx_bounded` wrapper logs):

| Run | Command | Exit | Result | Log SHA-256 |
| --- | --- | ---: | --- | --- |
| strict-certify | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/session/p23/b1` | 0 | `strict_pass` true | `7f3b0e0995c23041a85702d89528cb8f21621d0c2976add08cd24ecc9a1d62be` |
| PT-V04 | `uv run python scripts/qualification/run_pt_v04_s1_baseline.py` | 1 | `complete` false; pytest 3 failed, 187 passed (`test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero`); F10 `--check` STALE (KR-09); traceability exit 0 | `4d4c20c9001d9c8908707e53579d37fa6a2b319571ac38267232457084275d22` |

The three PT-V04 nodes had one cause: PR 1730 changed `intergrax/runtime/events/spine_payload_codec.py` without a scoped row. PR 1740 (`6a326342a`) adds that row. PT-V04 has not been re-run since; F10 STALE (KR-09) is unchanged.

CI full run 49016719990 at `ce5268b29` (head of an unmerged branch): conclusion failure. Runtime shard: 7077 passed, 3 skipped, 3 failed. Two governance gates red on `harness_no_getattr`.

This section claims no completeness for PT-B02, PT-V04 or AFS-W2-08.

## 3g. Correction 2026-12-12: cause of the R24 nt19 difference (AFS-W2-08-P26)

Section 3f originally stated that the nt19 failure was specific to the main worktree and that this run did not explain the difference. That was inaccurate: section 2 lists the failure in both the main worktree and `afs-w2-08-r04`, both at `5eb10df00`. The cause is `e0707da88` (AFS-W3-04, PR 1477), which is not an ancestor of `5eb10df00` and is an ancestor of `6a326342a`. Probe `pp_nt19.py` is identical at `e0707da88^` and `6a326342a`; the worktree path is not the cause. Node: `pp_nt19.py::test_nt19_a_persistent_sdk_failure_is_bounded_by_max_retries` (all parametrisations), run once per commit in separate worktrees under `D:/Projekty/_wt/intergrax/`, overlay copied from the tracked sources.

| Run | Command | Exit | Passed / failed / skipped | Log SHA-256 |
| --- | --- | ---: | --- | --- |
| nt19 at `e0707da88^` (`431052329`) | `uv --directory <worktree> run --extra llm-langchain-ollama python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py::test_nt19_a_persistent_sdk_failure_is_bounded_by_max_retries -q --tb=line -rs` | 1 | 2 / 1 / 1 (failure: DID NOT RAISE at `pp_nt19.py:61`; skip: `google.genai` absent) | `834346712af41e41b99bf2f8c69d3cfe83305246cc496319ea7ba256fffee12e` |
| nt19 at `e0707da88` | same command | 0 | 3 / 0 / 1 (skip: `google.genai` absent) | `f851c2200a5194cfa5c28d096daf8c46f6e8169f19f31caedf94386d14beed20` |
| PT-B02 R24 at `6a326342a` with both extras (the `llm-gemini` extra is declared in `pyproject.toml` and locked in `uv.lock`; no lock change, no API key, no provider call) | `uv run --locked --extra llm-langchain-ollama --extra llm-gemini python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=line -rs` (in the `af-w2-08-p26-probe` worktree) | 0 | 10 / 0 / 0 (the 2 `google.genai` skips of section 3f no longer skip) | `a8e1f122681ac1c80cf55c5035348a16b0aee6ca2a427681950fcf46df22ba61` |

This correction claims no completeness for PT-B02 or AFS-W2-08.

## 3h. Diagnostic record at S = `540e7c50e` (AFS-W2-08-P60)

Recorded 2026-12-15. Specification: `ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-08 and the checkpoint verification contract of section 1.8). This section is current where an earlier section differs. No Operator-mode variable was set; every CI run was dispatched on `development` with `qualification_sha=S`. Logs of the local runs are under `.tmp/proof/p60/` (not committed).

- **S:** `540e7c50e5583e517553d113e751054807c972ce` (`development`, PR #2096, the EBH-7 pin commit). Tree id (`git rev-parse S^{tree}`): `8b20a6edf3b19c4889a747b3560fe829984d07a1`. The local worktree was clean at S.
- **Mapping of runs to profiles:** PT-V03, PT-B01 (R08, R15 `dup_x` and replay node, R16) and PT-B02 (S03) map to the workflow profiles `pt_v03`, `pt_b01`, `pt_b02`. PT-V02, PT-V04 and PT-V05 have no workflow profile; they were run locally at S with their tracked commands. The other PT-B01 and PT-B02 rows (R00 to R07, R09 to R14, R17, R20 to R25, S01, S02) are not directory runs; they were not repeated at S (sections 1, 3a and 3f). PT-V06 is withdrawn.

### Checkpoint verification (specification section 1.8)

| Part | Run | URL | Conclusion | Detail |
| --- | --- | --- | --- | --- |
| Governance test set | `push` run 49549288480 at S, job `governance-fast` 152558842680 | https://github.com/jakbuczarnecki/intergrax/actions/runs/49549288480 | success | artifact `governance-fast-540e7c50e5583e517553d113e751054807c972ce-49549288480-1` (archive digest `sha256:4ae2f6c00fc74b0d9e95b23e1ac0836f22906a54f4c28bbfffe313034c671855`); `junit.xml` SHA-256 `d326784c93f70c6c8852b79cc555f88ab773e6f2521f24fb07445fa387929c9a`: 4904 tests, 0 failures, 0 errors, 2 skipped |
| Full quality gate | `ci full @ S`, workflow_dispatch run 49551325724 | https://github.com/jakbuczarnecki/intergrax/actions/runs/49551325724 | success | every job green: `gate-governance-tier`, `gate-governance-wiring`, `gate-tests` (10 shards), `diag-final-external-proof`, `durable-diagnostics-external-proof`, `platform-plugin-windows-e2e`, `gate-closeout` |

Both runs report `headSha` = S, so the tested tree is `8b20a6edf3b19c4889a747b3560fe829984d07a1`. The full run was dispatched with `gh workflow run unit-tests.yml --ref development -f profile=full -f qualification_sha=S`, because the guarded wrapper command is refused for a sub-agent; the inputs are the same. No run named `ci full @ S` existed before. **Checkpoint verification is green at S.**

### Directory and diagnostic runs at S

| Run | Where | Run id and URL | Conclusion | Result |
| --- | --- | --- | --- | --- |
| PT-B01 (`tenant_x`, `dup_x`, R15 node, `trace_x`) | CI `pt_b01` | 49551261016, https://github.com/jakbuczarnecki/intergrax/actions/runs/49551261016 | success (job 152565906088) | 213, 44, 1 and 743 passed; none failed |
| PT-B02 S03 (`harness_01`) | CI `pt_b02` | 49551268355, https://github.com/jakbuczarnecki/intergrax/actions/runs/49551268355 | success (job 152565926008) | 127 passed |
| PT-V03 (`harness_01`, `ebh_5`) | CI `pt_v03` | 49551275655, https://github.com/jakbuczarnecki/intergrax/actions/runs/49551275655 | **failure** (job 152565956344) | `harness_01` 127 passed; `ebh_5` 1 failed, 247 passed |
| Diagnostics full | CI `diagnostics_full` | 49551332791, https://github.com/jakbuczarnecki/intergrax/actions/runs/49551332791 | **failure** (job 152566158321, 13:29 to 15:30 UTC) | the step `Full diagnostics qualification (single pytest invocation)` hit its 120 minute step limit (`The action ... has timed out after 120 minutes`); no pytest summary and no JUnit result were written, so no node verdict exists. The run is not PASS evidence |
| PT-V02 C-1, whole C-2 module, C-3 | local, exit 0 | n/a | pass | `uv run --extra mcp pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py -q --tb=short`: 49 passed. Log SHA-256 `fc044d0220ed4e4c3a6b2a95e18cb87202f1feb8c2a5e67d50abeb87a0907c20` |
| PT-V04 runner | local, exit 0 | n/a | pass | `uv run python scripts/qualification/run_pt_v04_s1_baseline.py`: `complete: true`; F10 `--check` exit 0 (no longer STALE); pytest 190 passed; traceability exit 0. Console log SHA-256 `1971ce9c2cd0ea96f452944b8ff1b7f9c5ac1ddad6c9e99bb9dff261a3968bc9`; runner JSON `PT_V04_S1_BASELINE.json` `586b955fdfa86a171a694fa3f05082d39ff6ce2ca58f0303dfa73f96e05b3f8c`; pytest stdout `a805f8817ed4cc0537a44a3e67c674d346e75ee34f28f9497e54ae6157978900` |
| PT-V05 wave | local, exit 1 | n/a | fail | `uv run python -m scripts.enterprise_audit.run_qual_wave --profile pre-qual --log-dir .tmp/proof/p60/qual-wave` through `igx_bounded` (1416 s): `l1` 342 passed, `l2` 42 passed, `semantic_acceptance` 66 passed, 3 failed; later stages not run. Report SHA-256 `a8ca8393cc60b730946c5ec4a73d2f04463ed12d83d0b22f6647c9d07ca44f2d`; launcher log `67f30e67b8cdcec62bea4a63883db41ae23ff0d2b02b9fc019ee0851d3f70b3e` |
| PT-V05 failing nodes | local, exit 1 | n/a | fail | `ENT_AUDIT_X_SEMANTIC=1 uv run pytest tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_prd_01.py tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_prd_02.py tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_reg_03.py -m ent_semantic_gate -q --tb=line -rf`: 3 failed (log SHA-256 `2196afc1262cef4ce1ed31a7bdcedf097e4025c7ba342681709ecbd8c42f7613`) |

### Classification of every red at S

| Red | Where | Cause | Class | Owner | Register row |
| --- | --- | --- | --- | --- | --- |
| `tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py::test_ebh5_proof_sqlite_closed_world_accountability` (`assert 54 == 53`) | `pt_v03` run 49551275655 | the test pins `SQLITE_TOUCHPOINT_COUNT == 53`; the live count is 54, so the pin is stale or a SQLite touchpoint was added without it. Not analysed further here (no product change) | **new, not in the register** | AFS-W3-22 (AFS-W2-05 rule: a red without an ENV or OUT class maps to AFS-W3-22) | none; a row is the register owner's edit (the register gate hard-codes the row count) |
| `test_ent_a_ent_a_prd_01.py`, `..._prd_02.py`, `..._reg_03.py` semantic gates | PT-V05 local | `ENT-A-PRD-01`, `ENT-A-PRD-02`, `ENT-A-REG-03` exit 1 in the default venv; the register records the same 3 nodes green with the `qdrant-client` extra | known | AFS-W3-22 | KR-42 |
| `diagnostics_full` (`pytest tests/unit/runtime/diagnostics`), run 49551332791 | CI step timeout at 120 minutes, no node ids | not determinable; no node ran to a verdict in the log | unclassified; not a spec-required run (AFS-W2-08 names PT-V02..V05, PT-B01, PT-B02 and the checkpoint pair) | AFS-W3-22 (per-node triage needs a run that finishes) | none |
| expected red KR-08 (ACT-N11) | not observed | `governance-fast` and the `full` gate are green at S | n/a | AFS-W4-02 | KR-08 |

PT-V03 fails at S on one node that has no register row, and `diagnostics_full` timed out; it is assigned to AFS-W3-22 here, and no product or test code was changed. `harness_01` is green.

### Status at S

- **Checkpoint verification:** green (both runs).
- **PT-V02:** green at S. **PT-V04:** complete and green at S (KR-09 and KR-10 no longer reproduce).
- **PT-B01 and PT-B02 directory runs:** green at S. The other manifest rows were not repeated at S; PT-B01 R04 and R17 were not re-run.
- **PT-V03:** red at S (`ebh_5`, one node, above). Not a PASS.
- **PT-V05:** red at `semantic_acceptance` (KR-42); stages after it not run; the AR-13 definition is still open. Not a PASS.
- **`diagnostics_full`:** timed out at S (above); no result. It is outside the specification's required set.
- **AFS-W2-08 stays open;** no acceptance and no qualification status change is claimed, and AFS-G2-01 stays blocked.
- **Note 2026-12-15:** history as recorded at S. PR #2101 (`01dbb1a3e`) later fixed the PT-V03 `ebh_5` count. Section 3i holds the acceptance check; its conclusion is that acceptance is NOT met (criterion 4), consistent with this line.

## 3i. Acceptance check 2026-12-15

Checked against the four AFS-W2-08 acceptance criteria in `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. Diagnostic SHA S = `540e7c50e`; the check was made on `development` at `01dbb1a3e` (includes PR #2101). No new qualification run was made for this section except the observation under criterion 2. Spec scope line: "diagnostic verification runs V02-V05; baseline runs B01/B02 ... PT-V06 ... is withdrawn".

**1. All runs are recorded: met as a record.** Section 3h records the checkpoint pair, PT-B01, PT-B02 S03, PT-V03, PT-V02, PT-V04 and PT-V05 with run ids or commands, SHA and result. PT-V05 is recorded red (local `run_qual_wave`, exit 1; `semantic_acceptance` 3 failed, later stages not run). PT-V06 is withdrawn by the specification. `diagnostics_full` (run 49551332791, timeout at 120 minutes, no node verdict) is outside the specification scope quoted above (V02-V05, B01/B02); it is recorded in 3h and not rerun. "Recorded" does not mean "green": PT-V05 is not a PASS.

**2. 0 unassigned failures: met as to assignment.**
- **PT-V03 `ebh_5` (`assert 54 == 53`):** assigned to AFS-W2-08-P61 and fixed by PR #2101, merge `01dbb1a3e`; the PR records a local result of 24 passed (`test_ebh_5_proof_integrity_gates.py`, `test_ebh_5_l2_integrity_gates.py`). No `pt_v03` workflow run exists at or after `01dbb1a3e`: `gh run list --workflow unit-tests.yml --branch development` shows at that SHA only the `push` run 49579662740 and `pull_request` run 49579683213 (both success), not a `pt_v03` dispatch. No rerun of PT-V03 in Actions is claimed.
- **PT-V05 `ENT-A-PRD-01`, `ENT-A-PRD-02`, `ENT-A-REG-03`:** the 3 nodes are covered by register row KR-42 (`known_red_register.v1.json`): `disposition` "FIX", `red_class` "FIXED", `status` "FIXED", `afs_task` "AFS-W3-22", `owner_node` "AFS-W3-22". The row's `evidence` reads: each gate runs `scripts/gates/check_application_production_gates.py`, which exits 1: applications `local_workspace` and `research` are not production_ready (health overall 0.89 below 0.9, blockers present) and `wire` fails with `Qdrant integration requires qdrant-client`. Its `class_basis`: "all 3 registered nodes green at 68e4100e7 with the qdrant-client extra the gate needs (3 passed, exit 0)". No claim is made here about the cause beyond the row.
- **Observation, not a FIXED proof:** at `01dbb1a3e`, in an isolated worktree env made with `uv sync --extra vector-qdrant`, `ENT_AUDIT_X_SEMANTIC=1 .venv/Scripts/python -m pytest tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_prd_01.py tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_prd_02.py tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_reg_03.py -m ent_semantic_gate -q --tb=line -rf` gave 3 passed, exit 0, 710 s. A `run_qual_wave` rerun was stopped on the Operator's order and gave no result (a first attempt failed in `l1` because its worktree directory had been removed during the run; that result is void).
- **`diagnostics_full`:** assigned to AFS-W3-22 in 3h; not a specification-required run.

**3. Checkpoint verification green at S: met.** `push` run 49549288480 (`governance-fast`: 4904 tests, 0 failures, 0 errors) and `ci full @ S` run 49551325724 (every job green), both with `headSha` = S (section 3h).

**4. PT-V04, PT-B01 and PT-B02 complete: NOT met.** What 3h records:
- **PT-V04:** runner `complete: true` at S, F10 `--check` exit 0, pytest 190 passed, traceability exit 0. Complete at S.
- **PT-B01:** only R08, R15 (`dup_x` and replay node) and R16 ran at S (run 49551261016, green). 3h states: "The other manifest rows were not repeated at S; PT-B01 R04 and R17 were not re-run." The last recorded R04 result is exit 1 with 5 failures (KR-34 to KR-37, now FIXED in the register; no run at S or later confirms it), and the last recorded R17 result is exit 1 (F10 STALE, KR-09); 3h's PT-V04 runner ran the same F10 `--check` at S with exit 0, but that is not a PT-B01 R17 row run.
- **PT-B02:** only S03 ran at S (run 49551268355, 127 passed). The rows S01 and S02 were not repeated at S.
- So the B01 and B02 runs at S are the directory runs only; the remaining manifest rows rest on earlier SHAs (sections 1, 3a to 3f).

**Conclusion: NOT met: criterion 4. PT-B01 (rows R00 to R07, R09 to R14, R17, R20 to R25) and PT-B02 (S01, S02) are not recorded at S, and R04 and R17 have no green run recorded. Criteria 1 to 3 are met as stated above. AFS-W2-08 acceptance is not met and AFS-G2-01 stays blocked.** (History as checked on 2026-12-15. Section 3j records the rows at `01dbb1a3e`; section 3k holds the current evaluation of criterion 4.)

## 3j. Completion at G2 candidate 01dbb1a3e

Recorded 2026-12-15. Candidate SHA `01dbb1a3ee2b84b9983156ad61d0847c0a9f1c8a` (`development` head, includes PR #2101). This section records the runs at the candidate; it does not evaluate criterion 4. Criterion 4 of AFS-W2-08 ("PT-V04, PT-B01, PT-B02 complete before AFS-G2-01") is read with the runner's own definition: PT-V04 is complete only when `run_pt_v04_s1_baseline.py` reports `complete: true` (every component passed, tree and head unchanged), and PT-B01 and PT-B02 are complete only when every manifest row exits 0. Section 3k evaluates criterion 4. Local rows ran sequentially, without `-n`, in a worktree at the candidate SHA, with one env made by `uv run --extra mcp --extra llm-langchain-ollama --extra vector-qdrant` (extras that rows R04, R06, R10 and R24 need); each command is the manifest command with the leading `python` run through `uv run` and that env. The overlay probes for R04, R24 and R25 were copied from `scripts/qualification/campaign_b_w2_alpha` to `.tmp/campaign-b-overlay`. Logs are under `.tmp/proof/g2/` (not committed); the digest column is the first 16 hex digits of each log's SHA-256.

### CI runs at the candidate

| Run | Id | Conclusion |
| --- | --- | --- |
| `ci pt_b01 @ 01dbb1a3e` (R08, R15, R16) | 49584855820 | success |
| `ci pt_b02 @ 01dbb1a3e` (S03) | 49584862054 | success |
| `ci full @ 01dbb1a3e`, attempt 1 | 49584713137 | failure: job `gate-tests-shard (runtime)`, 1 failed, 8041 passed, 3 skipped; node `tests/unit/runtime/resilience/test_dependency_attempt_execution_boundary.py::test_ba_f12_exactly_one_release_when_cleanup_claims_before_sync_grant` (`assert 0 == 1`) |
| `ci full @ 01dbb1a3e`, attempt 2 (failed job re-run) | 49584713137 | success (headSha = candidate) |
| `push` Regression gate at the candidate | 49579662740 | success |

The same node passed in `ci full` 49551325724 at `540e7c50e`. `ci full` is a G2-01 condition, not a criterion 4 condition; it informs G2 only. Attempt 1 is red and attempt 2 is green on the same SHA; the node is listed as candidate deferred finding DF-006 (flaky concurrency test).

### Local rows (all rows not covered by `pt_b01` / `pt_b02`) and PT-V04

| Row | Manifest command | Exit | Result | Log digest |
| --- | --- | ---: | --- | --- |
| R00 | `python scripts/governance/verify_arch_freeze_plan_traceability.py` | 0 | FRZ=225 families=26 PASS=116 (plain 108) OPEN=109 WBS=54 (historical 54 + extension 0) fin | `d4690964bdab9dcd` |
| R01a | `python scripts/governance/verify_rw_plan_phase_check3.py` | 0 |  | `2b7a63bfbf1aaf4c` |
| R01b | `python scripts/maintenance/check_agent_registry_bypass.py` | 0 | check_agent_registry_bypass: OK | `3f038c452ed8949b` |
| R02 | `python -m pytest tests/unit/governance/test_arch_freeze_plan_traceability.py -q --tb=line` | 0 | 242 passed in 17.58s | `684775862a9ba0de` |
| R03 | `python scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/session/w2-recovery-01/b1/closed-world` | 0 |  | `04b03677a7f39550` |
| R04 | `python -m pytest .tmp/campaign-b-overlay/probes/pp_ten.py -q --tb=line` | 0 | 14 passed, 1 warning in 30.66s | `d409c08e9d9adaeb` |
| R05 | `python scripts/governance/lint_iiac_closure_regex.py` | 0 |  | `54e76ff0edb60a78` |
| R06 | `python -m pytest tests/unit/applications/test_mcp_identity_mode_fail_closed.py tests/unit/applications/test_mcp_rc_audit_corrections.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py -q --tb=line` | 0 | 92 passed, 28 warnings in 38.50s | `06b2d202b4300446` |
| R07 | `python -m pytest tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q02_restart_resume_closed_world_parity tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q10_semantic_owner_discovery_exact_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q03_configured_execution_paths_closed_world_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q13_semantic_owner_duplicate_matrix -q --tb=line` | 0 | 4 passed in 20.09s | `c4e2535896acb4df` |
| R09 | `python -m pytest tests/qualification/tenant_x/test_tenant_x_p0_fast.py -q --tb=line` | 0 | 64 passed in 0.61s | `4f46c3502f824a18` |
| R10 | `python -m pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py tests/unit/runtime/nexus/tools/test_tool_life_x_p6_terminal_classification_symmetry.py -q --tb=line` | 0 | 58 passed, 8 warnings in 28.34s | `ac0d8430e3162d95` |
| R11 | `python -m pytest tests/qualification/trace_x/test_trace_x_p0_baseline.py -q --tb=line` | 0 | 48 passed in 16.98s | `280608d489a489be` |
| R12 | `python -m pytest tests/integration/decision_system/test_concurrent_finalization.py -q --tb=line` | 0 | 1 passed in 2.09s | `edfbe512ab594379` |
| R13 | `python -m pytest tests/qualification/ent_audit_x/unit/test_od_ent_02_verifiers.py tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py tests/unit/governance/test_iiac_negative_guards.py::test_n09_implementer_must_not_publish_unbound_pass_records -q --tb=line` | 0 | 39 passed in 8.96s | `8b4f6d72bbb24749` |
| R14 | `python -m pytest tests/qualification/state_x/test_state_x_p0_baseline.py -q --tb=line` | 0 | 37 passed in 1.18s | `fa0a837f1e2ccaef` |
| R17 | `python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` | 1 | STALE | `69869d5af939fc2b` |
| R20 | `python scripts/governance/verify_rw_plan_phase_check3.py` | 0 |  | `2b7a63bfbf1aaf4c` |
| R21 | `python scripts/governance/verify_arch_freeze_plan_traceability.py` | 0 | FRZ=225 families=26 PASS=116 (plain 108) OPEN=109 WBS=54 (historical 54 + extension 0) fin | `9c974b844cda6cc7` |
| R22 | `python -m pytest tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q --tb=line` | 0 | 8 passed in 4.27s | `38cec00570d17d35` |
| R23 | `python scripts/docs/check_docs_domain_pairs.py` | 0 | check_docs_domain_pairs: OK (23 domain pairs; 10 additional domain pairs; 8 feature pairs) | `c4a9673aefb02111` |
| R24 | `python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=line` | 0 | 8 passed, 2 skipped in 15.95s | `4ab208e83a4d2e9e` |
| R25 | `python -I .tmp/campaign-b-overlay/scripts/r25_impact12.py .tmp/campaign-b-overlay/r25-out` | 0 | R25c_SUMMARY exit0=12 nonzero=0 [] | `25c96721c0462b92` |
| S01 | `python -m pytest tests/unit/architecture/test_ebh_2d_d_application_contract_surface_recertification.py::test_whole_surface_forbids_contract_to_implementation_edges -q --tb=line` | 0 | 1 passed in 3.66s | `d0c08932d9df9cb3` |
| S02 | `python -m pytest tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py -q --tb=line` | 0 | 9 passed in 0.90s | `b8d15e9d934da2dc` |
| PT-V04 | `python scripts/qualification/run_pt_v04_s1_baseline.py` | 1 | complete: false (F10_check exit 1 STALE; pytest 190 passed; traceability exit 0) | `d5043b2b88f1160c` |

All 24 rows and PT-V04 ran to the end; 23 of the 25 exit 0 (R17 and PT-V04 exit 1). R24 had 2 skips (`google.genai` absent, extra `llm-gemini` not installed).

### Failures and classification

R17 and the PT-V04 component `F10_check` are the same command (`render_ebh7_f10_normative_matrix.py --check`): exit 1, output exactly `STALE` (stdout SHA-256 `69869d5af939fc2bbd7bbfeeff469ecfaf3f82b8179e8f8eea0bfecd9b6fc434`, stderr empty). The command prints no artifact name or pin, so the output does not say what is stale or against what. PT-V04 runner JSON `PT_V04_S1_BASELINE.json` (SHA-256 `5707cb5bbd9c63a1ce2e33566dac4564f1385759d2e420958879451b7332e06e`, `execution_sha` = candidate): `complete: false`; the pytest component passed (190 passed, exit 0) and traceability exited 0.

- **Classification:** register row KR-09 (`known_red_register.v1.json`, "EBH-7 identity gate and F10 classifier"), `afs_task` AFS-W3-22, `owner_node` PT-Q11, whose row records the F10 `--check` printing `STALE` (exit 1) at `4cc2afcb9` and `e568efca3`. The row is marked FIXED (green in GHA run 49549403947 with `IN SYNC`) and `measured_red_count` 0. The same symptom reproduces at the candidate, so the row's FIXED state is contradicted at this SHA. The root cause was not investigated.
- No other failure occurred in the local rows. The CI failure above is DF-006 and belongs to `ci full`, not to criterion 4.

### Status at the candidate (superseded by section 3k)

- **PT-V04:** not complete at the candidate (`complete: false`, `F10_check` exit 1).
- **PT-B01:** `pt_b01` run 49584855820 (R08, R15, R16) and local rows R00, R01a, R01b, R02, R03, R04, R05, R06, R07, R09, R10, R11, R12, R13, R14 and R17 are recorded with exit codes; R17 is the only red.
- **PT-B02:** `pt_b02` run 49584862054 (S03) and local rows R20 to R25, S01 and S02 are recorded; all exit 0.
- Both failures (R17 and the PT-V04 F10 component) are the same command, and AFS-W3-22 owns them (KR-09).

**Conclusion: criterion 4 was NOT met at `01dbb1a3e`.** R17 and PT-V04 are red there. The repair is in section 3k. The deferred findings register records the flaky `ci full` node as DF-006 and the KR-09 FIXED contradiction as DF-007.

## 3k. Re-measurement at `69278d769` after the EBH-7 re-pin (criterion 4)

Recorded 2026-12-15. SHA `69278d769b7dfd62fef11b5f2d2539150fec06cc` (`development`, merge of PR #2107), tree `48c429dd6c4a8c68ea4a185477cedf71a5a8e3f4`.

**Cause of F10 `STALE` and the fix.** PR #2101 changed `tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py`, which landed after the EBH-7 pin S `c8a23ad9e`. The EBH-7 executable-tree identity check (`verify_ebh7_p03_immutable_evidence.py`) therefore failed, and the F10 renderer printed `STALE`. PR #2107 (AFS-W3-22-P3, item AFS-W2-08-P62) re-pinned the EBH-7 replay record to S `40188ce35`, as #2096 and #2088 did. The identity allowlist was not widened, and the replay status stays PENDING.

The diff from `01dbb1a3e` to `69278d769` touches only:
- the EBH-7 F10, audit, ladder and replay records, plus `tests/qualification/ebh_7/_constants.py` (PR #2107);
- `arch_freeze_b1_mandatory_dispositions.json` (PR #2104, three re-keyed entries);
- `ARCH_FREEZE_DEFERRED_FINDINGS.md`.

R03, R17 and PT-V04 read these files and were re-run at `69278d769`. The other rows were not re-run; their results stand as recorded at `01dbb1a3e` in section 3j.

| Row | Command | Exit | Result | Evidence (SHA-256, first 16 hex) |
| --- | --- | ---: | --- | --- |
| R17 | `uv run python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` | 0 | `IN SYNC` | log `ee37b121f9696abd` |
| PT-V04 | `uv run python scripts/qualification/run_pt_v04_s1_baseline.py` | 0 | `complete: true`, `tracked_tree_unchanged: true`, `head_unchanged: true`, `execution_sha` = `69278d769` | runner JSON `99283aa048bb5337`, log `d7e28a5ef52fb2b2` |
| R03 | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/session/w2-recovery-03/b1/closed-world` | 0 | `ok: true`, `strict_pass: true` | log `706287ae196d282d` |

At the re-pin commit `c57528eb6`, before the merge, the following were also green: `verify_ebh7_p03_immutable_evidence.py` modes identity, manifest-pins and working-tree (PASS), and targeted `tests/qualification/ebh_7` (77 passed, 1 skipped; the skipped test needs gitignored local staging). Logs stay local under `.tmp/`, as in sections 3h and 3j. The digests above bind them, and each run can be repeated from its command at the SHA.

### Criterion 4 evaluation

- **PT-V04:** complete. `complete: true` at `69278d769`.
- **PT-B01:** complete. Every row exits 0: `pt_b01` run 49584855820 (R08, R15, R16, success); local rows R00 to R07 and R09 to R14 at `01dbb1a3e` (section 3j); R03 again and R17 at `69278d769` (above).
- **PT-B02:** complete. Every row exits 0: `pt_b02` run 49584862054 (S03, success); local rows R20 to R25, S01 and S02 at `01dbb1a3e` (section 3j).
- **Failures:** none open in criterion 4. KR-09's symptom at `01dbb1a3e` is repaired by PR #2107.

**Conclusion: AFS-W2-08 criteria 1 to 4 are met.**
- Criterion 1: section 3i, plus sections 3j and 3k.
- Criterion 2: section 3i; the R17 and PT-V04 failures are fixed by PR #2107.
- Criterion 3: section 3h, checkpoint verification green at S `540e7c50e`.
- Criterion 4: this section.

Nothing in this section claims any status for PT-V03, PT-V05 or G2. Their records stay as in sections 3h and 3i.

## 4. Gate

AFS-G2-01 remains blocked until PT-B01/B02 complete via AFS-W2-08 (and PT-V04, per the specification's pre-G2 condition). The earlier settled diagnostic record (`CAMPAIGN_B_DIAGNOSTIC_ACCEPTANCE_RECORD.md`, baseline `7960ae7f6`) does not substitute for these runs.
