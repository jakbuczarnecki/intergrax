# AFS-W2-08 diagnostic runs record (PARTIAL)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-08).

**Status: PARTIAL. AFS-W2-08 is NOT complete. No acceptance is claimed.** Several required runs are NOT-RUN (section 3). PT-V04, PT-B01 and PT-B02 are not complete.

- **Execution SHA:** `5eb10df00618bea26e2d68900f7263032d2aca4b` (`origin/development`), clean worktree, recorded 2026-12-10. Diagnostic, non-certifying (C-RUN).
- **Venv:** fresh `uv` default sync. Runs written with `--extra mcp` add the `mcp` extra to the local venv only.
- **Logs:** under `.tmp/proof/afs-w2-08/<run>/` (paths below), cited by SHA-256 and not committed.
- **Known-red register:** `arch_freeze_program/known_red_register.v1.json`.

## 1. Executed runs

Every command is written out in full. All run from the worktree root. Digest is SHA-256 of the cited log file.

### PT-V02 and PT-V04

| Run | Full command | Exit | Log (under `.tmp/proof/afs-w2-08/`) | SHA-256 |
| --- | --- | ---: | --- | --- |
| PT-V02, default venv | `uv run pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py::test_f3_streamable_http_parent_cancel_during_catalog_child` | 4 | `pt-v02/run.log` | `927da7860eb485821ece5d81567c89971c263bff221250087f5cb9515f1dbc8a` |
| PT-V02, `--extra mcp` | `uv run --extra mcp pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py::test_f3_streamable_http_parent_cancel_during_catalog_child` | 0 | `pt-v02/run_mcp_extra.log` | `f4fccd7578a936244519a12bf1750f38237e5e9b985368aeb01c9eecccb567fc` |
| PT-V04 runner | `uv run python scripts/qualification/run_pt_v04_s1_baseline.py` | 1 | `pt-v04/run.log` | `eaa0c0bb9f922a19e6bbe3954d0c83ffe399f16a7566ea0cd683687545bb0446` |
| PT-V04 runner JSON (`complete: false`) | written by the runner | - | `pt-v04/PT_V04_S1_BASELINE.json` | `64904d895f5dca10e2ca9195669adc9db05f223550f6ccc2464f33b98e8094cb` |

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

Outcomes: R06 and R10 exit 2 (`fastmcp` missing), R17 exit 1 (F10 `STALE`); every other case exit 0. R04 exit 0 is 13 skipped (`langchain_core` missing), not a measured pass. R24 is 6 passed, 4 skipped. Counts: R02 242 passed, R07 4, R09 64, R11 48, R12 1, R13 37, R14 37, R22 8, S01 1, S02 9; R25 `exit0=12 nonzero=0`; R06 with extra 92 passed; R10 with extra 48 passed. R00, R21, R01a, R20, R03, R05, R23 are script checks that reported OK.

## 2. Failure classification

0 unclassified failures; no new KR row. F10 `STALE` (V04, R17) = KR-09. The 3 roadmap_replay_x reds = KR-10. `fastmcp` collection errors (V02, R06, R10) and `langchain_core` skips (R04, R24) = KR-21 (ENV); V02, R06, R10 pass with `--extra mcp`.

## 3. NOT-RUN items (AFS-W2-08 not complete)

Heavy-test mode is an Operator-set process flag; it was not set here.

| Run | Exact command | Status | Reason | Owner and follow-up |
| --- | --- | --- | --- | --- |
| PT-V03 | `uv run pytest tests/qualification/harness_01` | NOT-RUN | whole qualification area (14 test files); needs Operator heavy mode | Operator: heavy-mode run |
| PT-B01 R08 | `uv run python -m pytest tests/qualification/tenant_x -q --tb=line` | NOT-RUN | whole area directory; needs Operator heavy mode | Operator: heavy-mode run |
| PT-B01 R15 | `uv run python -m pytest tests/qualification/dup_x tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_closure_counters_computed -q --tb=line` | NOT-RUN | whole `dup_x` area; needs Operator heavy mode | Operator: heavy-mode run |
| PT-B01 R16 | `uv run python -m pytest tests/qualification/trace_x -q --tb=line` | NOT-RUN | whole area directory; needs Operator heavy mode | Operator: heavy-mode run |
| PT-B02 S03 | `uv run python -m pytest tests/qualification/harness_01 -q --maxfail=3 --tb=line` | NOT-RUN | whole area directory; needs Operator heavy mode | Operator: heavy-mode run |
| PT-V05 | none tracked (WP12: ENT-AUDIT/IIAC small checks, impact-map baseline loop, measured semantic-wrapper run) | NOT-RUN | the measured semantic-wrapper run depends on AR-13, not granted; the impact-map baseline loop has no tracked command | Operator: AR-13 decision, then a V05 run command defined |
| PT-V06 | none (the 115-ticket approval-validator replay) | NOT-RUN | no ticket-approval validator suite or replay command exists at HEAD (`tests/unit/governance/test_ticket_approval_validator.py` is absent) | Spec correction proposal: amend AFS-W2-08 to drop or redefine PT-V06 (Operator decision) |

PT-V05 note: the small ENT-AUDIT/IIAC checks tracked at HEAD are B1 R13 (37 passed). This does not satisfy PT-V05, whose other parts are NOT-RUN.

## 4. Gate

AFS-G2-01 remains blocked until PT-B01/B02 complete via AFS-W2-08 (and PT-V04, per the specification's pre-G2 condition). The earlier settled diagnostic record (`CAMPAIGN_B_DIAGNOSTIC_ACCEPTANCE_RECORD.md`, baseline `7960ae7f6`) does not substitute for these runs.
