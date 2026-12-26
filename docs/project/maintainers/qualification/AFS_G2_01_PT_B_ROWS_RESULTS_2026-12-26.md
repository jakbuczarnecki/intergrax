# AFS-G2-01 evidence: PT-B01 / PT-B02 rows outside the CI profiles

Filed by AFS-W7-05-P260. Evidence only; it declares no PASS. The text after the rule is a copy of the
AFS-W7-05-P256 results file (source sha256 `42c72c55e1168c6f5b83ea5fe5bdb04eec740c90b366691937b5b20135a20cd0`). The logs are not in the repository;
their sha256 values are in the table.

---

# AFS-W7-05-P256: PT-B01 / PT-B02 rows outside the CI profiles

HEAD: `f80f04b6e2f3fa568d88cab9bd67560113ca8f0d` (origin/development). Held-path freeze check at HEAD: exit 0, 0 held paths changed since `75879377930b61c29c420ae3ab7aad2db47abc4e`, 0 without a valid exception.

Each row ran once, sequentially, no xdist. Pytest rows have `--basetemp D:/w4a/p256/<row>` added (long worktree path). R06 and R10 ran last, with `--extra mcp`. Commands are the manifest commands (`scripts/qualification/campaign_b_w2_manifest.v1.json`) run through `uv run`; R10 therefore has four files. `igx_goal test-claim` / `test-record` were not used (no goal id in the brief). Logs: `.tmp/session/p256/`.

| Row | Exact command | HEAD | Exit | passed/failed/skipped | Last output line (script rows) | Log | Log SHA-256 |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| R00 | `uv run python scripts/governance/verify_arch_freeze_plan_traceability.py` | `f80f04b6e2` | 0 | n/a (script) | [INFO] FIND-PROD-REACH-DEFERRED: historical, superseded by the B1 chain (not a blocker) | `.tmp/session/p256/R00.log` | `de1f3f0f7035e082ee63a45620429e67868cf89efb646cfe1839a3013fac7551` |
| R01a | `uv run python scripts/governance/verify_rw_plan_phase_check3.py` | `f80f04b6e2` | 0 | n/a (script) | RW_PLAN_AUDIT=NOT_PERFORMED; CHECK3_STRUCTURE_GREEN=YES | `.tmp/session/p256/R01a.log` | `2b7a63bfbf1aaf4c521d2890f808ac4e318bfc9470ccfec21529eef403b78e89` |
| R01b | `uv run python scripts/maintenance/check_agent_registry_bypass.py` | `f80f04b6e2` | 0 | n/a (script) | check_agent_registry_bypass: OK | `.tmp/session/p256/R01b.log` | `3f038c452ed8949b7ab384bd6c0792b9ff4f2357d17f765cef063776dddf1e7d` |
| R02 | `uv run python -m pytest tests/unit/governance/test_arch_freeze_plan_traceability.py -q --tb=line --basetemp D:/w4a/p256/R02` | `f80f04b6e2` | 0 | 257/0/0 |  | `.tmp/session/p256/R02.log` | `13e2dd7a06aa11e10e4209f2cafa066c3dbcf0a99a93929666a4e013f457361b` |
| R03 | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/session/w2-recovery-01/b1/closed-world` | `f80f04b6e2` | 0 | n/a (script) | {"ok": true, "execution_sha": "f80f04b6e2f3fa568d88cab9bd67560113ca8f0d", "strict_pass": true, "PRODUCTION_ELIGIBLE_UNVERIFIED": 8702, "LAB_ONLY": 675, "PRODUCTION_EFFECTIVE": 12} | `.tmp/session/p256/R03.log` | `1d27d998145e88fd28c22b494192ccb60d84afc0b4f7e8b7966bf9688a6a2809` |
| R05 | `uv run python scripts/governance/lint_iiac_closure_regex.py` | `f80f04b6e2` | 0 | n/a (script) | scanned 15 file(s), 0 match(es) | `.tmp/session/p256/R05.log` | `e0fa91f8b0992da6e497857f91952c94ee19e19f25a83e952e2c978e4406262a` |
| R06 | `uv run --extra mcp python -m pytest tests/unit/applications/test_mcp_identity_mode_fail_closed.py tests/unit/applications/test_mcp_rc_audit_corrections.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py -q --tb=line --basetemp D:/w4a/p256/R06` | `f80f04b6e2` | 0 | 92/0/0 |  | `.tmp/session/p256/R06.log` | `4fb2297cd3a020ef17927f45ea17e15a53ea8aace9a92f81fc0e8f6a3d702a76` |
| R07 | `uv run python -m pytest tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q02_restart_resume_closed_world_parity tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q10_semantic_owner_discovery_exact_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q03_configured_execution_paths_closed_world_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q13_semantic_owner_duplicate_matrix -q --tb=line --basetemp D:/w4a/p256/R07` | `f80f04b6e2` | 0 | 4/0/0 |  | `.tmp/session/p256/R07.log` | `4d987de77968493ab9b33f8088490b98d8d720a40e2a134ef357c7f180c59ee6` |
| R09 | `uv run python -m pytest tests/qualification/tenant_x/test_tenant_x_p0_fast.py -q --tb=line --basetemp D:/w4a/p256/R09` | `f80f04b6e2` | 0 | 64/0/0 |  | `.tmp/session/p256/R09.log` | `774ec804afd3829cc8154deb28f2a8c131de6309b7bcb3cc899033e9c369072d` |
| R10 | `uv run --extra mcp python -m pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py tests/unit/runtime/nexus/tools/test_tool_life_x_p6_terminal_classification_symmetry.py -q --tb=line --basetemp D:/w4a/p256/R10` | `f80f04b6e2` | 0 | 58/0/0 |  | `.tmp/session/p256/R10.log` | `c4fd94d2a237ab9f7a3f0f411acd3d5257bbf449cd7b67a2c9ffb2647754a2dd` |
| R11 | `uv run python -m pytest tests/qualification/trace_x/test_trace_x_p0_baseline.py -q --tb=line --basetemp D:/w4a/p256/R11` | `f80f04b6e2` | 0 | 48/0/0 |  | `.tmp/session/p256/R11.log` | `750903b27df92984cf9cfcf80c1052080f5168c751fd83db9140572004c53598` |
| R12 | `uv run python -m pytest tests/integration/decision_system/test_concurrent_finalization.py -q --tb=line --basetemp D:/w4a/p256/R12` | `f80f04b6e2` | 0 | 1/0/0 |  | `.tmp/session/p256/R12.log` | `951021ecca1977cc9a700a0c396457e710fa58d60a69ddd5466ac116b5d75334` |
| R13 | `uv run python -m pytest tests/qualification/ent_audit_x/unit/test_od_ent_02_verifiers.py tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py tests/unit/governance/test_iiac_negative_guards.py::test_n09_implementer_must_not_publish_unbound_pass_records -q --tb=line --basetemp D:/w4a/p256/R13` | `f80f04b6e2` | 0 | 39/0/0 |  | `.tmp/session/p256/R13.log` | `c4461fc89fca07676be2507624b2fd09a42156f1ac0823a8dc43fa9b97f4cbec` |
| R14 | `uv run python -m pytest tests/qualification/state_x/test_state_x_p0_baseline.py -q --tb=line --basetemp D:/w4a/p256/R14` | `f80f04b6e2` | 0 | 37/0/0 |  | `.tmp/session/p256/R14.log` | `233ce57efaf53536e678c712ca23b88ff0eee09eb238da174f361438d39a9c2d` |
| R17 | `uv run python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` | `f80f04b6e2` | 1 | n/a (script) | STALE | `.tmp/session/p256/R17.log` | `69869d5af939fc2bbd7bbfeeff469ecfaf3f82b8179e8f8eea0bfecd9b6fc434` |
| R20 | `uv run python scripts/governance/verify_rw_plan_phase_check3.py` | `f80f04b6e2` | 0 | n/a (script) | RW_PLAN_AUDIT=NOT_PERFORMED; CHECK3_STRUCTURE_GREEN=YES | `.tmp/session/p256/R20.log` | `2b7a63bfbf1aaf4c521d2890f808ac4e318bfc9470ccfec21529eef403b78e89` |
| R21 | `uv run python scripts/governance/verify_arch_freeze_plan_traceability.py` | `f80f04b6e2` | 0 | n/a (script) | [INFO] FIND-PROD-REACH-DEFERRED: historical, superseded by the B1 chain (not a blocker) | `.tmp/session/p256/R21.log` | `de1f3f0f7035e082ee63a45620429e67868cf89efb646cfe1839a3013fac7551` |
| R22 | `uv run python -m pytest tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q --tb=line --basetemp D:/w4a/p256/R22` | `f80f04b6e2` | 0 | 8/0/0 |  | `.tmp/session/p256/R22.log` | `e97954190fb8345c57bb61e0459a6e00dac3599a5cde87f02f31d70f17a2a0ba` |
| R23 | `uv run python scripts/docs/check_docs_domain_pairs.py` | `f80f04b6e2` | 0 | n/a (script) | check_docs_domain_pairs: OK (23 domain pairs; 10 additional domain pairs; 8 feature pairs) | `.tmp/session/p256/R23.log` | `c4a9673aefb02111a1e8d67b22846f2e2cce7a4b9b4e68efb55bcb3b43050e9e` |
| S01 | `uv run python -m pytest tests/unit/architecture/test_ebh_2d_d_application_contract_surface_recertification.py::test_whole_surface_forbids_contract_to_implementation_edges -q --tb=line --basetemp D:/w4a/p256/S01` | `f80f04b6e2` | 0 | 1/0/0 |  | `.tmp/session/p256/S01.log` | `86018201d37270b660c9e3f3dae3ffee7c81159fd9b46417fae06ac736c99e1f` |
| S02 | `uv run python -m pytest tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py -q --tb=line --basetemp D:/w4a/p256/S02` | `f80f04b6e2` | 0 | 9/0/0 |  | `.tmp/session/p256/S02.log` | `14a77f27431217cbebfd4db9f74a3f0fcde033fba27c13f6d74895df7357d4a6` |

## NOT RUN

| Row | Command (manifest) | Reason |
| --- | --- | --- |
| R04 | `python -m pytest .tmp/campaign-b-overlay/probes/pp_ten.py -q --tb=line` | NOT RUN: needs the overlay probe pack and a `/_wt/` worktree path (and the `llm-langchain-ollama` extra) |
| R24 | `python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=line` | NOT RUN: needs the overlay probe and the `llm-langchain-ollama` extra |
| R25 | `python -I .tmp/campaign-b-overlay/scripts/r25_impact12.py .tmp/campaign-b-overlay/r25-out` | NOT RUN: needs the overlay script under `.tmp/campaign-b-overlay` |

Rows R08, R15, R16 and S03 are covered by the CI profiles `pt_b01` / `pt_b02` and were outside this item.
