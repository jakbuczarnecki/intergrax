
# AFS-W3G-09b: CW-11 live-tree classification (follow-up to AFS_W3G_09_PT_G01_GATE_SET_RECORD.md, PR #1428)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. Branch `afs-w3g-09b-cw11-live-tree`, from `development` at 2c3c6b23f. Logs: `.tmp/session/w3g-09b/` (not committed).

All 228 findings at the base were `FORBIDDEN_TIER_IMPORT`. Grouped by rule and source:

| Rule | Source package | Target | Count | Class |
|---|---|---|---|---|
| agents-import | `intergrax/agents/*` | `intergrax.agents.*` (authoring, persistence, uaep_protocol, ...) | 129 | gate defect (self-import inside Tier-0) |
| agents-import | `intergrax/runtime/*` (Tier-1) | `intergrax.agents.*` | 53 | gate defect (Tier-1 importing Tier-0 is legal) |
| agents-import | `intergrax/harness`, `intergrax/dev_support` | `intergrax.agents.agent_contract` | 2 | gate defect |
| applications-import | `intergrax/cli` | `intergrax.applications.{_shared,contracts}` | 10 | real, open |
| applications-import | `intergrax/harness` | same | 16 | real, open |
| applications-import | `intergrax/scaffold` | same | 15 | real, open |
| applications-import | `intergrax/debug` | `intergrax.applications._shared.harness_{auth,principal}` | 2 | real, open |
| applications-import | `intergrax/agent_distribution/sqlite_stores.py` | `intergrax.applications._shared.registry_projection_descriptor` | 1 | real, open |

Totals: 184 agents-import (129 + 53 + 1 + 1 = 184) (gate defect) + 44 applications-import (real) = 228.

Fixed (gate defect): `forbidden_tier_import_rule` in `testing_support/change_safety/discovery/closed_world.py` treated any `intergrax.agents*` target as the Tier-2 `agents/` package. Only the top-level `agents` package is Tier-2; `intergrax/agents/` is Tier-0 by `_PACKAGE_TIER_RULES`. The rule now checks `top == "agents"` only. Seeded red: `tests/unit/architecture/test_closed_world_tier_gate.py::test_tier_rule_distinguishes_top_level_agents_from_intergrax_agents`.
- RED (old rule): `uv run pytest -q ... -k distinguishes` gave 2 failed, 4 passed.
- GREEN (fixed rule): 6 passed; whole file 16 passed. The `applications-import` and top-level `agents` cases still report, so the gate is not weakened.

Open (not fixed, architecture decision): the 44 Tier-0 to `intergrax.applications` imports (`intergrax/cli`, `harness`, `scaffold`, `debug`, `agent_distribution`). Fixing needs a placement decision (move those packages up to Tier-3, or move the shared helpers and contracts down). Owner: FIND-AF2-01 in `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md` (OPEN; "12 runtime to applications" is already 0 for `intergrax/runtime`; the remainder is these 44) with PT-WA / PT-G01 / PT-S06 as correction nodes. The nine W2-04 gaps are unaffected.

Live-tree result after the change (`uv run python scripts/maintenance/check_closed_world_tier_gate.py`): exit 1, `CW-11: findings=44` (`.tmp/session/w3g-09b/cw_tier_after.log`). Still NOT green. `check_seam_ledger.py` is green (exit 0) and `check_agent_registry_bypass.py` is green (exit 0, already in CI).

CI wiring: not done. The tier gate is red, so it must not be wired. `.github/` is Operator-tier in `governance/merge_policy/protected_paths.yaml` (entry `.github/`), so `check_seam_ledger.py` is not wired here either; wiring it (and the tier gate once its 44 findings close) needs an Operator-merged workflow change.

### Authority check: is `intergrax.applications` a sanctioned Tier-0 package?

Checked after review of PR #1432. Result: no. It is declared Tier-3, so the 44 findings stay open and the rule is not relaxed.

- `intergrax/applications/README.md` line 3: "Tier-3 **application composition engine** - manifests, typed agent bindings, and registry materialization."
- `_PACKAGE_TIER_RULES` in `closed_world.py` classifies `intergrax/applications/` as `tier3` (longest prefix wins over `intergrax/` = `tier0`), mirroring the README.
- `arch_freeze_program/MEP-AF2_v2.1.md` line 69 (SYS-INV-01): "The gate `scripts/maintenance/check_intergrax_no_applications_imports.py` fails: 12 `intergrax/runtime/**` files import `intergrax.applications.*`. The gate is in no CI profile [A4-003 BLOCKER]. Fix: PT-WA (DP-13)." The authority therefore treats `intergrax.applications` imports from lower tiers as violations to fix, not as a Tier-0 peer.
- Same file, section on negative tests (line 403): "an AST gate fixture that imports `intergrax.applications` from Tier-0/1 must fail;". Relaxing the rule would contradict this.
- Gap register row FIND-AF2-01: "12 runtime to `intergrax.applications` imports ... PT-WA; PT-G01; PT-S06 ... OPEN."

The `agents` case differs: `intergrax/agents/` has no Tier-2 declaration and the rule table puts it in Tier-0, so the target-name match was a defect. For `applications` the rule table and README agree on Tier-3, so the match is correct. No facade-removal row was found; the placement decision (relocate the 44 importing Tier-0 modules, or move the shared pieces down) remains open under FIND-AF2-01, PT-WA. `check_intergrax_no_applications_imports.py` exits 0 on the live tree (`.tmp/session/w3g-09b/noapp.log`); it covers the `intergrax/runtime` scope of the original finding, not `cli`, `harness`, `scaffold`, `debug` and `agent_distribution`.

## Placement decision and correction of the 44 (AFS-W3G-09 follow-up)

No record reserves the placement decision to the Operator; the correction follows DP-13 (`docs/project/architecture/PLATFORM_FOUNDATION.md`): neutral Tier-0 contracts, Tier-3 builds, no allowlist.

| Source | Count | Correction |
|---|---|---|
| `intergrax/debug` | 2 | HTTP authentication primitives moved down to `intergrax/http_auth/`. |
| `intergrax/scaffold` | 6 | Neutral helpers moved down (`intergrax/application_runtime_graph.py`, `intergrax/scaffold/{build_deploy_doc,docker_templates}.py`). |
| `intergrax/scaffold` | 9 | `package.json` emission moved to `intergrax/applications/scaffold_support/`, bound to the Tier-0 port `intergrax/scaffold/package_writer.py`. |
| `intergrax/cli` | 10 | `apps`, `envs`, `init`, `doctor diff-app`, `doctor health-app` moved to `intergrax/applications/cli/`, bound to the Tier-0 port `intergrax/cli/command_set.py`. |
| `intergrax/harness` | 16 | `HarnessApplication`, `lab_fastapi`, YAML loader and the external project template moved to `intergrax/applications/harness/`; `intergrax.harness` keeps `ApplicationHost`. |
| `intergrax/agent_distribution` | 1 | The SQLite descriptor store takes the record decoder from Tier-3; the store bundle no longer holds it. |

The two ports are bound by `pyproject.toml` entry points and resolved by `intergrax/core/plugins/first_party.py`, which accepts only the platform distribution and fails closed. The gate rule is unchanged. `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py` also rejects `intergrax.applications` imports from the rest of `intergrax/`, including function-local ones.

Result: `uv run python scripts/maintenance/check_closed_world_tier_gate.py` reports OK (44 findings before, 0 after). Still open: wiring of the tier gate and of `check_seam_ledger.py` into the workflows (`.github/` is Operator-tier, Operator merge needed). FIND-AF2-01 status is unchanged; it closes only by independent acceptance.

## Qualification state of PR #1543

Baseline: `origin/development` at `8794fa531`. The affected list has 168 test files (those that reach a changed or moved module).

### (a) Regressions caused by this change, confirmed against the baseline: 4 tests, all fixed

They pass on the baseline (9 passed, including the six tests of the semantics file) and failed on the branch before the fix.

- `tests/qualification/prod_q/test_prod_q_r1_r7_q_env1_strict_production_import_cycle.py::test_env1_g04_no_alternate_projection_store_authority`
- `tests/unit/applications/architecture/test_npsc3f_runtime_convergence_gate.py::test_npsc3f_lab_fastapi_routes_through_host_execution`
- `tests/unit/applications/_shared/test_obs_diag_x3_universal_spine_adoption.py::test_x3_surface_discovery_matches_qualification_registry`
- `tests/unit/test_runtime_graph_semantics.py` (collection error on the old import path)

No open regression is known.

### (b) Failures that reproduce on the baseline: 16 tests

- `tests/integration/applications/test_unified_execution_entry_j1.py::test_research_run_uses_unified_task_runner`
- `tests/acceptance/dx/test_minimal_stack_ttf_run.py::test_minimal_stack_scaffold_and_http_run_under_60s`
- `tests/unit/applications/architecture/test_gr10_r10_r2_strict_host_decision_policy_adoption.py::test_gr10_r10_r2_missing_generic_production_policy_still_fail_closed`
- `tests/qualification/prod_q/test_prod_q_r1_strict_http_invocation_identity_qualification.py::test_h10_http_strict_post_accept_quote_traverses_reflex_sanctioned_pis_and_provider`
- `tests/unit/applications/test_application_environment_state_lifecycle.py` (2 tests)
- `tests/unit/applications/test_application_host_wiring.py::test_application_host_blocks_agent_selection`
- `tests/unit/applications/test_application_runtime_graphs.py::test_representative_graphs_unchanged[local_workspace_application-expected_direct0]`
- `tests/unit/applications/test_application_startup_guards.py::test_local_workspace_factory_http_only_startup`
- `tests/unit/applications/test_idt_fix_a_authenticated_principal_spine.py::test_idt_r1_t2_metadata_attack_rejected_after_envelope_round_trip`
- `tests/unit/applications/test_idt_fix_c_hitl_approver_provenance.py::test_c6_missing_pause_record_fails_closed`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_authority.py` (4 tests; `ollama` extra not installed locally)
- `tests/unit/runtime/architecture/test_npsc4_1_execution_boundary_hardening_gate.py::test_npsc4_1_forbidden_zones_do_not_start_execution_lifecycle`

### (c) Not run or unclassified: 109 files

`tests/unit/applications/test_application_build_context.py` was reported earlier as a hang. It is not one: 10 passed in 369 s, four materialization tests take 82-105 s each, and one of them took 94.5 s on the baseline.

Unclassified:

- `tests/unit/applications/test_application_dependency_model.py`: stopped by a 90 s per-test limit, no result.
- Passed only in a run where a helper script named `select.py` shadowed the standard module (a defect of the local harness, so not counted): `test_checkpoint_introspection_tenant_fail_closed.py`, `test_harness_auth.py`, `test_mcp_cancel_a_transport_governed_cancel.py`, `test_mcp_catalog_child_execution_qualification.py`, `test_mcp_catalog_cross_loop_ingress_qualification.py` (all in `tests/unit/applications/`), and the passing tests of the runtime graphs, startup guards, IDT-FIX-A and IDT-FIX-C files listed in (b).

Not run, direct importers of a moved module (64):
- `tests/unit/applications/test_mcp_catalog_discovery_qualification.py`
- `tests/unit/applications/test_mcp_catalog_f3_cross_loop_cancel_c_physical_l3.py`
- `tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py`
- `tests/unit/applications/test_mcp_catalog_gate_b_cancel_c_qualification.py`
- `tests/unit/applications/test_mcp_deadline_and_resilience.py`
- `tests/unit/applications/test_mcp_fails_closed_posture_wiring.py`
- `tests/unit/applications/test_mcp_identity_mode_fail_closed.py`
- `tests/unit/applications/test_mcp_rc_audit_corrections.py`
- `tests/unit/applications/test_mcp_trust_a_principal_binding.py`
- `tests/unit/applications/test_nt_ten_red_first_probes.py`
- `tests/unit/applications/test_p6_integration_tool_wiring.py`
- `tests/unit/applications/test_registry_projection_descriptor_contract.py`
- `tests/unit/applications/test_registry_projection_rehydration_architecture_gates.py`
- `tests/unit/applications/test_rw_recovery_durable_cas_projection.py`
- `tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py`
- `tests/unit/applications/test_scaffold_acceptance.py`
- `tests/unit/applications/test_scaffold_application.py`
- `tests/unit/applications/test_scaffold_application_names.py`
- `tests/unit/applications/test_scaffold_product_application.py`
- `tests/unit/applications/test_scaffold_product_lifecycle.py`
- `tests/unit/applications/test_scenario_runtime_baseline.py`
- `tests/unit/applications/test_strict_task_routes_require_principal.py`
- `tests/unit/applications/test_task_control_bypass_closure.py`
- `tests/unit/applications/test_task_control_governed_autonomy.py`
- `tests/unit/applications/test_task_control_governed_cancel.py`
- `tests/unit/applications/test_task_control_governed_resume.py`
- `tests/unit/applications/test_task_control_host_composition.py`
- `tests/unit/applications/test_task_control_policy_authority.py`
- `tests/unit/applications/test_tenant_residuals_fail_closed.py`
- `tests/unit/applications/test_tenant_residuals_lab_scaffold_attestation.py`
- `tests/unit/applications/test_wb_serving_bind_defaults.py`
- `tests/unit/architecture/test_g01_direct_serving_count.py`
- `tests/unit/architecture/test_langgraph_not_required.py`
- `tests/unit/debug/test_default_intake_tenant_binding.py`
- `tests/unit/debug/test_wf_debug_tenant_authority.py`
- `tests/unit/harness/test_harness_application_minimal.py`
- `tests/unit/integrations/test_p2_002_b2_embedding_provider_catalog.py`
- `tests/unit/prompts/storage/test_yaml_loader.py`
- `tests/unit/prompts/test_prompt_governance_meta.py`
- `tests/unit/rag/embedding/test_p2_002_b3_embedding_runtime_binding.py`
- `tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py`
- `tests/unit/runtime/human/test_human_decision_legacy_disposition.py`
- `tests/unit/runtime/human/test_mp4r6_human_decision_store_provenance.py`
- `tests/unit/scaffold/test_acp_pattern_scaffold.py`
- `tests/unit/scaffold/test_adr_scaffold.py`
- `tests/unit/scaffold/test_agent_layout_scaffold.py`
- `tests/unit/scaffold/test_application_layout_scaffold.py`
- `tests/unit/scaffold/test_minimal_stack_scaffold.py`
- `tests/unit/scaffold/test_npsc2_canonical_scaffold_execution.py`
- `tests/unit/scaffold/test_scaffold_application_configuration.py`
- `tests/unit/scaffold/test_scaffold_deploy_triad.py`
- `tests/unit/scaffold/test_scaffold_doc_templates.py`
- `tests/unit/scaffold/test_scaffold_domain_signals.py`
- `tests/unit/scaffold/test_scaffold_harness_alignment.py`
- `tests/unit/scaffold/test_scaffold_local_extension_qualification.py`
- `tests/unit/scaffold/test_scaffold_package_contract_authority.py`
- `tests/unit/scaffold/test_scaffold_tracing_extension.py`
- `tests/unit/scripts/proof/test_init_scenario_implementation.py`
- `tests/unit/scripts/test_check_application_environment_diff.py`
- `tests/unit/scripts/test_check_application_health_score.py`
- `tests/unit/scripts/test_check_application_registry.py`
- `tests/unit/scripts/test_gate_script_lookup.py`
- `tests/unit/test_dep1_dependency_foundation.py`
- `tests/unit/test_dep3_dependency_optionalization.py`

Not run, other affected files (35):
- `tests/unit/applications/test_prod_q_r1_r7_d2_production_process_lifecycle.py`
- `tests/unit/applications/test_prod_q_r1_r7_d3_production_restart_reconciliation.py`
- `tests/unit/applications/test_prod_q_r1_r7_d3_r1_recovery_projection_integrity.py`
- `tests/unit/applications/test_production_composition_store_continuity.py`
- `tests/unit/applications/test_reference_launcher_trust_admission_enforced.py`
- `tests/unit/applications/test_reference_package_install.py`
- `tests/unit/applications/test_reference_production_lifecycle_launcher.py`
- `tests/unit/applications/test_reference_runtime_materialization.py`
- `tests/unit/applications/test_registry_projection_descriptor_corruption.py`
- `tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py`
- `tests/unit/applications/test_rw_supply_trust_hook_before_persist.py`
- `tests/unit/architecture/test_closed_world_tier_gate.py`
- `tests/unit/architecture/test_ebh_2d_d_r3_host_settings_runtime_di_elimination.py`
- `tests/unit/architecture/test_ebh_2e_ar1_a_r1_r1_r1_install_to_rollback_contract_authority.py`
- `tests/unit/architecture/test_g01_ebh3_scan_roots.py`
- `tests/unit/architecture/test_g01_profile_parity.py`
- `tests/unit/architecture/test_g01_seam_ledger_closed_world.py`
- `tests/unit/architecture/test_rw_gates_construction_ownership.py`
- `tests/unit/core/plugins/test_entry_point_catalog_bootstrap.py`
- `tests/unit/core/plugins/test_plugin_discovery.py`
- `tests/unit/docs/test_public_reader_documents_contract.py`
- `tests/unit/governance/test_agent_merge_guard.py`
- `tests/unit/governance/test_build_rw_plan.py`
- `tests/unit/governance/test_d03_a_local_01_elcr_iirw.py`
- `tests/unit/governance/test_d03_a_platform_policy_config_01.py`
- `tests/unit/governance/test_package_b_binding.py`
- `tests/unit/hosting/test_runner.py`
- `tests/unit/maintenance/test_check_agent_registry_bypass_ast.py`
- `tests/unit/rag/bootstrap/test_rag_entry_point_load.py`
- `tests/unit/rag/test_rag_plugin_discovery.py`
- `tests/unit/runtime/architecture/test_ue_8b1_budget_architecture_gate.py`
- `tests/unit/runtime/architecture/test_ue_8p2_authority_policy_gate.py`
- `tests/unit/runtime/nexus/tools/test_tool_invocation_registry.py`
- `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py`
- `tests/unit/scripts/token_optimization/test_evaluate_universal_proof.py`

## Remaining qualification scope for AFS-W3G-09

Acceptance: each gate has a seeded red case and is green at the G2 candidate.

1. Independent review of PR #1543 and the Operator merge decision.
2. Run the files of (c) once (CI or an Operator-mode run), and classify any failure against the baseline.
3. Tier gate: green on this branch. Seeded red and green at the G2 candidate stay to be shown there (AFS-G2-01 re-runs the gate set).
4. Workflow wiring of `check_closed_world_tier_gate.py` and `check_seam_ledger.py`: not done, needs an Operator-merged `.github/` change. The acceptance text does not itself name CI wiring.
5. The seam ledger entry `tier0_cli_harness_application_wiring` still allows imports that no longer exist; it can be narrowed (`governance/`).

## Overlap with AFS-W3-01

AFS-W3-01 (boundary inversion, PT-WA: DP-13, no upward imports, inversion seams) covers the code change of this PR. `AFS_W3_01_02_10_RED_AT_PREFIX_RECORD.md` records it as MET for NT-BND-04 and the five boundary scripts, and states that `intergrax/cli`, `harness` and `debug` import `intergrax.applications` by design. The CW-11 gate (AFS-W3G-09, PT-G01) classifies those imports as violations, so that statement is superseded by this change.

- AFS-W3G-09 owns: the gates, their seeded red cases, their green state at G2, and the removal of the 44 delivered here.
- AFS-W3-01 owns: the five boundary scripts and their acceptance, including any widening of `check_intergrax_no_applications_imports.py` to ban `intergrax.applications` in all of `intergrax/`. This PR does not change that script; the BND-03 AST test now enforces the same ban.
- AFS-W3-01 must not repeat the 44-import inversion. After merge it only needs to cite this PR and correct the "by design" sentence in its record.
