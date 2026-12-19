# Campaign B omega charter and preregistration (AFS-W6-01)

Status: PREREGISTERED 2026-12-17, before any omega run. No run result is claimed here; results go to `RUN_SET_OMEGA_AFS_W6_01.md`.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-01). Legacy refs: PT-B1W, PT-B2W, T-IGX-052-F. Machine-readable form: `docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/campaign_b_omega_manifest.v1.json` (schema `campaign_b_omega_manifest.v1`); runner `tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py`.

## Pin

- Pinned SHA: `42c33f636371eb84c6ec15ae4e6c3a29d8505401` (origin/development at preregistration).
- Product tree equals G2 `bcb445293091656b47c22d6589b23398c0c23666`: `git diff --stat bcb445293 42c33f636 -- intergrax agents applications` is empty (checked 2026-12-17).
- Accepted ENT baseline: `38db01540ecb797108ae6d9a054f23205f96f675`.

## Scope and wave numbering

- B-1 W00..W18: the 19 cases of the alpha manifest (`campaign_b_w2_manifest.v1.json`, R00..R17 with R01 split into R01a/R01b), in manifest order. W19: EBH-7 replay dispatch (AB-13, AR-53).
- B-2 W20..W28: the 9 B-2 mirror cases R20..S03. W29: A6-006 semantic run. W30..W35: family sweeps FS-1..FS-6.
- Light cases are cheap, deterministic and run locally by the runner. Heavy cases run only in Operator mode or in a CI heavy profile at the pinned SHA. External: needs a GitHub dispatch and an Operator go.
- A6-006 (W29) is EXCLUDED from the omega run set: Operator ruling 2026-12-17 (delegated), vendor keys. It is neither run nor counted as PASS.
- Deviation, R04/R24/R25: the manifest paths under untracked `.tmp/campaign-b-overlay/` are replaced by the tracked copies under `scripts/qualification/campaign_b_w2_alpha/`. Skipped tests in R04 and R24 are not certifying passes.
- Family sweeps (FS-1..FS-6) are defined here because no earlier definition exists in the repository (the sources only say "family sweep over FRZ rows"). Each sweep covers the FRZ rows of Appendix A of the specification belonging to its families (6 sweeps, 26 families, 225 rows) and checks structure only: the row count equals the preregistered count, every AFS task cited by a row resolves to a task in the specification, every FRZ id appears in `ARCH_FREEZE_REQUIREMENT_TRACE.md`, a row without tasks carries an exclusion. A sweep PASS says nothing about product behaviour.
- W19 runner: a precheck only (workflow profile `ebh7_p3_l3` present in `.github/workflows/unit-tests.yml`, replay tooling present). It does not dispatch.

## Preregistered waves

| Wave | Phase | Case | Contract | Kind | Class | CI profile | Runner command | Expected artefact |
|---|---|---|---|---|---|---|---|---|
| W00 | b1 | R00 | AB-05 | command | light | - | `python scripts/governance/verify_arch_freeze_plan_traceability.py` | exit 0, log digest recorded |
| W01 | b1 | R01a | AB-05 | command | light | - | `python scripts/governance/verify_rw_plan_phase_check3.py` | exit 0, log digest recorded |
| W02 | b1 | R01b | AB-05 | command | light | - | `python scripts/maintenance/check_agent_registry_bypass.py` | exit 0, log digest recorded |
| W03 | b1 | R02 | AB-05 | command | light | - | `python -m pytest tests/unit/governance/test_arch_freeze_plan_traceability.py -q --tb=line --basetemp .tmp/pt/w601o/R02` | exit 0, log digest recorded |
| W04 | b1 | R03 | AB-06 | command | light | - | `python scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/pt/w601o/R03-out` | exit 0, log digest recorded |
| W05 | b1 | R04 | AB-06 | command | light | - | `python -m pytest scripts/qualification/campaign_b_w2_alpha/probes/pp_ten.py -q --tb=line --basetemp .tmp/pt/w601o/R04` | exit 0, log digest recorded |
| W06 | b1 | R05 | AB-07 | command | light | - | `python scripts/governance/lint_iiac_closure_regex.py` | exit 0, log digest recorded |
| W07 | b1 | R06 | AB-08 | command | heavy | - | `python -m pytest tests/unit/applications/test_mcp_identity_mode_fail_closed.py tests/unit/applications/test_mcp_rc_audit_corrections.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py -q --tb=line --basetemp .tmp/pt/w601o/R06` | exit 0, log digest recorded |
| W08 | b1 | R07 | AB-07 | command | heavy | - | `python -m pytest tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q02_restart_resume_closed_world_parity tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q10_semantic_owner_discovery_exact_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q03_configured_execution_paths_closed_world_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q13_semantic_owner_duplicate_matrix -q --tb=line --basetemp .tmp/pt/w601o/R07` | exit 0, log digest recorded |
| W09 | b1 | R08 | AB-07 | command | heavy | pt_b01 | `python -m pytest tests/qualification/tenant_x -q --tb=line --basetemp .tmp/pt/w601o/R08` | exit 0, log digest recorded |
| W10 | b1 | R09 | AB-09 | command | light | - | `python -m pytest tests/qualification/tenant_x/test_tenant_x_p0_fast.py -q --tb=line --basetemp .tmp/pt/w601o/R09` | exit 0, log digest recorded |
| W11 | b1 | R10 | AB-08 | command | heavy | - | `python -m pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py tests/unit/runtime/nexus/tools/test_tool_life_x_p6_terminal_classification_symmetry.py -q --tb=line --basetemp .tmp/pt/w601o/R10` | exit 0, log digest recorded |
| W12 | b1 | R11 | AB-09 | command | light | - | `python -m pytest tests/qualification/trace_x/test_trace_x_p0_baseline.py -q --tb=line --basetemp .tmp/pt/w601o/R11` | exit 0, log digest recorded |
| W13 | b1 | R12 | AB-07 | command | heavy | - | `python -m pytest tests/integration/decision_system/test_concurrent_finalization.py -q --tb=line --basetemp .tmp/pt/w601o/R12` | exit 0, log digest recorded |
| W14 | b1 | R13 | AB-07 | command | heavy | - | `python -m pytest tests/qualification/ent_audit_x/unit/test_od_ent_02_verifiers.py tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py tests/unit/governance/test_iiac_negative_guards.py::test_n09_implementer_must_not_publish_unbound_pass_records -q --tb=line --basetemp .tmp/pt/w601o/R13` | exit 0, log digest recorded |
| W15 | b1 | R14 | AB-09 | command | light | - | `python -m pytest tests/qualification/state_x/test_state_x_p0_baseline.py -q --tb=line --basetemp .tmp/pt/w601o/R14` | exit 0, log digest recorded |
| W16 | b1 | R15 | AB-09 | command | heavy | pt_b01 | `python -m pytest tests/qualification/dup_x tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_closure_counters_computed -q --tb=line --basetemp .tmp/pt/w601o/R15` | exit 0, log digest recorded |
| W17 | b1 | R16 | AB-09 | command | heavy | pt_b01 | `python -m pytest tests/qualification/trace_x -q --tb=line --basetemp .tmp/pt/w601o/R16` | exit 0, log digest recorded |
| W18 | b1 | R17 | AB-11 | command | light | - | `python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` | exit 0, log digest recorded |
| W19 | b1 | EBH7-REPLAY | AB-13 | dispatch_precheck | external | ebh7_p3_l3 | `python tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py --wave W19` | precheck exit 0 (workflow profile and runner present); the dispatch itself needs the Operator go AR-53 and DP-61 and is NOT RUN by this runner |
| W20 | b2 | R20 | AB-10 | command | light | - | `python scripts/governance/verify_rw_plan_phase_check3.py` | exit 0, log digest recorded |
| W21 | b2 | R21 | AB-10 | command | light | - | `python scripts/governance/verify_arch_freeze_plan_traceability.py` | exit 0, log digest recorded |
| W22 | b2 | R22 | AB-10 | command | light | - | `python -m pytest tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q --tb=line --basetemp .tmp/pt/w601o/R22` | exit 0, log digest recorded |
| W23 | b2 | R23 | AB-10 | command | light | - | `python scripts/docs/check_docs_domain_pairs.py` | exit 0, log digest recorded |
| W24 | b2 | R24 | AB-10 | command | light | - | `python -m pytest scripts/qualification/campaign_b_w2_alpha/probes/pp_nt19.py -q --tb=line --basetemp .tmp/pt/w601o/R24` | exit 0, log digest recorded |
| W25 | b2 | R25 | AB-10 | command | heavy | - | `python -I scripts/qualification/campaign_b_w2_alpha/scripts/r25_impact12.py .tmp/pt/w601o/r25-out` | exit 0, log digest recorded |
| W26 | b2 | S01 | AB-10 | command | light | - | `python -m pytest tests/unit/architecture/test_ebh_2d_d_application_contract_surface_recertification.py::test_whole_surface_forbids_contract_to_implementation_edges -q --tb=line --basetemp .tmp/pt/w601o/S01` | exit 0, log digest recorded |
| W27 | b2 | S02 | AB-10 | command | light | - | `python -m pytest tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py -q --tb=line --basetemp .tmp/pt/w601o/S02` | exit 0, log digest recorded |
| W28 | b2 | S03 | AB-10 | command | heavy | pt_b02 | `python -m pytest tests/qualification/harness_01 -q --maxfail=3 --tb=line --basetemp .tmp/pt/w601o/S03` | exit 0, log digest recorded |
| W29 | b2 | A6-006 | AB-10 | excluded | excluded | - | none (EXCLUDED) | no run |
| W30 | b2 | FS-1 | AB-10 | family_sweep | light | - | `python tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py --wave W30` | exit 0; 39 FRZ rows in families BND,OWN,CTR,TYP,PLG,CMP; every AFS task resolves; every FRZ id is in the requirement trace |
| W31 | b2 | FS-2 | AB-10 | family_sweep | light | - | `python tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py --wave W31` | exit 0; 37 FRZ rows in families TEN,SEC,CFG,EXE; every AFS task resolves; every FRZ id is in the requirement trace |
| W32 | b2 | FS-3 | AB-10 | family_sweep | light | - | `python tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py --wave W32` | exit 0; 41 FRZ rows in families OBS,TRC,STA,RPL,REC; every AFS task resolves; every FRZ id is in the requirement trace |
| W33 | b2 | FS-4 | AB-10 | family_sweep | light | - | `python tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py --wave W33` | exit 0; 45 FRZ rows in families GOV,FRZ,REG,CTL; every AFS task resolves; every FRZ id is in the requirement trace |
| W34 | b2 | FS-5 | AB-10 | family_sweep | light | - | `python tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py --wave W34` | exit 0; 30 FRZ rows in families PRD,HRN,AUD; every AFS task resolves; every FRZ id is in the requirement trace |
| W35 | b2 | FS-6 | AB-10 | family_sweep | light | - | `python tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py --wave W35` | exit 0; 33 FRZ rows in families EVOL,REL,DEBT,DOC; every AFS task resolves; every FRZ id is in the requirement trace |

Each command runs in its own process from a clean checkout at the pinned SHA, with `uv run` where the command starts with `python`, one run per case. Evidence per run: exit code and SHA-256 of the combined output; logs stay under gitignored `.tmp/`.

## Tracked negatives

NT-01..16 (AFS-W2-09 registry): `python -m pytest tests/unit/campaign_b/test_pt_t01_matrix_registry.py tests/unit/campaign_b/test_pt_t01_nt02_posture_contract.py tests/unit/campaign_b/test_pt_t01_tracked_negatives.py -q --tb=line`, class heavy (about 16 minutes), recorded in the light record of 2026-12-17 (3 red, DF-036).

## Relocation after preregistration

Commit 82beac0065 (plus the cacheprovider correction) preregistered the manifest at `scripts/qualification/campaign_b_omega_manifest.v1.json` and the runner at `scripts/qualification/run_campaign_b_omega.py`. Because `scripts/` is held since G2, both were relocated before merge: the manifest to this directory, the runner to `tests/qualification/enterprise_campaign/campaign_b_omega/run_campaign_b_omega.py`. Waves, cases, classes, CI profiles and expected artefacts are unchanged; only the runner path inside the W19 and W30..W35 commands changed. Manifest sha256 before relocation: `7122f661c23f69cef4a54c51e3474524b84412877c3061344d09d1b99e3b177a`; after: `266253dfbd7e3e339e69c2c47780ed976caaff2675af80266f9824416d02c178`.

## Relocation note (AFS-W7-02, 2026-12-18)

The runner moved from `tests/qualification/campaign_b_omega/` to `tests/qualification/enterprise_campaign/campaign_b_omega/`. Reason: the PDC-X inventory is a closed world over the direct children of `tests/qualification` (I-8); `campaign_b_omega` was an UNMAPPED direct child, while `enterprise_campaign` is already mapped. The forward-looking command strings in the manifest and in this charter now name the new path. Manifest sha256 before `266253dfbd7e3e339e69c2c47780ed976caaff2675af80266f9824416d02c178`, after `9bf409c97df5f1c72f47e0ed9062782b710491e3e6e73949adf52586ca98f3d2` (charter sha256 before `0f21a76f94845ef94dbed574de7e3eed177fc8384732807f47cfe3c70ecff510`; the new digests are in `CAMPAIGN_B_DIGEST_MANIFEST_AFS_W6_10.md`). Historical records (for example `w6_audits/AFS_W6_02_INDEPENDENT_VERDICT.md`, DF-044) keep the old path as true at their pins and are not edited.
