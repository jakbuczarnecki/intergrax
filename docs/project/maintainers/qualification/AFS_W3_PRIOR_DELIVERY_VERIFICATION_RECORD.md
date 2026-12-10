# AFS W3 prior-delivery verification record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Scope: items a reconciliation judged DONE from their landing commits only. Each item was re-run on `origin/development` (head `5eb10df00`) with the cheapest targeted command: named test files (once per package, no xdist), the maintenance boundary scripts, and some seeded negatives. This is a current-head GREEN check. Red-at-prefix evidence (HEAD test copied into the parent commit of the fix) was NOT produced, so items that need per-row or per-finding RED are PARTIAL-VERIFIED and the unverified clauses are named. The seeded negatives listed below are the only RED evidence. Per-ticket file lists come from `arch_freeze_program/RW_PLAN.md`.

Environment notes:

- The default venv is `dev-ci`. Tests that import `langchain_core`, `qdrant_client` or `langchain-ollama` need `uv run --extra dev-ci --extra dev-ci-rag pytest ...`. Failures without the extras are environment-only and are not counted below.
- `test_e03_semantic_wrappers_fail_not_skip.py` (pytester, PT-E03 / A6-006) fails in this environment. The five failing tests, all in `tests/qualification/ent_audit_x/acceptance/test_e03_semantic_wrappers_fail_not_skip.py`: `test_certifying_mode_fails_a_skipped_item[call]`, `test_certifying_mode_fails_a_skipped_item[mark]`, `test_certifying_mode_fails_a_skipped_module`, `test_default_mode_keeps_skips`, `test_certifying_mode_leaves_xfail_unchanged`; it is outside every item here.
- `ENT-A-*` acceptance files skip without `ENT_AUDIT_X_SEMANTIC=1`; the six stage-gate checks are executed through `test_wd_frz_family_attribution.py`.

## Verdict table

| Item | Clauses checked | Evidence (command, result) | Verdict |
|---|---|---|---|
| W3-01 (T-IGX-043-G) | boundary scripts green; upward import seeds red; integrations-shared leakage gate | five `scripts/maintenance/check_*` boundary scripts exit 0; seeded `import applications.x` in `intergrax/runtime` and in `agents/` exit 1; seeded `from intergrax.integrations import _shared` turns `test_wa_integrations_shared_leakage.py` red; plan set 85 tests, 84 pass at start, `wa_23` stale (fixed, see Fixes), then 85 pass | PARTIAL-VERIFIED: GREEN at head, seeded upward-import and leakage negatives red; NOT verified: red-at-prefix for NT-BND-04 (note: `check_intergrax_no_applications_imports.py` scans 8 roots only) |
| W3-02 (T-IGX-043-H) | single owner per adapter; duplicate-owner negative | 21 files, 156 passed incl. `test_non_mirror_module_with_adapter_factory_would_fail_gate`, `test_scan_flags_a_rogue_agent` | PARTIAL-VERIFIED: GREEN at head, duplicate-owner seeds red; NOT verified: red-at-prefix per row, ownership check exit 0 as its own command |
| W3-04 (T-IGX-043-B) | saturation backpressure, drain, strict composition | capacity `test_ecp_depth_gate.py` 15 passed after fix; 38-file plan set: 12 STRICT wiring tests red at head (see section; re-run: 12 failed, 39 passed) | NOT-MET: 12 STRICT wiring tests red at head (spec regression scope must stay green); per-finding red-at-prefix not verified |
| W3-05 (T-IGX-043-C) | FC-3 vendor slug defaults, unknown slug raises | 16 files, 126 passed incl. `test_nt_fc3_gr1_unknown_slug_raises`; closure review PASS @ `1e59b5f0692eb9609df55ae6b62187426f97e5f2` | PARTIAL-VERIFIED: GREEN at head; row-level red records in `RW_PLAN.md` cover FRZ-CFG-02, FRZ-CFG-06 and FRZ-SEC-04 only; NOT verified: red evidence for INT9-INT12 and the remaining FC-3 clauses (residuals recorded in ticket: G6 audit, GR3/GR5 patch) |
| W3-06 (T-IGX-043-F) | NT-FC3-CX1..CX12, expected residuals | command `uv run pytest tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py -k nt_fc3_cx -q`: 12 passed, 100 deselected (NT-FC3-CX1..CX12 all PASSED); also 1 file 4 passed and `tests/qualification/config_x/test_*.py` 195 passed; ticket lists 3 expected residual fingerprints | PARTIAL-VERIFIED: 12 NT tests GREEN at head; NOT verified: the baseline red for the 12 NT tests (not re-recorded; only a scratch RED from `2f38f0031` is kept in the ticket); note: nine FC-3 paths in test vs eight in spec |
| W3-10 (T-IGX-051-D) | contract manifests, drift check | 7 files pass with extras; `check_arch_freeze_manifest_drift.py check --root .` exit 0 (INACTIVE, G2 not set) | PARTIAL-VERIFIED: GREEN at head; NOT verified: red-at-prefix per row |
| W3-11 (T-IGX-051-E) | recovery RED/GREEN per finding, CAS | 5 recovery files pass; store `list_uncertain` in SQLite and PostgreSQL; `BackgroundActiveWorkController` composed in `queue_active_work.py` and `hosted_asgi_serving.py` | PARTIAL-VERIFIED: GREEN at head; NOT verified: red-at-prefix per finding, CAS RED (note: `UncertainReconciler` has no production constructor; ticket Q-RC-01..04 residuals for PDC-D7-R015, EX-D1-07, EX-D7-03 stay open) |
| W3-12 (trust set, PR #1003) | NT-TRUST tests, reingest serialization | trust set (7 files) plus 051-E/051-D: 376 passed, 16 skipped; 3 reingest integration files 9 passed (EX-L-05 green) | PARTIAL-VERIFIED: GREEN at head; NOT verified: red-at-prefix for NT-TRUST tests; PDC-D2-R004 stays PARTIAL and open per ticket |
| W3-14 (T-IGX-051-F) | not-composed raises, eval digest, promotion, EX-L-13 | 6 files 79 passed; EX-L-13 OPEN for bridged `LLM_CALL`; D5-R002 only FIXED under T-IGX-211-A, acceptance pending | NOT-MET |
| W3-15 (compat seam inventory) | inventory gate, seeded red | `test_rw_debt03_compatibility_seam_inventory.py` 4 passed incl. seeded seam; `check_compatibility_seam_inventory.py` OK, 169 seams | MET |
| W3-17 (T-IGX-078-C) | typ ratchet baseline, new Any/object red, RPL probes | 5 files 11 passed; plus `test_wf_colocated_drain_protocol.py`, typ05 and ratchet tests 18 passed; `check_frozen_contract_typ_ratchet.py` TYP_RATCHET_PASS; `check_contract_schema_versions.py` OK; `test_neg_p_rpl_04...` passes | MET-EXCEPT-UPSTREAM (W3-16 open) |
| W3G-02 | held-path workflow | `held-path-freeze.yml` runs `verify_held_path_freeze`; 4 files 111 passed incl. unheld pass and held fail; `held_path_freeze.v1.json` INACTIVE | MET |
| W3G-04 | boundary-gates workflow, redis fix | `.github/workflows/boundary-gates.yml` wires all five scripts; `test_pt_s06_boundary_gates_workflow.py` pass (clean green, seeded red) | MET-EXCEPT-UPSTREAM (W3G-09 open) |
| W3G-08 | unmapped to FULL, frz_mapping, default-deny, six family checks | ENT-AUDIT unit set 84 passed, 5 pytester artefacts; manifest 91 checks incl. six `ENT-A-{AUD,CTL,DEBT,FRZ,HRN,TRC}-01`; red-seed gap closed (see Fixes) | MET |
| W5-12 | OD-AF-06, OD-AF-16a, OD-AF-18 decisions published | register rows 35 and 38 DECIDED; row 37 (OD-AF-16a) "delegation file not yet published"; none in `iiac_evidence/ENT-AUDIT-X/operator_decisions/` | NOT-MET |

## Fixes made (RED then GREEN)

1. `tests/unit/runtime/capacity/test_ecp_depth_gate.py` (W3-04). RED: `test_capacity_event_bridge_records_backpressure` failed, `RuntimeEvent` requires `execution_id`. Fix: pass `mint_execution_id()`. GREEN: 15 passed.
2. `tests/unit/applications/test_wa_lkw_roster_search_provider.py` (W3-01). RED: `test_wa_23_default_lkw_roster_builds_without_web_search_qualifier` raised `local_workspace_host_tenant_authority_missing` (later tenant fail-closed change). Fix: `monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", ...)` in that test. GREEN: 3 passed.
3. `tests/qualification/ent_audit_x/unit/test_wd_frz_family_attribution_red_seed.py` (W3G-08). The six stage-gate checks had only positive attribution tests. New parametrized seed renames each check out of its family and requires the attribution to change and the check to surface in `frz_default_fallback_check_ids`. GREEN: 6 new tests pass with the existing 17 in the family and coverage files.

## NOT-MET and defect sections

### W3-14

EX-L-13 remains open: the bridged `LLM_CALL` record (`llm_call.v3`) needs a context assembly reference that the bridge does not have. D5-R002 is FIXED under T-IGX-211-A (PR #1051) with independent acceptance pending, and no runtime evaluation consumes the asset. Not a mechanical fix; needs a design decision on where the bridge obtains the assembly reference.

### W5-12

OD-AF-06 and OD-AF-18 are DECIDED in `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`. OD-AF-16a (row 37) is DECIDED but its delegation file is not published in `docs/project/maintainers/qualification/iiac_evidence/ENT-AUDIT-X/operator_decisions/`. Publishing it is an Operator act; recorded only.

### W3-04 (NOT-MET)

Twelve STRICT wiring tests in the 043-B plan set are red at head: `test_security_plugin_adoption_wiring.py` (3), `test_tool_skill_bootstrap_evidence.py` (4), `gr12/test_gr12_a2_mandatory_cla04_composition.py` (4), `test_plugin_qualification_authority_wiring.py` (1). Total 12 (3+4+4+1), re-run on this head with `uv run --extra dev-ci --extra dev-ci-rag pytest` over the five named files: 12 failed, 39 passed. `test_package_wiring.py` (7 tests, including `test_strict_product_package_closure_passes`) passes on re-run; an earlier count of 13 had included it. Errors: `EmbeddingProviderConfigurationError`, OTLP `ConfigurationError`, `MemoryTenantScopeError`, `SkillResolutionError`. Cause: later fail-closed changes (FC-3 embedding selector 2026-11-21, #1353 and #1366) left these fixtures stale. Setting embedding env or disabling RAG/websearch in the fixture removed the first error but exposed the next, so this is not a mechanical fix. Two collection errors (`langchain_core`) are environment-only. Follow-up needed: refresh the STRICT test fixtures against the current fail-closed configuration.

### W3-12 note

PDC-D2-R004 stays PARTIAL and open by the ticket; the acceptance tests and EX-L-05 are green.
