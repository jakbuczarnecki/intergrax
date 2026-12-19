# ECS-S1-14 assertion diff review (V-DOC)

- Baseline revision (ECS-S0-01): `a3ca484201a870039925a07d756c21c3fc34400a`
- Product-final revision: `38e9470039f09c5166c9295fc9fa484c6537fe5a` (tree `1532203b6b48047bd82a259786bd015c30035992`)
- Reviewed revision: `15184cf7f8eecba8eb159790f73c3deccabaead8` (tree `a9624f5b0afcad19ed6079b0e75944936e60d4b4`):
  the product-final revision plus the two test repairs of RUN_RECORD.md; no product file differs
- Command per file: `git diff <baseline> <reviewed> -- <file>`

## Selection

Files are named per class; no directory was run.

- D4: the strict GCA launcher test and the PDC-X D4 and D4-repair test files (the set ECS-S1-01 ran for R01 "D4").
- AC3: every test file with `ac3` in its name.
- Revision mismatch: the files with revision-mismatch or stale-revision cases on the composition, roster, projection,
  materialization and identity path that the S1 stage touches. Revision tests of unrelated domains (memory,
  collaborative work, integrations, human continuation) are not affected and are not listed.
- Tier boundary: the I-2 import-direction and layer gates, plus the Nexus encapsulation and plugin ABI gates (EC-01).

## Reviewed list

Blob ids are `git rev-parse <revision>:<path>`, first 12 characters.

| Class | File | Baseline blob | Reviewed blob | Diff | Verdict |
|---|---|---|---|---|---|
| D4 | tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py | a467cc543793 | 28e2b728badb | +2 / -0 | no assertion removed or relaxed |
| D4 | tests/qualification/pdc_x/d4/test_d4_crash_restart_subprocess.py | 23618e329bd9 | 23618e329bd9 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4/test_d4_lifecycle_metrics.py | c9d36c26d691 | c9d36c26d691 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4/test_d4_lifecycle_suite.py | 83b7af0feccf | 83b7af0feccf | none | unchanged |
| D4 | tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py | 5a273339ed83 | 5a273339ed83 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4/test_d4_public_api_manifest.py | d912d3a0d6a3 | d912d3a0d6a3 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4/test_d4_restart_digest.py | b108262a75fa | b108262a75fa | none | unchanged |
| D4 | tests/qualification/pdc_x/d4/test_xd05_drain_background_work.py | 1559d53d2d33 | 1559d53d2d33 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4_repair/test_d4r_bounded_publish.py | 4a70876b8655 | 4a70876b8655 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4_repair/test_d4r_cancellation.py | 287f932968c5 | 287f932968c5 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4_repair/test_d4r_composition_root_gate.py | 74c5db5c9e16 | 74c5db5c9e16 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4_repair/test_d4r_guard_symlink_and_posix_lock.py | 34f27911d73c | 34f27911d73c | none | unchanged |
| D4 | tests/qualification/pdc_x/d4_repair/test_d4r_metrics_bridge.py | 6e413943f829 | 6e413943f829 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4_repair/test_d4r_public_api_scheme.py | 6002d2973e33 | 6002d2973e33 | none | unchanged |
| D4 | tests/qualification/pdc_x/d4_repair/test_d4r_readiness_bound.py | 11e61d3ecd4b | 11e61d3ecd4b | none | unchanged |
| AC3 | tests/unit/agent_distribution/test_ac3_effective_roster_snapshot_phase4b.py | fb91e457f41c | fb91e457f41c | none | unchanged |
| AC3 | tests/unit/agent_distribution/test_ac3_materialization_authority_phase2.py | 36a986001d6e | 36a986001d6e | none | unchanged |
| AC3 | tests/unit/applications/test_ac3_materialization_authority_phase3.py | d00574d2122c | d00574d2122c | none | unchanged |
| AC3 | tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py | a390c3b03ab4 | a390c3b03ab4 | none | unchanged |
| AC3 | tests/unit/applications/test_active_registry_projection_ac3.py | f2a4c6aab7ad | f2a4c6aab7ad | none | unchanged |
| AC3 | tests/unit/applications/test_harness_registry_authority_ac3.py | 07c6e6d1758f | cb0363172a36 | +101 / -34 | setup and signatures only; assert and raises lines identical |
| AC3 | tests/unit/applications/test_production_factory_contract_ac3.py | a7be8aa53166 | a7be8aa53166 | none | unchanged |
| AC3 | tests/unit/applications/test_production_registry_authority_guards_ac3.py | 246d69e588b8 | 246d69e588b8 | none | unchanged |
| AC3 | tests/unit/applications/test_production_registry_startup_ac3_final.py | b31c50b1e256 | b31c50b1e256 | none | unchanged |
| AC3 | tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_r3_ac3_provenance_and_capabilities.py | 43dc8f78ba5d | 43dc8f78ba5d | none | unchanged |
| Revision | tests/unit/agent_distribution/test_agent_distribution_materialization.py | 7d61a4999cf1 | 7d61a4999cf1 | none | unchanged |
| Revision | tests/unit/applications/test_registry_projection_ap10.py | 9f4b511c0a77 | 9f4b511c0a77 | none | unchanged |
| Revision | tests/unit/applications/test_prod_q_r1_r7_d3_r1_recovery_projection_integrity.py | ca442525ae3a | ca442525ae3a | none | unchanged |
| Revision | tests/unit/applications/test_prod_q_r1_r7_q_p2_c_package_closure_authority.py | 0668b9dcf413 | 0668b9dcf413 | none | unchanged |
| Revision | tests/unit/applications/test_venv_bundle_runtime_agent_factory_resolver.py | a547242b5aa7 | a547242b5aa7 | none | unchanged |
| Revision | tests/qualification/prod_q/test_prod_q_ec05_strict_identity_agreement.py | ad71b04c431b | ad71b04c431b | none | unchanged |
| Tier | tests/unit/architecture/test_tier_dependency_boundaries.py | f57e7fdab78f | f57e7fdab78f | none | unchanged |
| Tier | tests/unit/architecture/test_closed_world_tier_gate.py | 29d2453a7e7d | 29d2453a7e7d | none | unchanged |
| Tier | tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py | 4307de0b90e3 | 4307de0b90e3 | none | unchanged |
| Tier | tests/unit/runtime/architecture/test_ec17_lower_layer_no_tier3_imports_ast.py | f76f36285400 | f76f36285400 | none | unchanged |
| Tier | tests/unit/scripts/test_check_intergrax_no_applications_imports.py | absent | 336c3fe104b9 | +73 / -0 (new) | added |
| Tier | tests/unit/agents/test_agents_tier_hygiene.py | d33e80e8d753 | d33e80e8d753 | none | unchanged |
| Tier | tests/unit/runtime/architecture/test_wa_boundary_inversion_gate.py | 397cb5ede0fc | 397cb5ede0fc | none | unchanged |
| Tier | tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py | fb71f55deb0d | fb71f55deb0d | none | unchanged |
| Tier | tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py | eced483309fa | eced483309fa | none | unchanged |
| Tier | tests/unit/architecture/test_ebh_4_r1_r3_b6_r3_plugin_abi_gate.py | 8577d7a931c4 | 8577d7a931c4 | none | unchanged |

| Tier repair | agents/external_contractor_adapter/tests/test_strict_host_dependency_injection.py | e471fff01a62 | 9c9929638c3d | +0 / -150 | 6 app-host tests moved out, 7 kept |
| Tier repair | tests/unit/applications/governed_contractor/test_strict_external_work_host_injection.py | absent | a5e001c9fccd | +189 / -0 (new) | holds the 6 moved tests |

43 files: 38 unchanged, 3 changed (D4 launcher, harness AC3, adapter), 2 added, 0 deleted or renamed. No assertion was
removed or relaxed: the assert and `pytest.raises` lines of the harness AC3 file equal the baseline, and those of the
two adapter files together equal the baseline adapter file.

## Setup changes in the harness AC3 proofs

A STRICT host now needs infrastructure these older proofs did not supply, so 10 of 15 tests failed before reaching the
registry authority, at the baseline too. The repair supplies it: durable KV, runtime events and continuation store,
document store, tenant, decision requirement policy, collaborative repositories, an explicit contract authority (lab
compatibility snapshots re-keyed to the roster ids; other strict test hosts also use lab snapshots), the
human-decision acknowledgement and explicit durability providers. The environment stays STRICT/PRODUCT but binds no
integration or sandbox tools and keeps OTel off. `use_in_memory_trace=True` was dropped from the strict calls. These
tests do not exercise those controls; the tool-bound case is the open finding in RUN_RECORD.md.

## Changed inputs of these tests

| Input | Change since baseline | Verdict |
|---|---|---|
| D4 launcher test (`_open_with_activation`) | optional `platform_document_store` argument, default omitted | existing calls unchanged |
| tests/qualification/prod_q/_prod_q_strict_http_invocation_identity_support.py | records `create_response_body`; `permissive_decision_policy` flag, default keeps the previous policy | existing calls unchanged |
| applications/governed_contractor_application/tests/host/strict_serving_test_environment.py | optional `otlp_endpoint`, default keeps the recording transport | existing calls unchanged |
| scripts/maintenance/check_intergrax_no_applications_imports.py (gate under test) | adds a fail-closed scan of all of `intergrax/` for `applications` imports; no previous check removed | stricter |

`testing_support/architecture` (layer allowlists) and `testing_support/change_safety` (closed-world exclusion register),
`conftest.py` files and `pyproject.toml` have no diff from the baseline.
