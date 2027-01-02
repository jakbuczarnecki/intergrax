# Adaptive Harness publication: post-freeze recertification record

Specification: [`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md), section 1.8b, phase C.

Status: **recorded by the implementing side.** This is evidence for the independent auditor. It is not a certification, not an approval and not an independent review, and it claims no pass of gate G4 or G6. **AHE-G4 / W4-04 stays `FAIL`.** The Operator approved the exception under [`OD-AHE-01`](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md), conditional on the independent audit; the first audit returned `FAIL`.

Companion: [`ARCHITECTURE_REOPEN_AHE.md`](ARCHITECTURE_REOPEN_AHE.md) (per-path classification).

## Tested state

| Item | Value |
| -- | -- |
| Final product code SHA | `5a1ab0882128cf63bb5510f8863b868e9a517042`. It differs from `13ff5c588e` in `intergrax/`, `agents/` and `applications/` only in five trailing comments of `intergrax/runtime/adaptive/contracts.py` (see "Final product code") |
| Other tested SHAs | `61c701c2c00ad636754792f322883a3c61c6501c` (compatibility) and `2ccd753c18f138e77ffa8b43fc6dea656b7efd17` (reruns). They add tests, fixtures, documents, the freeze record, the W7 tooling fold under `scripts/qualification/ahe_w7/` and, at `2ccd753c18`, `development` up to `fc5b9bd44a` |
| Merge base with `development` | `fc5b9bd44a6e3d13c85331f00b30bf2cad5cde0c` at `2ccd753c18`; `d500e990301d1abe0ead05cbc3831eb94f038a18` at `13ff5c588e` |
| Freeze baseline `G2` | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Date of the runs | 2027-01-01, Windows, Python 3.12, one file list per run, no `-n` |

Command of every run, with the paths listed per row:

`uv run --offline --no-sync --with langchain-core==1.3.3 pytest <paths> -q` (the `ebh_5` run adds `--with duckdb`), started through `python scripts/hooks/igx_bounded.py run`.

The pytest logs carry no commit SHA; only the gates log prints the tested `HEAD`, in its failure message. The SHA per row is the commit checked out in the worktree when the run started. Logs are kept outside the repository, in `.tmp/session/tasks/` of the implementing worktrees (`r4-<group>.log`, `r5-<group>.log`, `ahs05-<group>.log`), with their SHA-256 below.

## Final product code

`development` gained an em dash ratchet guard (`tests/unit/governance/test_no_em_dash_ratchet.py`) that allows no em dash in `intergrax/runtime/adaptive/contracts.py`, which had five. `5a1ab08828` replaces each with a hyphen. All five are in `# noqa: UP042` comments: the syntax tree of the file is identical before and after, with and without docstrings, the token count and the 165 lines are unchanged, and no string with a runtime effect is touched.

The results below tested at `13ff5c588e`, `61c701c2c0` or `2ccd753c18` therefore carry: the only product difference is this non-executable text. The suites rerun on the new code are listed under "Runs on the final product code".

## Runs on the final product code

Run at `76fed0a3a0f7e6441b0157328de35c971f79dcdd`, the commit before the one that records these results. The later commit changes this document only. The commit contains `development` up to `8bc5728e1c`.

| Group | Paths | Result | Log SHA-256 |
| -- | -- | -- | -- |
| Other adaptive unit | `tests/unit/runtime/adaptive`, without `agent_design_search` | 262 passed | `bd7380c78c9d67343dccfd5c623eeeeb62ce73e2fbf70ee9697291b6c5184123` |
| Compatibility, the three re-pinned files | `test_compat_x_pdc_x_p7_repin_delta.py`, `test_compat_x_persisted_schema_reconciliation.py`, `test_compat_x_rp4_pin_negatives.py` | 57 passed | `ae9a3de29209a78ff7bff4d51e7e894d909a54f6683b2e7a38fbd1f55fe154bb` |
| State, part 1 | As above | 223 passed, 1 warning | `f2d7542988278312e3809f1ad588a9a9a30e81ae2de6c8cf7ecba8ddc14ce6b6` |
| State, part 2 | As above | 524 passed, 6 skipped | `4af233a517fad95209b342df2b8479129e099eaddefdca3535ebf9e761945d1b` |
| Frozen gates | As above | 180 passed, **1 failed** | `8c1314d4356a08863b9397d26ec1f55a295f6dbd4d644c11bb05220f9af471aa` |
| Em dash ratchet | `tests/unit/governance/test_no_em_dash_ratchet.py` | 3 passed | `91c8d301ce08862d29fd2171a751daf5c34fb83f2a3ea3dd9965897098d62648` |
| Policy gate | `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | 63 passed, **1 failed** | `ca13959a2cc18c0c5b303e2c5d34f48b054dfb1a90edad1a77b9b40f454f46a8` |
| Held-path guard | `--head 76fed0a3a0` | Exit 1, 119 paths denied, exactly the 119 of `HPX-0001` | `cba2a3611c30836f5d008e4d2538ca4722651eafd6de59a1b178f2f673f1942b` |

The two failures are expected and stay failures:

- Frozen gates: `test_npsc5f_final_head_matches_origin_development` (`HEAD` `76fed0a3a0` against `origin/development` `8bc5728e1c`), as described below.
- Policy gate: `HPX-0001: missing reference file` for `AHE_POST_FREEZE_INDEPENDENT_REVIEW.md`. The same missing file is the sole reason of the guard: applying its coverage rule in memory covers 0 of the 119 paths, and all 119 once that reference is present.

Changed inputs from `2ccd753c18` up to this commit, besides the five comments and the record files: agent instruction files (`.agents/`, `.claude/`, `.codex/`, `.cursor/`, `agent-env/`), the ratchet test with its baseline, and `tests/unit/conftest.py`. The `conftest.py` change only adds the ratchet file to the `ci_smoke` marker set; these runs select by path, not by marker, so it does not change what the carried unit suites ran. The state suites name `.cursor/rules/` paths and read the Git delta, so both parts were rerun; no other carried suite names the changed agent files.

## Results

| Group | Paths | Tested at | Result | Log SHA-256 |
| -- | -- | -- | -- | -- |
| ADAS unit | `tests/unit/runtime/adaptive/agent_design_search` | `2ccd753c18` | 2025 passed | `12db2644564f52ac2d143165eb487b7033ceef71d8bcb468a76bcedbf01eb58d` |
| Other adaptive unit | `tests/unit/runtime/adaptive`, without `agent_design_search` | `13ff5c588e` | 262 passed | `2823733aca04a8d78433603e3bec892dcbb3ede8d1af2f3784dbfba24bde6534` |
| Adaptive integration | `tests/integration/runtime/adaptive` | `2ccd753c18` | 167 passed, 1 skipped | `c71715443106dad01b6018821381dac38398c5f0da76e2e7a3e5caa2376af6fd` |
| Harness (W7 and W8 tooling) | `tests/unit/qualification/test_ahe_w7_campaign.py`, `test_ahe_w7_repairs.py`, `test_ahe_w7_tooling.py`, `test_ahe_w8_tooling.py` | `2ccd753c18` | 123 passed | `ca923568fc60033605761bd1ebdc2db655c85ecc370a91697cd270a5d2ee2f7e` |
| Memory | `tests/unit/memory` | `13ff5c588e` | 849 passed, 1 skipped | `c2398cae75109bc113cf303fa80f5b374d6e78bfcdbf1a90806085475e962c8a` |
| Budget | `tests/unit/runtime/execution/budget` | `13ff5c588e` | 218 passed | `d8d4909a1d2dd6fb1e5d4935cbdbe16b58a68b897dd748596b3b9c090ee1749e` |
| Persistence | `tests/qualification/ebh_5` | `2ccd753c18` | 248 passed | `e2ca8912404fe1143fc1adb8492fcbf523715163daa57698b8a2325e93e69012` |
| Tenant | `tests/qualification/tenant_x` | `13ff5c588e` | 243 passed | `df2d8cbcc4eedac098e8483312e7e910cc7fed0f207591d801f4a40e4dd0e6c0` |
| State, part 1 | 6 files of `tests/qualification/state_x` | `2ccd753c18` | 223 passed | `e1ee708c6564e12e1fd14d3e75381db444663fecdb4f5012db44af89fa3d98f7` |
| State, part 2 | 7 files of `tests/qualification/state_x` | `2ccd753c18` | 524 passed, 6 skipped | `70e0dcf27334fada9bcacd7bd4452067b35d76a20f70c18d265d5bf829625bca` |
| Frozen gates | The 21 files of the family table below | `2ccd753c18` | 180 passed, **1 failed** | `ac73b736017c39c180867c686d7daf10c4013f091332f1b332437296134eda90` |
| Compatibility | `tests/qualification/compat_x` (28 files, five groups below) | `61c701c2c0` | 441 passed | Per group, below |

### Compatibility groups

File names are in `tests/qualification/compat_x/`, without the `.py` suffix and the `test_compat_x_` prefix.

| Group | Files | Result | Log SHA-256 |
| -- | -- | -- | -- |
| 1 | `deprecation_r5_shim_reconciliation_pure`, `event_evolution_f35_security_audit_trail_site`, `event_evolution_stage_lifecycle_site`, `pdc_x_p7_repin_delta`, `persisted_r2_p0_gates`, `persisted_r2_r2_gates`, `persisted_schema_reconciliation`, `rp4_pin_negatives`, `versioning_r1_r5_semantic_identity_reconciliation_gates` | 121 passed | `ccfe97099ac61f7ce35c49989c4c71ee53ef5a5baddbb112995aa2e3b8e8d1b7` |
| 2 | `deprecation_r5_p0_gates`, `event_evolution_ecs_s2_01_f1_skill_lifecycle_site`, `event_evolution_r3_r1_gates`, `inventory_gates`, `persisted_r2_final_gates` | 138 passed | `8551271d4d3dddcc18d41abb24153def42e76dea34de8d913f706ad47d8c0b28` |
| 3 | `persisted_r2_r1_r1_gates`, `persisted_r2_r2_r1_r1_gates`, `registry_state_determinism`, `versioning_r1_r3_identity_gates` | 26 passed | `1326cc976af6d37429ab5665b8f0cd880fac19b2593916d5ffe752d093998e64` |
| 4 | `ast_static_version_resolution`, `event_evolution_data_lifecycle_site`, `event_evolution_r3_p0_gates`, `extension_schema_gate`, `persisted_memory_experience_families` | 69 passed | `443036332662918be5004c4e2a8aa1adcc2e7979d29e191a865619e02b99f583` |
| 5 | `persisted_r2_r1_gates`, `persisted_r2_r2_r1_gates`, `plugin_provider_r4_gates`, `versioning_r1_gates`, `test_ec04_compat_exact_delta_negative_controls` | 87 passed | `0bf56c514a7a621b125912660ee8a409577aa2715dcfb931179f9f6dae522a9d` |

### Carried evidence and reruns

The compatibility runs carry from `61c701c2c0` to `2ccd753c18`: the product tree, `tests/qualification/compat_x`, `tests/fixtures`, `testing_support`, `pyproject.toml` and `uv.lock` are identical, and so are the other test modules these tests import and the delta records they read. One document the tests name changed, `COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md`: only the em dash became a hyphen, and the tests check that it exists and do not read its text. The three deleted harness files are under `scripts/`, which the scans exclude.

Four groups ran at `13ff5c588e` and carry: other adaptive unit, Memory, budget and tenant. The product tree is identical, no test file, helper, `conftest.py` or script in their static import closure changed, and none of those files names a changed document, root file or script (the Memory tree scan walks `intergrax/` only). This is a static check by import and by name, not a run.

Five groups had a changed input and were rerun at `2ccd753c18`, with the same counts as at `13ff5c588e`: ADAS unit (imports the changed `ahe_w7` modules), `ebh_5` (names changed documents), state parts 1 and 2 (name changed documents, root files and harness files) and the frozen gates (a changed gate test and changed architecture documents). Adaptive integration and harness were rerun after the W7 tooling fold.

### Skips

| Group | Count | Reason printed by the run |
| -- | -- | -- |
| Adaptive integration | 1 | `test_ahs_w7_lab_host_path.py:438`: the `anthropic` package is not installed |
| Memory | 1 | `test_mem_final_audit_5b_sqlite_durable_reference.py:278`: read-only `chmod` semantics are not reliable on Windows |
| State, part 2 | 1 | `test_state_x_final_r1_r1_soundness.py:168`: the baseline worktree at `4ed4c01d3ce5417fc902ace213d3a4f53c9064bc` is not present |
| State, part 2 | 5 | `_r3_r2_support.py:286`: the `redis` package is not installed |

### The one failed gate test

`test_npsc5f_final_head_matches_origin_development` (`test_npsc5f_final_evidence_plane_qualification.py`). Outside CI the test requires `HEAD` to equal `origin/development`. At `13ff5c588e` the log shows `origin/development` `fc5b9bd44a6e3d13c85331f00b30bf2cad5cde0c`; `fc5b9bd44a` is not an ancestor of that SHA, so the test's candidate form would not hold either. At `2ccd753c18` the log shows `origin/development` `8bc5728e1caf56bc30034f9d2b6da116d8e67add`, which moved after the merge. [`OD-AF-14B`](arch_freeze_program/operator_decisions/OD-AF-14B-W7-02-KNOWN-RED-2026-12-18.md) classifies this test ENV for freeze-certifying and FULL runs at a pinned SHA that is not the `development` tip. This targeted local run is neither, so the decision is not applied here and the test counts as **failed**.

## Impacted frozen gate families

From [`INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md`](INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md). Selection is the author's, ambiguity counted as impacted. All gate files below were in the "Frozen gates" run. Files are under `tests/unit/runtime/architecture/` unless a path is given.

| Family | Why | Gate files | Further evidence | Gate result |
| -- | -- | -- | -- | -- |
| 1 Execution ownership | Root port and composition | `test_ee_a1_execution_engine_ownership_certification_gate.py` | Budget, adaptive integration | Passed |
| 2 Zero bypass | Shadow and per-scenario roots | `test_platform_execution_unification_u5_final_zero_bypass.py` | ADAS unit | Passed |
| 3 Governance authorization | Promotion authority | `test_npsc42_h1_governance_boundary_freeze.py` | ADAS and other adaptive unit | Passed; one file named by the matrix does not exist |
| 5 Recovery | Activation reconcile and rollback | `test_npsc5e_final_recovery_plane_qualification_and_freeze.py`, `test_w3_c4_decision_durable_recovery_canonical_wiring.py` | State, parts 1 and 2 | Passed |
| 6 Persistence | Memory, ADAS, profile stores | `test_npsc5f_r1_durable_evidence_persistence_boundary_resignoff.py`, `test_ee_b1_1_persistence_failure_contract.py` | Memory, `ebh_5`, `state_x` | Passed |
| 7 Evidence is not control | Evidence feeds promotion | `test_npsc5f_p0_execution_evidence_architecture_reconciliation.py`, `test_npsc5f_final_evidence_plane_qualification.py` | ADAS unit | **1 failed** (above), the others passed |
| 8 Identity | `caller_id`, `tenant_mismatch` | `test_execution_identity_single_authority_gate.py`, `test_ee_a2_identity_authority_certification.py` | Tenant, Memory | Passed |
| 10 Reliability | Unknown reservation blocks admission | `test_ee_b1_1_failure_semantics_certification.py`, `test_ee_b1_1_shutdown_contract.py` | Budget | Passed |
| 12 Neutrality | Price entries, model pins | `tests/unit/runtime/execution/test_inference_profile_resolution.py` | Budget | Passed |
| 13 Composition | `applications/_shared` | `tests/unit/applications/architecture/test_binding_contract_identity_authority.py`, `test_npsc4_2_residual_compatibility_gate.py` | Compatibility | Passed |
| 14 Nexus | Planner, tool invoker | `test_npsc4_agent_runtime_governance_gate.py` | Adaptive integration | Passed |
| 15 Child execution | Scenario dispatch | `test_platform_execution_unification_u4_child_execution_closure.py`, `test_ee_b1_2_capacity_child_execution_interaction.py` | ADAS unit | Passed |
| 16 Capacity | Model-call reservation | `test_ee_b1_2_capacity_architecture_gate.py`, `test_ee_b1_2_capacity_admission.py` | Budget | Passed |

Families 4 (retry), 9 (tracing), 11 (plugin), 17 (diagnostics) and 18 (inference provider) are not impacted; the first audit agreed, at `311b08fba3`. The product files changed after that audit are in Memory and in adaptive search and promotion.

The matrix also names `tests/unit/contracts/test_decision_contract_architecture_gates.py` for family 3; that file does not exist in the tree.

## Findings of this round

Failed runs are kept. Their logs are in the same directory as above, named `r2-*.log` and `r3-*.log`.

| Run | Outcome | Cause | State now | Log SHA-256 |
| -- | -- | -- | -- | -- |
| Round 2 (`ebfcb52f3e`): compatibility parts 1 and 2, other adaptive, budget, integration | No test ran | pytest admission refused: 10 of 10 machine slots in use | Run later; passed | `96a6783930cecbedd4162ef5c75272f8e14bffb538803f8045c8c4f97218dc4d` (the same for the four logs other than integration); integration: `cd333dea695572cc245da3186a4f1a87b0b8d43badc4db6f690a1057b237d91e` |
| Round 2: tenant | 4 failed, 239 passed | Unregistered tenant carrier: 908 discovered, 907 classified (`AdasDataAuthorization.tenant_id`) | Classified in `76f02326cf`; 243 passed | `0962a6054f63243afd0452a21cb908a68058b252d6da14cd3fc7023e23bf6850` |
| Round 2: frozen gates | 1 failed, 180 passed | The `origin/development` test above | Still fails | `45b015a2fb498d4713fa909ef107c2a3373d7c75a440eed1bc93de75c8f1f083` |
| Round 3: compatibility part 1 | 6 failed, 115 passed | Pins by source line no longer match the changed files | Re-pinned by line only (`f36f5427d6`); 441 passed | `3886c32b9a8b1b26c1aaa0449c90b552032e91b03aad9589f96b9dad7a1ca20b` |
| Round 3: adaptive integration | 4 failed, 160 passed, 1 skipped, 1 xfailed | One W7 test: the harness counted one provider failure where two happened. Three W8 scenario tests: the run prepared no promotion proposal under a lowered golden floor. The strict `xfail` marked the golden floor not applied when a search closes | Fixed in `d67c381c31`; 167 passed, 1 skipped, rerun after the fold | `6920eea8895906c81a9a29693b4a588385b4bdfabc7d46b779feb2dae3e66080` |
| Held-path guard at `13ff5c588e` | 122 paths denied, 119 in the exception | The correction round added `approved.py`, `approved_values.json` and `class_fit.py` under `scripts/qualification/ahe_w7/`, outside the approved path set | Found by the guard. The scope is **not** widened: the three files were folded into already listed files (`b28b1d7ed5`), so no held path is outside the 119 of the exception. Harness and integration rerun | Not a pytest log |

Before this round: the qualification results of [`AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md`](AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md) were taken at `8fb79b51f5`, among them 11 failures in the compatibility group and 4 in one `ebh_5` run. They are not evidence for this state and are not carried. At `84eb97fd6f` the two EBH-7 identity tests failed (below).

## Static checks

At `13ff5c588e`, against the merge base `d500e990301d`. Tools of the main checkout environment: ruff 0.15.20, pyright 1.1.411.

| Check | Scope | Result | Log SHA-256 |
| -- | -- | -- | -- |
| `ruff check` | 231 changed Python files | All checks passed | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
| `ruff format --check` | The same files | 231 already formatted | `ffe4addd568dc877bc3178838726532ea7aa4e8eeb3ba31fe9282127d79e09a3` |
| `pyright` | 94 changed product files (`intergrax/`, `agents/`, `applications/`) | 27 errors; 36 in the 65 of these files that exist at the merge base. Compared by file and message: no new error | `3ff8a6f9f232581b88dd71ff3e5fec138d91b6b876cc9de3e74fab0f11dcf940` |
| Manifest drift (`check_arch_freeze_manifest_drift.py check --root .`, the command of the `arch-freeze-manifest-drift` workflow) | Tree | **FAIL**: `layer_manifest.json` differs from regeneration. Not regenerated; informational | `d86d4d06219fd01dae6609fad79de5b82698efdcfe25d74cdcc3e43110c4b1c0` |

The pyright result is covered by the static-quality exception in [`ARCHITECTURE_REOPEN_AHE.md`](ARCHITECTURE_REOPEN_AHE.md); the gate is not green. These checks were not repeated at the later SHAs, except `ruff check` and `ruff format --check` of the three `ahe_w7` files changed by the W7 tooling fold (`__main__.py`, `campaign.py`, `protocol.py`) at `2ccd753c18`: both passed.

## Not covered

- Suites not listed under "Runs on the final product code" were not run on the final product code; their results carry as described above.
- Full CI was not run.
- No Linux run; all results are from Windows.
- The two EBH-7 identity tests (`test_b5_executable_identity_test_vs_replay_head`, `test_b5_cli_all_pre_pytest_exit_zero`) compare the code with M3 and stay red until the next freeze. They failed at `84eb97fd6f` and were not rerun.
- `development` after `8bc5728e1c` is not in any tested SHA.
- The one changed policy gate test (`test_committed_record_is_active_and_structurally_valid`, now requiring `POST_FREEZE` and a non-empty exception list) must be checked by the auditor for weakening.
- The result ids of the held-path exception `HPX-0001` were recomputed for the same 119 paths; its review file does not exist, so the guard stays red until the independent review is recorded.
- The repair tests for the Memory rollback repeat the old code's SQL; the old code itself is not run.
- Rollback of adaptive signals written by the new code is not tested.
- AHE-G4 / W4-04 is recorded `FAIL`. No W7 measured campaign and no W8 product measurement result is recorded here.
- Production activation is prohibited and not qualified.
- Freeze record update and re-freeze belong to the Operator.
