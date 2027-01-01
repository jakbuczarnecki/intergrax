# Adaptive Harness publication: post-freeze recertification record

Specification: [`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md), section 1.8b, phase C.

Status: **recorded by the implementing side, with three rows PENDING.** This is evidence for the independent auditor. It is not a certification, not an approval and not an independent review, and it claims no pass of gate G4 or G6. **AHE-G4 / W4-04 stays `FAIL`.** The Operator approved the exception under [`OD-AHE-01`](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md), conditional on the independent audit; the first audit returned `FAIL`.

Companion: [`ARCHITECTURE_REOPEN_AHE.md`](ARCHITECTURE_REOPEN_AHE.md) (per-path classification).

## Tested state

| Item | Value |
| -- | -- |
| Final product code SHA | `13ff5c588ef353ce50031f97bca97daac1d4f774` |
| Later commits | Tests, fixtures, documents and the freeze record; the W7 tooling fold (see "Findings of this round") also changes harness files under `scripts/qualification/ahe_w7/` |
| Merge base with `development` | `d500e990301d1abe0ead05cbc3831eb94f038a18` |
| Freeze baseline `G2` | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Date of the runs | 2027-01-01, Windows, Python 3.12, one file list per run, no `-n` |

Command of every run, with the paths listed per row:

`uv run --offline --no-sync --with langchain-core==1.3.3 pytest <paths> -q` (the `ebh_5` run adds `--with duckdb`), started through `python scripts/hooks/igx_bounded.py run`.

The pytest logs carry no commit SHA. The runs started after the commit of `13ff5c588e` in the same worktree; only the gates log prints the tested `HEAD`, in its failure message. Logs are kept outside the repository (`.tmp/session/tasks/r4-<group>.log` of the implementing worktree), with their SHA-256 below.

## Results at `13ff5c588e`

| Group | Paths | Result | Log SHA-256 |
| -- | -- | -- | -- |
| ADAS unit | `tests/unit/runtime/adaptive/agent_design_search` | 2025 passed | `64aab7ef37daa7e3fe757985927e667ab33627ddbb80a61453961f40023c3b6e` |
| Other adaptive unit | `tests/unit/runtime/adaptive`, without `agent_design_search` | 262 passed | `2823733aca04a8d78433603e3bec892dcbb3ede8d1af2f3784dbfba24bde6534` |
| Adaptive integration | `tests/integration/runtime/adaptive` | 167 passed, 1 skipped. **PENDING: rerun after the W7 tooling fold** | `94d10415c5796e8939b1dd9edb28a0a60a4d9f79b824f4c8d4fcd3d1478ce310` |
| Harness (W7 and W8 tooling) | `tests/unit/qualification/test_ahe_w7_campaign.py`, `test_ahe_w7_repairs.py`, `test_ahe_w7_tooling.py`, `test_ahe_w8_tooling.py` | 123 passed. **PENDING: rerun after the W7 tooling fold** | `c592bdb9ba802d223a6790f9154bc3e713c7be303bef9b35fb36ee1b9a367d2c` |
| Memory | `tests/unit/memory` | 849 passed, 1 skipped | `c2398cae75109bc113cf303fa80f5b374d6e78bfcdbf1a90806085475e962c8a` |
| Budget | `tests/unit/runtime/execution/budget` | 218 passed | `d8d4909a1d2dd6fb1e5d4935cbdbe16b58a68b897dd748596b3b9c090ee1749e` |
| Persistence | `tests/qualification/ebh_5` | 248 passed | `0e7cd9b8e6ef6eb70811a2e28ef9589cd2034f02ff34a2b5696fc69c2a765c13` |
| Tenant | `tests/qualification/tenant_x` | 243 passed | `df2d8cbcc4eedac098e8483312e7e910cc7fed0f207591d801f4a40e4dd0e6c0` |
| State, part 1 | 6 files of `tests/qualification/state_x` | 223 passed | `7e52386534c7c51ff8da570e075d6cd93ea2027b99084d9a1dbc506ba79a27a5` |
| State, part 2 | 7 files of `tests/qualification/state_x` | 524 passed, 6 skipped | `696c2e8d0aa9cb5fc6cdb535f7176e803de3a65e4e07a0c14152e09bed7283ac` |
| Frozen gates | The 21 files of the family table below | 180 passed, **1 failed** | `8b141041a23b59a11a38afef84fb27c53d88df7d2f47e067edd91096540bb8ac` |
| Compatibility | `tests/qualification/compat_x` | **PENDING: compat_x final run** | PENDING |

### Skips

| Group | Count | Reason printed by the run |
| -- | -- | -- |
| Adaptive integration | 1 | `test_ahs_w7_lab_host_path.py:438`: the `anthropic` package is not installed |
| Memory | 1 | `test_mem_final_audit_5b_sqlite_durable_reference.py:278`: read-only `chmod` semantics are not reliable on Windows |
| State, part 2 | 1 | `test_state_x_final_r1_r1_soundness.py:168`: the baseline worktree at `4ed4c01d3ce5417fc902ace213d3a4f53c9064bc` is not present |
| State, part 2 | 5 | `_r3_r2_support.py:286`: the `redis` package is not installed |

### The one failed gate test

`test_npsc5f_final_head_matches_origin_development` (`test_npsc5f_final_evidence_plane_qualification.py`). Outside CI the test requires `HEAD` to equal `origin/development`. The log shows `HEAD` `13ff5c588e` against `origin/development` `fc5b9bd44a6e3d13c85331f00b30bf2cad5cde0c`. [`OD-AF-14B`](arch_freeze_program/operator_decisions/OD-AF-14B-W7-02-KNOWN-RED-2026-12-18.md) classifies this test ENV for freeze-certifying and FULL runs at a pinned SHA that is not the `development` tip. This targeted local run is neither, so the decision is not applied here and the test counts as **failed**. `fc5b9bd44a` is also not an ancestor of `13ff5c588e`, so the test's candidate form would not hold either.

## Impacted frozen gate families

From [`INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md`](INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md). Selection is the author's, ambiguity counted as impacted. All gate files below were in the "Frozen gates" run. Files are under `tests/unit/runtime/architecture/` unless a path is given.

| Family | Why | Gate files | Further evidence | Gate result |
| -- | -- | -- | -- | -- |
| 1 Execution ownership | Root port and composition | `test_ee_a1_execution_engine_ownership_certification_gate.py` | Budget, adaptive integration (PENDING) | Passed |
| 2 Zero bypass | Shadow and per-scenario roots | `test_platform_execution_unification_u5_final_zero_bypass.py` | ADAS unit | Passed |
| 3 Governance authorization | Promotion authority | `test_npsc42_h1_governance_boundary_freeze.py` | ADAS and other adaptive unit | Passed; one file named by the matrix does not exist |
| 5 Recovery | Activation reconcile and rollback | `test_npsc5e_final_recovery_plane_qualification_and_freeze.py`, `test_w3_c4_decision_durable_recovery_canonical_wiring.py` | State, parts 1 and 2 | Passed |
| 6 Persistence | Memory, ADAS, profile stores | `test_npsc5f_r1_durable_evidence_persistence_boundary_resignoff.py`, `test_ee_b1_1_persistence_failure_contract.py` | Memory, `ebh_5`, `state_x` | Passed |
| 7 Evidence is not control | Evidence feeds promotion | `test_npsc5f_p0_execution_evidence_architecture_reconciliation.py`, `test_npsc5f_final_evidence_plane_qualification.py` | ADAS unit | **1 failed** (above), the others passed |
| 8 Identity | `caller_id`, `tenant_mismatch` | `test_execution_identity_single_authority_gate.py`, `test_ee_a2_identity_authority_certification.py` | Tenant, Memory | Passed |
| 10 Reliability | Unknown reservation blocks admission | `test_ee_b1_1_failure_semantics_certification.py`, `test_ee_b1_1_shutdown_contract.py` | Budget | Passed |
| 12 Neutrality | Price entries, model pins | `tests/unit/runtime/execution/test_inference_profile_resolution.py` | Budget | Passed |
| 13 Composition | `applications/_shared` | `tests/unit/applications/architecture/test_binding_contract_identity_authority.py`, `test_npsc4_2_residual_compatibility_gate.py` | Compatibility (PENDING) | Passed |
| 14 Nexus | Planner, tool invoker | `test_npsc4_agent_runtime_governance_gate.py` | Adaptive integration (PENDING) | Passed |
| 15 Child execution | Scenario dispatch | `test_platform_execution_unification_u4_child_execution_closure.py`, `test_ee_b1_2_capacity_child_execution_interaction.py` | ADAS unit | Passed |
| 16 Capacity | Model-call reservation | `test_ee_b1_2_capacity_architecture_gate.py`, `test_ee_b1_2_capacity_admission.py` | Budget | Passed |

Families 4 (retry), 9 (tracing), 11 (plugin), 17 (diagnostics) and 18 (inference provider) are not impacted; the first audit agreed, at `311b08fba3`. The product files changed after that audit are in Memory and in adaptive search and promotion.

The matrix also names `tests/unit/contracts/test_decision_contract_architecture_gates.py` for family 3; that file does not exist in the tree.

## Findings of this round

Failed runs are kept. Their logs are in the same directory as above, named `r2-*.log` and `r3-*.log`.

| Run | Outcome | Cause | State at `13ff5c588e` | Log SHA-256 |
| -- | -- | -- | -- | -- |
| Round 2 (`ebfcb52f3e`): compatibility parts 1 and 2, other adaptive, budget, integration | No test ran | pytest admission refused: 10 of 10 machine slots in use | Run later; compatibility result PENDING | `96a6783930cecbedd4162ef5c75272f8e14bffb538803f8045c8c4f97218dc4d` (the same for the four logs other than integration); integration: `cd333dea695572cc245da3186a4f1a87b0b8d43badc4db6f690a1057b237d91e` |
| Round 2: tenant | 4 failed, 239 passed | Unregistered tenant carrier: 908 discovered, 907 classified (`AdasDataAuthorization.tenant_id`) | Classified in `76f02326cf`; 243 passed | `0962a6054f63243afd0452a21cb908a68058b252d6da14cd3fc7023e23bf6850` |
| Round 2: frozen gates | 1 failed, 180 passed | The `origin/development` test above | Still fails | `45b015a2fb498d4713fa909ef107c2a3373d7c75a440eed1bc93de75c8f1f083` |
| Round 3: compatibility part 1 | 6 failed, 115 passed | Pins by source line no longer match the changed files | **PENDING: compat_x final run** | `3886c32b9a8b1b26c1aaa0449c90b552032e91b03aad9589f96b9dad7a1ca20b` |
| Round 3: adaptive integration | 4 failed, 160 passed, 1 skipped, 1 xfailed | One W7 test: the harness counted one provider failure where two happened. Three W8 scenario tests: the run prepared no promotion proposal under a lowered golden floor. The strict `xfail` marked the golden floor not applied when a search closes | Fixed in `d67c381c31`; 167 passed, 1 skipped (rerun PENDING after the fold) | `6920eea8895906c81a9a29693b4a588385b4bdfabc7d46b779feb2dae3e66080` |
| Held-path guard at `13ff5c588e` | 122 paths denied, 119 in the exception | The correction round added `approved.py`, `approved_values.json` and `class_fit.py` under `scripts/qualification/ahe_w7/`, outside the approved path set | Found by the guard. The scope is **not** widened: the three files are being folded into already listed files. Harness and integration rows PENDING | Not a pytest log |

Before this round: the qualification results of [`AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md`](AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md) were taken at `8fb79b51f5`, among them 11 failures in the compatibility group and 4 in one `ebh_5` run. They are not evidence for this state and are not carried. At `84eb97fd6f` the two EBH-7 identity tests failed (below).

## Static checks

At `13ff5c588e`, against the merge base `d500e990301d`. Tools of the main checkout environment: ruff 0.15.20, pyright 1.1.411.

| Check | Scope | Result | Log SHA-256 |
| -- | -- | -- | -- |
| `ruff check` | 231 changed Python files | All checks passed | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
| `ruff format --check` | The same files | 231 already formatted | `ffe4addd568dc877bc3178838726532ea7aa4e8eeb3ba31fe9282127d79e09a3` |
| `pyright` | 94 changed product files (`intergrax/`, `agents/`, `applications/`) | 27 errors; 36 in the 65 of these files that exist at the merge base. Compared by file and message: no new error | `3ff8a6f9f232581b88dd71ff3e5fec138d91b6b876cc9de3e74fab0f11dcf940` |
| Manifest drift (`check_arch_freeze_manifest_drift.py check --root .`, the command of the `arch-freeze-manifest-drift` workflow) | Tree | **FAIL**: `layer_manifest.json` differs from regeneration. Not regenerated; informational | `d86d4d06219fd01dae6609fad79de5b82698efdcfe25d74cdcc3e43110c4b1c0` |

The pyright result is covered by the static-quality exception in [`ARCHITECTURE_REOPEN_AHE.md`](ARCHITECTURE_REOPEN_AHE.md); the gate is not green.

## Not covered

- The three PENDING rows: compatibility, adaptive integration rerun, harness rerun.
- Full CI was not run.
- No Linux run; all results are from Windows.
- The two EBH-7 identity tests (`test_b5_executable_identity_test_vs_replay_head`, `test_b5_cli_all_pre_pytest_exit_zero`) compare the code with M3 and stay red until the next freeze. They failed at `84eb97fd6f` and were not rerun.
- `development` moved to `fc5b9bd44a` after the merge base; that state is not in the tested SHA and was not tested.
- `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` was not rerun at this SHA. Its one changed test (`test_committed_record_is_active_and_structurally_valid`, now requiring `POST_FREEZE` and a non-empty exception list) must be checked by the auditor for weakening.
- The held-path exception `HPX-0001` still records results from before the correction round, and its review file does not exist. The guard stays red until both are settled.
- The repair tests for the Memory rollback repeat the old code's SQL; the old code itself is not run.
- Rollback of adaptive signals written by the new code is not tested.
- AHE-G4 / W4-04 is recorded `FAIL`. No W7 measured campaign and no W8 product measurement result is recorded here.
- Production activation is prohibited and not qualified.
- Freeze record update and re-freeze belong to the Operator.
