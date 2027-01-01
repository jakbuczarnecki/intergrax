# Adaptive Harness publication: post-freeze recertification coverage

Specification: [`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md), section 1.8b, phase C.

Status: **INCOMPLETE. Recertification has not been performed.** This document maps existing evidence to the changed surface and lists what is missing. It grants no verdict, approval or review. The Operator approved the exception under [`OD-AHE-01`](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md), conditional on the independent audit.

Companion: [`ARCHITECTURE_REOPEN_AHE.md`](ARCHITECTURE_REOPEN_AHE.md) (per-path classification).

SHAs: head of the product surface `84eb97fd6ff44c3de6291fbb99a7989d5df4d4ac` (merge of `development` `fb1c4a0d09b9fb1df0ab5ce72383dc5e877b3503` into `c42aacb66062f444f2ae3195cc8f20757bde0326`); `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`.

## Carry rule

Evidence is carried only if its inputs are equal. Inputs were compared as the Python import closure of the test files (repository modules and `conftest.py` files) against `git diff <evidence SHA> 84eb97fd`. Data files read at run time are not covered by that method.

## Recorded evidence

Source: `AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md` (qualification SHA `8fb79b51f5b16b7196dc2535acaa848036e61152`, an ancestor of the head) and `AHE_CONSOLIDATED_GATE_DECISION_RECORD.md`. The review named there is by an automated agent, not an independent human or organisation. JUnit files are outside the repository.

| Evidence (recorded counts tests/failures/errors/skips) | Surface it covers | Changed files in its import closure since that SHA | Holds at head? |
| -- | -- | -- | -- |
| u1 ADAS unit 1787/0/0/0 | `agent_design_search` | 71 | No |
| u2 W7 and W8 tooling 85/0/0/0 | `ahe_w7`, `ahe_w8` | 67 | No |
| u4 integration 97/0/0/0 | Adaptive lifecycle | 75 | No |
| u6 architecture, root port, execution contracts 47/0/0/0 | Execution | not computed, so not carried | No |
| u7 compat_x and others 80/11/0/0 | Compatibility | not computed, so not carried | No (and it had 11 failures) |
| t3 memory 215/0/0/0 (SHA `eb7145dc43`) | Trusted experience | 55 | No |
| t5 other adaptive 261/0/0/0 | Adaptive core | 45 | No |
| t8 state_x, tenant_x 118/0/0/1 | State, tenant isolation | 37 | No |
| t9, t9b ebh_5 248/4/0/0 and 137/0/0/0 | Persistence | 36 | No |
| t10 budget 218/0/0/0 | Aggregate accounting | 34 | No |
| `ahe_w4` LAB run, result `no_effect_shown`; W4-04 verdict **FAIL** | Experience effect | not computed | Verdict stands as recorded; no PASS exists |
| CI "Regression gate" run 52000869718, jobs ci-smoke and adas-tests | Smoke, ADAS | head differs | No |

Verdicts recorded at that SHA (W2-CERT, G3, G5, W6-06 isolation: `PASS_WITH_FINDINGS`; G4: `FAIL`) apply to that SHA only. They are not claimed for this head.

Supporting position records (statements, not test evidence): `ahe_w6/AHS_W6_06_HARDENING_MATRIX.md` (deferrals D-1, D-2, D-6, D-7, D-8; no PASS claimed), `ahe_w6/AHS_W6_08_ACTIVATION_POSITION.md` (production activation prohibited).

Later runs by the implementing sessions (for example at `c42aacb660`, `762a5328d3`, `7a6aff3a83`) have no qualification record under `ahe_*` and are **not counted as evidence** here.

### Input equivalence with `7a6aff3a83`

`git diff --name-only 7a6aff3a83 84eb97fd6f` shows no file under `intergrax/` or `agents/`. The local product test run at `7a6aff3a83` reported 3023 passed, 2 skipped. That is a run of the implementing side without a qualification record. Tests which import `scripts/qualification/ahe_w7` or `ahe_w8` are not carried, because files there differ; test files changed since that SHA are not carried either.

## Runs made at the merge commit `84eb97fd` for this publication

| File | Result |
| -- | -- |
| `tests/qualification/ent_audit_x/integration/test_baseline_bootstrap.py` | 2 passed |
| `tests/qualification/ent_audit_x/unit/test_promote_baseline_repo_root.py` | 2 passed |
| `tests/qualification/ebh_7/test_ebh_7_p03_b5_immutable_gates.py` | 11 passed, **2 failed** |

The two failures (`test_b5_executable_identity_test_vs_replay_head`, `test_b5_cli_all_pre_pytest_exit_zero`) report "Executable tree identity violated" against `TEST_EXECUTION_SHA` `af686cd497` of `ebh_7_p03_independent_replay/MANIFEST.json`. The identity verifier run in `--mode identity` also fails for `origin/development` at the merged SHA, so a part of the violation exists without this change; the head additionally lists product files of this change. The two tests were not run on `development` itself. The gate was not edited.

Held-path guard: at `c42aacb660`, 119 held paths denied (phase `FREEZE_HOLD`). The merge changed no held blob. Manifest drift check at `c42aacb660`: `layer_manifest.json` differs (unit file counts); not regenerated.

### Gate runs

Run with `uv run --offline --no-sync --with langchain-core==1.3.3 pytest`. JUnit files and logs are outside the repository (`.tmp/session/ahe/gates/`); the digest is the first 16 characters of SHA-256.

| Run | Content | Result | Digest |
| -- | -- | -- | -- |
| `architecture` | The 19 files of the family table below, except family 12 and the binding file of family 13 | 163 passed, **1 failed** | `fa36b4a1364765c5` |
| `inference` | Family 12 | 14 passed | `b847096b0891409e` |
| `binding` | Binding contract file of family 13 | 3 passed | `d3f8d5d0dc0ddbe6` |
| `policy` | `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | 64 passed | `2fa05e1e471aa509` |

The failure is `test_npsc5f_final_head_matches_origin_development`: it compares `HEAD` with `origin/development` and is red on any unmerged branch (recorded class `OD-AF-14B`). It is not counted as passed.

The 64 passed of the `policy` run is from before the record change. With the phase change, one test of that file was changed: `test_committed_record_is_active_and_structurally_valid` pinned the state before `OD-AHE-01` (`FREEZE_HOLD`, empty exception list). It now requires `POST_FREEZE` exactly and a non-empty, well-formed exception list with four distinct existing reference files. The guard and all other tests are unchanged. The independent auditor must check that this change does not weaken the gate. Until the review file of `HPX-0001` exists, this test fails.

## Impacted frozen gate families

From [`INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md`](INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md). Selection is the author's, ambiguity counted as impacted. The runs are in "Gate runs" above.

| Family | Why | Command (`uv run pytest ... -q`) |
| -- | -- | -- |
| 1 Execution ownership | Root port and composition | `tests/unit/runtime/architecture/test_ee_a1_execution_engine_ownership_certification_gate.py` |
| 2 Zero bypass | Shadow and per-scenario roots | `tests/unit/runtime/architecture/test_platform_execution_unification_u5_final_zero_bypass.py` |
| 3 Governance authorization | Promotion authority | `tests/unit/runtime/architecture/test_npsc42_h1_governance_boundary_freeze.py` |
| 5 Recovery | Activation reconcile and rollback | `tests/unit/runtime/architecture/test_npsc5e_final_recovery_plane_qualification_and_freeze.py tests/unit/runtime/architecture/test_w3_c4_decision_durable_recovery_canonical_wiring.py` |
| 6 Persistence | Memory, ADAS, profile stores | `tests/unit/runtime/architecture/test_npsc5f_r1_durable_evidence_persistence_boundary_resignoff.py tests/unit/runtime/architecture/test_ee_b1_1_persistence_failure_contract.py` |
| 7 Evidence is not control | Evidence feeds promotion | `tests/unit/runtime/architecture/test_npsc5f_p0_execution_evidence_architecture_reconciliation.py tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py` |
| 8 Identity | `caller_id`, `tenant_mismatch` | `tests/unit/runtime/architecture/test_execution_identity_single_authority_gate.py tests/unit/runtime/architecture/test_ee_a2_identity_authority_certification.py` |
| 10 Reliability | Unknown reservation blocks admission | `tests/unit/runtime/architecture/test_ee_b1_1_failure_semantics_certification.py tests/unit/runtime/architecture/test_ee_b1_1_shutdown_contract.py` |
| 12 Neutrality | Price entries, model pins | `tests/unit/runtime/execution/test_inference_profile_resolution.py` |
| 13 Composition | `applications/_shared` | `tests/unit/applications/architecture/test_binding_contract_identity_authority.py tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py` |
| 14 Nexus | Planner, tool invoker | `tests/unit/runtime/architecture/test_npsc4_agent_runtime_governance_gate.py` |
| 15 Child execution | Scenario dispatch | `tests/unit/runtime/architecture/test_platform_execution_unification_u4_child_execution_closure.py tests/unit/runtime/architecture/test_ee_b1_2_capacity_child_execution_interaction.py` |
| 16 Capacity | Model-call reservation | `tests/unit/runtime/architecture/test_ee_b1_2_capacity_architecture_gate.py tests/unit/runtime/architecture/test_ee_b1_2_capacity_admission.py` |

Families 4 (retry), 9 (tracing), 11 (plugin), 17 (diagnostics) and 18 (inference provider) were not identified as impacted; the independent review should confirm this. The matrix also names `tests/unit/contracts/test_decision_contract_architecture_gates.py` for family 3; that file does not exist in the tree.

## Not covered

Each item is open. Run one line at a time; broad runs are Operator-mode or CI.

| Gap | Command or action |
| -- | -- |
| Gate family 7: one red test (`test_npsc5f_final_head_matches_origin_development`) | Re-run after the merge |
| Missing gate file of family 3 | `tests/unit/contracts/test_decision_contract_architecture_gates.py` is named by the matrix and is not in the tree |
| ADAS unit | `uv run pytest tests/unit/runtime/adaptive/agent_design_search -q` |
| Other adaptive unit | `uv run pytest tests/unit/runtime/adaptive --ignore=tests/unit/runtime/adaptive/agent_design_search -q` |
| Memory | `uv run pytest tests/unit/memory -q` |
| Budget | `uv run pytest tests/unit/runtime/execution/budget -q` |
| Adaptive integration | `uv run pytest tests/integration/runtime/adaptive -q` |
| W7 harness | `uv run pytest tests/unit/qualification/test_ahe_w7_campaign.py -q` |
| Compatibility | `uv run pytest tests/qualification/compat_x -q` |
| State and tenant | `uv run pytest tests/qualification/state_x -q` then `uv run pytest tests/qualification/tenant_x -q` |
| Persistence | `uv run pytest tests/qualification/ebh_5 -q` (needs `duckdb`) |
| Held-path guard at the final head | `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` |
| Manifest drift | `uv run python -m scripts.maintenance.check_arch_freeze_manifest_drift check --root .` |
| Static quality | `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright` |
| EBH-7 identity (2 red tests) | Needs an Operator decision on the ladder; not a fix in this change |
| Independent audit (classes B and C) | Reviewer not appointed; no review record exists |
| Independent review file of `HPX-0001` | Without it the held-path guard stays red |
| Contract version for the incompatible `TrustedExperiencePort` change | Design item |
| Older code against migrated databases (rollback) | No test |
| AHE-G4 / W4-04 | Recorded `FAIL` |
| W7 measured campaign, W8 product measurements | No run recorded here |
| Production activation | Prohibited; not qualified |
| Freeze record update and re-freeze | Only after the above, by the Operator |
