# ECS-S5-25 (WB11): EVD manifest

Stage: EVD (producer). Machine manifest: `evidence/manifest.json`. Preregistration: `PREREGISTRATION.md`, hash file `PREREGISTRATION.sha256` (committed and pushed in `ce8b857c1` before the run).

## Run identity

| Item | Value |
|---|---|
| Run revision (HEAD of the run) | `ce8b857c1bcb4c6f4ed43af91a2ef53eb8cfd97d` (branch `worktree-agent-afab6f7bf27daa67a`) |
| origin/development at run time | `207f7bf2ebda8f7fa9dbacd399b17042b5241b64` |
| Tree vs origin/development | product tree diff empty (manifest key `diff`) |
| Preregistration check before run | `sha256sum -c`: 3 of 3 files OK |

## Commands, exit codes, digests

| # | Command (full text in `PREREGISTRATION.md`) | Exit | Output file | Output sha256 |
|---|---|---|---|---|
| 1 | `PT25` pytest, 18 files, one invocation, no xdist | 0 (254 passed, 2 skipped, 1482.47 s) | `evidence/cmd1.log` | `a184209a4c9db27b0cc85ecd74f43c32f72ddb3c55687a3756ade20b8f8ce949` |
| 2 | `ST25` static probe | 0 | `evidence/cmd2.log` | `d523f33a622b1cea0e9db86537f8f1777b7dc01548d5d2678b8fe74667c63e8c` |

Artifacts: `evidence/junit.xml` sha256 `469433df7d58712705329e81f2923946954a9010a0a9ac0b6e507d15cd1b14d9`; `evidence/static_results.json` sha256 `d523f33a622b1cea0e9db86537f8f1777b7dc01548d5d2678b8fe74667c63e8c`.

## Per-file pytest results (junit), grouped as preregistered

| Group | File | Passed | Failed | Skipped |
|---|---|---|---|---|
| P0 | tests/qualification/prod_q/test_prod_q_p0_current_head.py | 7 | 0 | 0 |
| P0 | tests/qualification/prod_q/test_prod_q_p0_factory_ast_evidence.py | 20 | 0 | 0 |
| P0 | tests/qualification/prod_q/test_prod_q_p0_fast.py | 7 | 0 | 0 |
| P0 | tests/qualification/prod_q/test_prod_q_p0_integrity.py | 35 | 0 | 2 |
| P0 | tests/qualification/prod_q/test_prod_q_p0_r1_r1_r1_gate.py | 4 | 0 | 0 |
| P0 | tests/qualification/prod_q/test_prod_q_p0_r1_r1_r1_r1_gate.py | 19 | 0 | 0 |
| P0 | tests/qualification/prod_q/test_prod_q_p0_r1_r1_r1_r1_r1_gate.py | 23 | 0 | 0 |
| P0 | tests/qualification/prod_q/test_prod_q_p0_r1_r1_r1_r1_r1_r1_gate.py | 18 | 0 | 0 |
| P23 | tests/qualification/prod_q/test_prod_q_p2_r2_research_hosting_strict_reachability.py | 9 | 0 | 0 |
| P23 | tests/qualification/prod_q/test_prod_q_r1_r7_q_p3_integration_gate.py | 1 | 0 | 0 |
| R5 | tests/qualification/compat_x/test_compat_x_deprecation_r5_p0_gates.py | 37 | 0 | 0 |
| R5 | tests/qualification/compat_x/test_compat_x_deprecation_r5_shim_reconciliation_pure.py | 5 | 0 | 0 |
| R2 | tests/qualification/compat_x/test_compat_x_inventory_gates.py | 35 | 0 | 0 |
| R2 | tests/qualification/compat_x/test_compat_x_persisted_r2_final_gates.py | 14 | 0 | 0 |
| DUP | tests/qualification/ebh_7/test_ebh_7_w4_gov_dup_gates.py | 2 | 0 | 0 |
| other | tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py | 3 | 0 | 0 |
| other | tests/qualification/ent_audit_x/integration/test_ent_audit_cannot_exit_clean_with_skipped_mandatory.py | 1 | 0 | 0 |
| other | tests/qualification/prod_q/test_prod_q_r1_durable_seal_store.py | 14 | 0 | 0 |

The two skips are in `test_prod_q_p0_integrity.py` (`:239` POSIX-only process-group test; `:305` Windows: owned descendant termination cannot be verified without a job-object mechanism, "STOP: ARCHITECTURE DECISION REQUIRED"). They are skips, not failures; they weaken the P0 integrity evidence on Windows and are stated in the disposition.

## Static results (`evidence/static_results.json`)

| Probe | Observation | Label |
|---|---|---|
| a6_007 | synthetic `intergrax/zz_new_product_package_probe/module.py` is returned by `unmapped_product_paths` | `REFUTED_DEFAULT_DENY` |
| a7_037 | 150 markers in 121 files; 0 without reason; 118 files outside the EBH-7 skip register | `CONFIRMED` |
| a1_008 | 225 FRZ rows; 0 rows name any of the 8 stages | `CONFIRMED_NOT_TRACEABLE` |
| a7_003 | reconciliation document found; DG-001, DG-002, OPEN-BP-01 all missing from it | `CONFIRMED_INVENTORY_GAP` |
| a7_007 | product files changed since pins: `202239f7` 1262, `8245b747` 1257, `a2ed11f0` 1257 | `CONFIRMED_PINS_STALE` |
| a2_051 | 9 tracked known-red register files; 0 roadmap lines tie the 47 figure to COMPAT-X-R2-P0-R2 | `REGISTER_PRESENT` |
