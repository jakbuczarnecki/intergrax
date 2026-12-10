# ECS-S5-26 (WB12): EVD manifest

Stage: EVD (producer). Machine manifest: `evidence/manifest.json`. Preregistration: `PREREGISTRATION.md`, hash file `PREREGISTRATION.sha256` (committed and pushed in `48aaf49c1` before the run; the run is the one started after that push).

## Run identity

| Item | Value |
|---|---|
| Run revision (HEAD of the run) | `48aaf49c113a80c5b688aac13507859d0c13ed96` (branch `worktree-agent-afab6f7bf27daa67a`) |
| origin/development at run time | `b7e40b2394fef5a938c152d8f3e2bdfab15d4c37` |
| Deviation from the revision rule | origin/development moved after the branch was merged: 6 files differ (`intergrax/providers/llm_guardrail/_factory.py`, `intergrax/runtime/long_running/uncertain_reconciler.py`, `intergrax/runtime/long_running/wiring.py`, and 3 tests: afs_w3_05 selector matrix, global settings env override, rw_recovery_uncertain_wiring). None is a `PT26` file or a surface named in the static results. AUD binds to `48aaf49c1`. |
| Preregistration check before run | `sha256sum -c`: 3 of 3 files OK |

## Commands, exit codes, digests

| # | Command (full text in `PREREGISTRATION.md`) | Exit | Output file | Output sha256 |
|---|---|---|---|---|
| 1 | `PT26` pytest, 8 files, one invocation, no xdist | 0 (49 passed, 1 skipped, 69.25 s) | `evidence/cmd1.log` | `2e334728d29597fe1af7a8c13c9d4d7846c6decbb9ee25d625425fb507b6a32d` |
| 2 | `ST26` static probe | 0 | `evidence/cmd2.log` | `cbe86d792320fe7824de7306e6209fe1d03ac02e2905734b39dfc05962814c67` |

Artifacts: `evidence/junit.xml` sha256 `3846d580688b68b10cc393344602494bd259d3d0c531cb9b65c23db49eb2c8eb`; `evidence/static_results.json` sha256 `cbe86d792320fe7824de7306e6209fe1d03ac02e2905734b39dfc05962814c67`.

## Per-file pytest results (junit)

| File | Passed | Failed | Skipped |
|---|---|---|---|
| tests/qualification/dup_x/test_dup_x_closed_world_integrity.py | 8 | 0 | 0 |
| tests/qualification/dup_x/test_dup_x_mechanical_exit_gates.py (NPSC) | 12 | 0 | 0 |
| tests/qualification/dup_x/test_dup_x_npsc_boundary_gates.py (NPSC) | 2 | 0 | 0 |
| tests/qualification/dup_x/test_dup_x_wave_b_authority_gates.py | 5 | 0 | 0 |
| tests/qualification/ebh_7/test_ebh_7_w3_npsc_gates.py (NPSC) | 2 | 0 | 0 |
| tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_dup_01.py | 0 | 0 | 1 |
| tests/qualification/pdc_x/p6_repair/test_p6r_trace_alias_callers.py | 14 | 0 | 0 |
| tests/unit/proofs/receipts/test_proof_receipts_contract.py (PRC) | 6 | 0 | 0 |

The skip: `test_ent_a_ent_a_dup_01.py:13`, "semantic gate matrix requires ENT_AUDIT_X_SEMANTIC=1"; the semantic matrix was not run.

## Static results (`evidence/static_results.json`)

| Probe | Observation | Label |
|---|---|---|
| a3_019 | 47 PASS rows; 19 without a bound SHA; 28 with product commits since their SHA; 7 distinct SHAs | `CONFIRMED_STALE_OR_UNBOUND_ROW_EVIDENCE` |
| a4_039 | `ProofReceipt` defined in `intergrax/contracts/execution_evidence/receipt.py` and `intergrax/proofs/receipts/contracts.py`; `ProofReceiptStore` in `intergrax/proofs/receipts/store.py` and `applications/governed_contractor_application/host/stores.py` | `CONFIRMED_NAME_COLLISION` |
| a4_047 | 15 scenario-named modules in 12 groups; no owner document | `CONFIRMED_NO_OWNER_DOC` |
| a5_010 | 168 product modules added since pin `a7d83925`; 3 colliding public class names (`GraphEdge`, `GraphNode`, `PromotionStage`) | `CONFIRMED_CANDIDATE_DUPLICATES` |
| a8_020 | `bound_tenant_id` present in both LCI adapters; 5 of 6 token-optimization receipt classes without a tenant field; 0 roadmap/FRZ tracking mentions | `CONFIRMED` |
| a2_031 | 3 roadmap lines still record NPSC-4.2 as FAIL (`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:542`, `:618`, `:679`) | `FAIL_TEXT_PRESENT` |
