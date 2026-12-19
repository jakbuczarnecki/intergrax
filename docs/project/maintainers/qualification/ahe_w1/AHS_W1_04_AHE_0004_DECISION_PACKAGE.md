# AHS-W1-04: AHE-0004 acceptance decision package

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W1-04; contract C-DEC; evidence V-DEC; RM section 10 W2 first stage; H10, H14).

This package is a proposal for the AHE-0004 acceptance authority (Operator/Architect). It records no decision. The "Decision" section below is empty and is filled only by that authority. Nothing here is a qualification, certification or acceptance verdict, and no historical record is rewritten.

## 1. Subject and binding

- Subject: AHE-0004, the W1 resource and evidence handling correction. Its rows R01-R04 are bound in `../ahe_w0/AHS_W0_03_W1_CONTRACT_MAPPING.md`.
- Witness record: `docs/project/maintainers/qualification/ahe_w1/AHS_W1_01_WITNESS_MATRIX.md` (section 1, rows AHE-0004 R01-R04), as hardened by AHS-W1-01 (merge `3de73c05c219321a922bbe2c814de91a2d12aa23`; first delivery PR #1879, merge commit `471ef7e06caf0f84bd0fa942076b796e0d6233d8`).
- Package prepared at origin/development `3de73c05c219321a922bbe2c814de91a2d12aa23`. Tests and matrix only; no product code was changed by this package.
- Node notation as in the matrix: `U` = `tests/unit/runtime/adaptive/agent_design_search`, `I` = `tests/integration/runtime/adaptive/agent_design_search`.

## 2. Judgement against the R01-R04 witnesses

| Row | Witness nodes (matrix section 1) | Judgement |
|---|---|---|
| R01 baseline accounting failure | `U/test_search_controller.py::test_incomplete_baseline_accounting_blocks_candidate`; `I/test_w1_section_530_witnesses.py::test_missing_baseline_accounting_prevents_the_candidate_root` | Executed witnesses exist at unit and integration level. |
| R02 candidate accounting failure | `I/test_minimum_adaptive_loop.py::test_incomplete_candidate_accounting_prevents_selection`; `U/test_search_controller.py::test_arm_failure_keeps_dispatched_evidence` (candidate_failed and candidate_exception cases) | Executed witnesses exist. |
| R03 search-wide observations after second-arm failure | `U/test_search_policy.py::test_failed_second_reconciliation_preserves_aggregate_observations` | One executed unit witness. |
| R04 fully evidenced behavior unchanged | `I/test_minimum_adaptive_loop.py::test_positive_witness_select_candidate_and_archive_restart`; `I/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` | Executed integration witnesses (positive path). |

Run of the seven distinct nodes above at `3de73c05c219321a922bbe2c814de91a2d12aa23` in this worktree (one pytest call, no xdist, no provider calls): 17 passed, 0 failed (the nodes include parametrized cases). The matrix guard `U/test_w1_witness_matrix.py` additionally checks that every named node exists.

Observations that bear on the decision, none of which changes an R01-R04 row:

- The matrix itself states it issues no acceptance verdict; acceptance stays with this stage.
- Historical state (`W1_W2B01_CURRENT_STATE.md` section 4, W0 mapping F-M3): AHE-0004 and AHE-0005 reports are PARTIAL (CP01 pending, CP04 not met, enterprise audit FAIL for AHE-0004). Those historical records stay as recorded. The replay of R01-R04 at the W1Q SHA (`W1_W2B01_REPLAY_RESULT.json`, exit 0 each) is a separate earlier observation, not a verifier receipt.
- Independent certification (W1-CERT, CI collection, the open AUD-08 product-write-set pyright residual of 11 errors, AUD-09) belongs to AHS-W1-02, AHS-W1-03 and AHS-W1-05, not to the R01-R04 judgement.

## 3. Recommended decision

Recommendation: **ACCEPT** AHE-0004.

Reasons:

1. Each of R01-R04 is carried by at least one executed, named test node, none by a written argument alone.
2. The witnesses cover both the failure behaviors (R01-R03) and the unchanged positive behavior (R04), so the correction is shown without regression of the evidenced path.
3. The node set is bound to an exact SHA and guarded by a matrix test, so a rename or deletion fails.
4. The open items (historical findings, AUD-08 residual, W1-CERT) are not R01-R04 rows; they are tracked in AHS-W1-02/-03/-05 and in the position statement `AHS_W1_04_HISTORICAL_FINDING_POSITION.md`, and are not preconditions of this acceptance.

Caveat for the authority: ACCEPT here covers the AHE-0004 R01-R04 behavior only. It does not accept W1 (AHE-W1-01..05), does not settle F-AHE-05, F-AHE-08, AUD-11 or AUD-12, and does not qualify the already merged W2-B01 code (RC-4; AHS-W2-01..05 requalify it).

Alternative: **REJECT** if the authority requires the historical CP01/CP04 and enterprise-audit gaps of the AHE-0004 REPORT closed first. Those cannot be re-run after the fact, so REJECT would hold W2 until a replacement record is accepted.

## 4. Consequence

- ACCEPTED: recorded and carried forward by AHS-W1-06; only then may AHS-W2-01 start (RM section 10, first W2 stage). The AHS-W1-06 criterion is met only by a record that states ACCEPTED, recorded by the acceptance authority and citing the R01-R04 witnesses.
- REJECTED, or no record: AHS-W2-01 does not start. Completing AHS-W1-04 (this package and the position statement) never stands for acceptance.

## 5. Decision

Decision recorded on 2026-12-14 (Operator statement, English rendering: "Accept recommendations"), accepting the recommendation of section 3.

- Deciding authority: the Operator, also acting as Architect and domain owner (the AHE-0004 acceptance authority per C-DEC).
- Options considered: ACCEPT (recommended, section 3) and REJECT (section 3, alternative).
- Chosen option: **ACCEPTED** (AHE-0004, R01-R04 behavior only, with the caveat of section 3).
- Binding SHA: `3de73c05c219321a922bbe2c814de91a2d12aa23` (the exact SHA judged in section 1 against the R01-R04 witnesses).
- Date: 2026-12-14
- Consequence: section 4, ACCEPTED branch. AHS-W1-06 may now carry this record forward, and then AHS-W2-01 may proceed.
- Notes:
  - The historical PARTIAL and FAIL positions (section 2, historical state) are unchanged and stay as recorded.
  - No qualification PASS is claimed. W1-CERT stays with AHS-W1-02, AHS-W1-03 and AHS-W1-05.
  - The acceptance does not accept W1 (AHE-W1-01..05), does not settle F-AHE-05, F-AHE-08, AUD-11 or AUD-12, and does not qualify the already integrated W2-B01 code (caveat of section 3).
