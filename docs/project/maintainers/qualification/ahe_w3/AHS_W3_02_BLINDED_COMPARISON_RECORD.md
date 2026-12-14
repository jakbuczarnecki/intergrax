# AHS-W3-02: blinded pairwise comparison

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W3-02; contracts C-PROD, AHE-I6; evidence V-PROD).
Requirements: RM section 9 W3 and section 7.3, TR section 7.4.
Status: `IMPLEMENTED_PENDING_QUALIFICATION`. Independent acceptance is not recorded here (H7).

## Reuse decision

| Capability | Owner |
|---|---|
| Blinding of arm identity, configuration and order (keyed label, token redaction, digest check) | existing `agent_design_search/blinded_comparison.py`, qualified and left unchanged |
| Judge path | existing `RubricAssessorPort` (`rubric_assessment.py`); no second judge or port |
| Pairwise comparison, position swap, agreement, uncertainty, abstention | new `agent_design_search/pairwise_comparison.py::compare_blinded_pair` |

The only edit to existing code is the rename of `_score_one` to the public `score_submission` in `rubric_assessment.py`, so the new module reuses the exact outage handling (exception, no answer, invalid scores) of the rubric path.

Gap found: `blinded_comparison.py` only blinded single submissions. Nothing compared two arms, swapped positions or reported agreement. `assess_with_rubric` swaps order but discards the report on disagreement and gives no pairwise verdict.

## Criteria and evidence

Tests: `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_02_pairwise_comparison.py`.

| Criterion | Evidence |
|---|---|
| Comparator input has no arm identity or configuration field | `test_comparator_input_has_no_arm_identity_or_configuration` records every submission the judge actually received and walks its dump: keys are a fixed set, no arm id, execution ref, revision, agent or model string appears, and the label is an opaque `option-` token. Mutation: removing the token redaction in `blind_submission` makes it fail (arm id inside output text). |
| Position swap executed; disagreement is uncertainty | `test_position_swap_runs_both_orders_and_agreeing_orders_win` checks the judge call sequence covers both orders. `test_order_disagreement_is_reported_as_uncertainty_not_a_win` uses a position-biased judge: outcome `UNCERTAIN`, no winner, agreement 0.5, uncertainty 0.5. Mutation: judging one order only makes both fail. |
| Judge outage is abstention, never a default win | `test_judge_outage_is_abstention_never_a_default_win`: exception in either order, no answer, no answer in the swapped order only, and invalid scores each give `ABSTAINED`, no winner, no agreement and no uncertainty. Mutation: treating a failed order as a tie or as the other label fails it. |
| Verdicts carry uncertainty and agreement | Fields `agreement` and `uncertainty` on `PairwiseVerdict`, asserted in the win, tie and uncertain tests; `None` only when nothing was measured. |
| Order independence | `test_verdict_does_not_depend_on_argument_order`. |
| Protocol fidelity | the fake judges satisfy `RubricAssessorPort` (`test_judge_fake_satisfies_the_assessor_protocol`); the AUD-08 pyright witness stays green. |

Tests run: the new file, `test_adas_w3_selection.py` (existing blinding and rubric tests) and `test_w1_aud08_type_witness.py`. Results are in the PR description. No live model call is used; the judge is deterministic.

## Residuals

- The assessor port scores one submission per call, so the "pairwise" judgement is the comparison of two independently scored submissions in both call orders. A judge that sees both outputs in one prompt would need a new port and is not added here (no second judge). Position bias inside such a prompt is therefore not measurable by this module.
- Blinding removes known identity tokens only. Output that describes its origin in other words is not detected (stated in `blinded_comparison.py`).
- Two orders give agreement values 0.5 or 1.0 only; uncertainty is order sensitivity, not a statistical confidence interval.
- Advisory only: a verdict is not wired into selection here (W3-04 owns selection robustness).

## OQ-19: custody of the blinding map (proposal, not decided)

Proposal: persist no label-to-arm map in the ADAS archive. The label is `HMAC(salt, tenant, arm_id)`, so the selection side can recompute it from the per-run salt. Keep the salt on the selection side only, never in a comparator input, never in an archive record. Store a salt reference (not the salt) in the per-run report so an auditor with access to the secret store can resolve labels after the run; destroy the salt at run retention expiry to make labels permanently unlinkable. The judge side and any recorded verdict carry labels only. Decision remains with the Operator (OQ-19 stays `proposal`).
