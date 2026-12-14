# AHS-W3-02: blinded pairwise comparison

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W3-02; contracts C-PROD, AHE-I6; evidence V-PROD).
Requirements: RM section 9 W3 and section 7.3, TR section 7.4.
Status: `IMPLEMENTED_PENDING_QUALIFICATION`. Independent acceptance is not recorded here (H7). The first independent review returned FAIL; this revision answers it.

## Reuse decision

| Capability | Owner |
|---|---|
| Blinding of arm identity, configuration and order (keyed label, token redaction, digest check) | existing `agent_design_search/blinded_comparison.py`, extended (redaction) |
| Judge path | existing `RubricAssessorPort` (`rubric_assessment.py`, not edited). `PairwiseAssessorPort` in `pairwise_comparison.py` extends it with an optional `assess_pair(rubric, first, second)`; no second judge |
| Pairwise comparison, slot swap, agreement, uncertainty, abstention, usage reporting | new `agent_design_search/pairwise_comparison.py::compare_blinded_pair` |

`rubric_assessment.py` is deliberately untouched so that AHS-W3-03 (rubric accounting, same file) and this PR rebase without conflict. The optional method lives in a sub-protocol rather than on `RubricAssessorPort` itself, so existing single-submission assessors stay valid. Usage reporting goes through the assessor drain described in the Accounting row; an answer that reports usage to an assessor that cannot record it abstains as `usage_unrecordable`.

## Criteria and evidence

Tests: `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_02_pairwise_comparison.py`.

| Criterion | Evidence |
|---|---|
| Comparator input has no arm identity or configuration field | `test_comparator_input_has_no_arm_identity_or_configuration` walks both submissions of every `assess_pair` call actually made: fixed key set, no arm id, execution ref, revision, agent, model, prompt or route identifier, opaque `option-` labels. `test_model_prompt_agent_and_route_identifiers_are_redacted_from_output` and `test_a_short_identifier_is_redacted_as_a_whole_word_only` cover redaction of those references in output text. |
| Position swap executed | `test_position_swap_judges_both_slot_orders`: the judge is called with (A, B) then (B, A). The judge is stateless, so only the slot content can change its answer. |
| Disagreement is uncertainty | `test_a_stateless_slot_biased_judge_disagrees_and_is_uncertain`: a judge preferring slot A gives `UNCERTAIN`, no winner, agreement 0.5, uncertainty 0.5. The unbiased stateless judge agrees (win, agreement 1.0). |
| No swap claimed without capability | `test_an_assessor_without_pairwise_method_is_not_reported_as_swapped`: outcome `POSITION_SWAP_UNSUPPORTED`, no orders, no figures, no judge call. |
| Outage is abstention, never a default win | `test_judge_outage_is_abstention_and_stops_further_calls`: exception or no answer in the first or the second order gives `ABSTAINED`, no winner, no agreement or uncertainty, and no call after the failing one. |
| Verdicts carry uncertainty and agreement | fields on `PairwiseVerdict` (`advisory` is `Literal[True]`); `None` only when nothing was measured. |
| Redaction scope | References are split on `:` and `/` (`vendor/model-x` also redacts `model-x`); matching ignores case at every length; `blind_pair` redacts both outputs with the union of both arms' tokens, so a short generic id is never redacted in one arm only. Tests: `test_a_model_name_inside_a_slash_separated_reference_is_redacted`, `test_redaction_ignores_case_for_long_and_short_tokens`, `test_short_ids_are_redacted_in_both_arms_from_the_union_of_tokens`. |
| Neutral labels | `blind_pair` scopes labels to a caller-supplied unique `comparison_id`, so an arm has a different label in each comparison and a stateful judge cannot track the baseline (`test_labels_are_scoped_to_one_comparison`). |
| Answer type and verdict integrity | A non-`PairwiseAnswer` answer abstains inside the guarded call (`test_a_non_pairwise_answer_is_an_abstention`). `PairwiseVerdict` allows `winner_label` only for a win and binds the assessor ref and rubric id and revision (`test_a_winner_is_valid_only_for_a_win_among_the_compared_labels`, `test_the_verdict_binds_assessor_and_rubric_revision`). |
| Comparator entry point | `compare_blinded_pair` takes the raw arms, salt, dataset and a `comparison_id` and calls `blind_pair` itself; the judge only sees its output. The earlier entry point taking pre-blinded submissions is removed. All comparator tests go through it (`_compare`), so union redaction and per-comparison labels are exercised end to end (`test_the_comparator_blinds_itself_with_union_redaction_and_scoped_labels`). An arm without output abstains (`missing_output`) with no judge call. |
| comparison_id hygiene | Blank or whitespace ids are refused (`test_blank_comparison_ids_are_rejected`); a `ComparisonIdRegistry` (injectable, per tenant) refuses a reused id before any judge call (`test_a_reused_comparison_id_is_refused_by_the_registry`). Two different arms of the tenant are required (`test_a_comparison_needs_two_different_arms_of_one_tenant`). The claim is atomic (a lock, `test_concurrent_claims_of_one_id_succeed_exactly_once`) and is made only after blinding succeeds, so the `missing_output` abstention does not consume the id. Detection covers one registry's scope; ids reused across separate registries are not detected. |
| Verdict consistency | `winner_label` must be one of the compared `labels`; agreement and uncertainty are both present or both absent, add up to 1, and agree with the outcome (`test_a_winner_is_valid_only_for_a_win_among_the_compared_labels`, `test_agreement_and_uncertainty_must_be_consistent`). |
| Accounting | The comparator hands the usage a `PairwiseAnswer` reports to the assessor (`PairwiseUsageSink`); the assessor's `drain_model_usages` then feeds the W3-03 path (`ASSESSMENT_CALL` through the owner recorder, or the per-run charge when the accounting cannot record, exclusive). The comparator never records or charges itself, so nothing is counted twice. `PairwiseUsageLedger` is a ready-made ledger with the drain shape. Tests: `test_every_answered_call_reports_its_usage_through_the_assessor_drain` (one usage per call, satisfies the controller's drain protocol), `test_unknown_consumption_stays_unknown_not_zero`, `test_usage_recorded_before_an_outage_is_kept`, `test_spend_that_cannot_be_recorded_makes_the_answer_an_abstention`. The earlier optional `JudgeCallRecord` hook is removed. Usage reported to an assessor without a sink abstains as `usage_unrecordable` (`test_usage_without_a_sink_makes_the_answer_an_abstention`). |

Mutations checked by hand (each fails the tests): dropping the `/` split, the case-insensitivity, the token union, the label scope, the answer-type check and the winner validator; removing identity redaction; judging only one slot order; treating an outage as a non-abstention; calling the judge again after an outage.

Tests run: the new file, `test_adas_w3_selection.py` (existing blinding and rubric tests) and `test_w1_aud08_type_witness.py`. No live model call is used; judges are deterministic fakes matching the protocol signatures.

## Residuals

- Redaction threshold: tokens shorter than 3 characters (for example revision `1`) are not redacted because they cannot be told from content; tokens of 3 to 7 characters match as whole words; 8 and longer match anywhere; all case-insensitive. Within one `ComparisonIdRegistry` a `comparison_id` cannot repeat; callers using separate registries must keep ids unique themselves. A generic ref such as `model` would also mask that ordinary word in output. A real judge adapter implementing `assess_pair` is not part of this item; only the port and fakes exist.
- Marker signal: both outputs are redacted with the same token set, but a `[redacted]` marker still appears only in an output that contained an identifier; this is not equalised.
- Output that describes its origin in other words is not detected.
- Two orders give agreement 0.5 or 1.0 only; uncertainty is order sensitivity, not a statistical interval. More repetitions are not implemented.
- The controller does not itself call the pairwise comparator yet, so the end-to-end drain through `search_controller._account_model_calls` is shown at the protocol level only (the judge satisfies `_ModelUsageDrain`); a search path that uses the comparator is later work (W3-04).
- Advisory only: a verdict is not wired into selection (AHS-W3-04 owns it).

## OQ-19: custody of the blinding map (proposal, not decided)

Proposal: persist no label-to-arm map in the ADAS archive. The label is `HMAC(salt, tenant NUL arm_id NUL comparison_id)` (the comparison id part is present for comparator labels), so the selection side can recompute it from the per-run salt. Keep the salt on the selection side only, never in a comparator input, never in an archive record. Store a salt reference (not the salt) in the per-run report so an auditor with access to the secret store can resolve labels after the run; destroy the salt at run retention expiry to make labels permanently unlinkable. The judge side and any recorded verdict carry labels only. Decision remains with the Operator (OQ-19 stays `proposal`).
