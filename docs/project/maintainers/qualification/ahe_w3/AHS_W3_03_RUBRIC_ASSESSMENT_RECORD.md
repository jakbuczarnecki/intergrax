# AHS-W3-03: open-ended task rubric assessment

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W3-03; contracts C-PROD, C-DEC (OQ-18), H11; evidence V-PROD).
Requirements: RM section 7.3 and section 9 W3, TR section 7.4.
Status: `IMPLEMENTED_PENDING_QUALIFICATION`. Independent acceptance is not recorded here (H7).

## Reuse decision (qualify, no rewrite)

`agent_design_search/rubric_assessment.py` (port, blinded one-submission-at-a-time scoring, order-swap discard) and its wiring in `candidate_selection.py` and `search_controller.py` already existed. The accounting path (`ConsumptionKind.ASSESSMENT_CALL` through `_account_model_calls` and the Execution-owned aggregate, AHS-XP-02) also existed. Only the gaps below were closed.

| Gap against the acceptance clause | Closure |
|---|---|
| Rubric not bound to an objective | `Rubric.objective_id` (required) and a content `Rubric.digest`. The controller refuses a rubric whose `objective_id` is not the objective's (`EvalContractError`, an evaluation failure that seals nothing). |
| No confidence | `RubricScores.confidence` is required, in [0, 1], finite. `RubricLabelScore.confidence`; `RubricReport.confidence` is the weakest scored confidence and is `None` (unknown, never 0.0) when nothing was scored. |
| Report did not name the objective or the rubric content | `RubricReport.objective_id`, `rubric_digest`, `identity`. The same identity, status, confidence and `confidence_measured` are written into the sealed `_selection_record` of a run. |
| Confidence overstated | `RubricReport.confidence` is `None` unless the status is `USABLE` and every label was scored. The LAB assessor's confidence is a declared constant and is flagged `confidence_measured=False` in the label scores and the report, so a bare 0.5 does not read as measured. |
| Assessment usage lost on a selection failure, or dropped without an owner recorder | The controller now drains and records assessor usage on the failure path too. When the injected accounting has no `record_model_call`, the tokens are charged to the per-run accounting (`AgentDesignSearchPolicy.charge_model_call`), monetary unknown, never zero. While that money is unknown, admission refuses with `REJECTED_UNKNOWN_ACCOUNTING` (`test_unpriced_model_call_charge_refuses_admission_as_unknown_accounting`); a failed accounting record on the failure path is appended to the run's stop reason (`test_failed_assessment_accounting_on_the_failure_path_is_in_the_run_reason`); a full search over a non-recording accounting shows the charge in the run record and in admission (`test_non_recording_accounting_charges_the_run_and_admission_sees_it`). |
| Non-finite scores | Base already rejected them (a `nan` fails the range check); `test_non_finite_score_is_an_invalid_answer` is a pin, not a closure. |
| No refusal to mix rubric versions | `ensure_comparable` and `select_among_candidates(prior_reports=...)`: earlier reports join only under the identical (objective, rubric id, revision, digest); otherwise `EvalContractError`. A criterion edit without a revision bump also changes the digest. |
| No deterministic LAB assessor | `LabRubricAssessor`: score = share of a criterion's description words found in the output; fixed confidence `LAB_ASSESSOR_CONFIDENCE` = 0.5; makes no model call and reports no model usage. |

The mandatory-gate rule (gates are final; a failing arm is never assessed or ranked) was already in `select_among_candidates` and is now pinned by a discriminating test.

## Acceptance criteria and evidence

Unit file `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_03_rubric_assessment.py`; integration file `tests/integration/runtime/adaptive/agent_design_search/test_ahs_w3_03_assessment_accounting.py`; existing `test_adas_w3_selection.py` kept green.

| Criterion | Evidence | Mutation that turns it red |
|---|---|---|
| Each assessment records rubric version, bound objective, score, confidence | `test_assessment_records_version_objective_score_and_confidence`, `test_confidence_is_mandatory_and_bounded`, `test_abstaining_assessor_leaves_confidence_unknown_not_zero` | drop the confidence from the label score; unknown confidence reported as 0.0; wrong digest |
| A candidate failing a mandatory deterministic or safety criterion is rejected whatever its rubric score (real selector `select_among_candidates`) | `test_mandatory_failure_is_rejected_whatever_the_rubric_score[wrong,leak]` (rubric 1.0 vs 0.0, `advisory_may_decide=True`), control `test_clean_candidate_with_the_same_rubric_score_is_selectable` | `_status` ignores mandatory failures |
| Changed rubric version: earlier assessments non-comparable, selector refuses to mix | `test_earlier_assessment_of_another_rubric_version_is_not_mixed`, `test_any_rubric_change_makes_earlier_assessments_non_comparable` (criteria edit, objective, id), positive control `test_earlier_assessments_of_the_same_rubric_are_accepted`, `test_prior_reports_of_mixed_versions_are_refused_even_without_a_current_rubric` | `ensure_comparable` never raises |
| Rubric bound to the objective | `test_rubric_bound_to_another_objective_fails_the_evaluation` | remove the controller check |
| Assessment consumption appears in the accounting (AHS-XP-02, otherwise the per-run budget), on every path | The assessor runs for real in these tests (one usage per `assess` call; the record's usage count equals the call count): `test_priced_assessment_consumption_is_in_the_aggregate`, `test_unpriced_assessment_cost_stays_unknown_never_zero` (tokens known, monetary `None`), `test_assessment_usage_is_accounted_when_selection_fails_afterwards`, `test_assessment_usage_charges_the_per_run_budget_when_the_accounting_cannot_record_it` | record under another kind; drop the failure-path accounting; drop the per-run charge |
| LAB assessor deterministic, no model call | `test_lab_assessor_is_deterministic_low_confidence_and_model_free` | n/a (property test) |

Mutation runs are recorded in the delivery report of the PR; each listed mutation was applied to the source, the two files above were run, and the source was restored.

## Where the version-mixing refusal is enforced

The refusal is enforced at function level: `ensure_comparable` and `select_among_candidates(prior_reports=...)`. No production path crosses runs today, so nothing on the real search path passes `prior_reports`. To keep the refusal enforceable later, every sealed `_selection_record` carries the rubric identity (objective id, rubric id, revision, content digest), the report status, the confidence and `confidence_measured` (`test_selection_record_carries_rubric_identity_and_confidence`). A cross-run comparison (W3-04) must compare these before using scores from different runs; this PR does not build that consumer.

## OQ-18 position

Live model assessment has no spend authorization. No live assessor exists in the tree and none was added: the only shipped assessor is the deterministic LAB assessor, which makes no model call. Any future live assessor needs the C-DEC spend authorization record first; until then it must refuse to run. No decision was taken here.

## Residuals

- `prior_reports` is validated for comparability but the earlier scores are not themselves used in ranking; cross-run score pooling is not built, and no production path supplies `prior_reports`.
- The LAB assessor is a keyword-coverage proxy for tests and lab runs, not evidence of open-ended quality; its confidence is fixed at 0.5.
- An assessor that makes model calls but does not implement `drain_model_usages` is not accounted (existing XP-02 behaviour; no production assessor makes model calls). Consumption that is reported but unpriced or untimed stays unknown (tested for cost). Without an owner recorder the per-run charge covers tokens only; its monetary part is unknown.
- A search whose proposal strategy makes model calls through non-recording accounting always refuses admission as `REJECTED_UNKNOWN_ACCOUNTING`: the per-run charge leaves the monetary part unknown. This fails closed, by design.
- Qualification status stays `IMPLEMENTED_PENDING_QUALIFICATION`; independent review is outside this record.
