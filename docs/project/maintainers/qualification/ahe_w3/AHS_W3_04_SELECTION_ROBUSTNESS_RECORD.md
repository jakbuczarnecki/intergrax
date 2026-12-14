# AHS-W3-04: selection robustness and per-run report

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W3-04; contracts C-PROD, AHE-I8; evidence V-PROD).
Requirements: RM section 9 W3 and section 12; PS 30.8, 30.10, 30.11.
Status: `IMPLEMENTED_PENDING_QUALIFICATION`. Independent acceptance is not recorded here (H7).

## Reuse decision

Selection stays in `agent_design_search/candidate_selection.py` (`select_among_candidates`); there is no second path. Gates, the order-free ranking (candidates sorted by keyed blinded label), the baseline-on-tie rule and the explicit abstention already existed (W3-01..W3-03). Added:

| Piece | Where |
|---|---|
| Leakage, overfitting and noise checks, `RobustnessPolicy`, reason records (`RobustnessFinding`) | `selection_robustness.py` (new) |
| Optional evidence on `ArmEvidence`: `validation_run`, `repeat_runs`, `proposal_inputs` | `multi_criteria.py` |
| `robustness=` argument, `ArmStatus.ROBUSTNESS_REJECTED`, `ArmAssessment.findings` | `candidate_selection.py` |
| Per-run report (`SelectionReport`, 30.10) and `SQLiteSelectionReportStore` (30.11) | `selection_report.py` (new) |
| `AdasSelectionSettings.robustness` and `report_sink`; `selection_report_digest` in the sealed selection record | `search_controller.py` |

Compatibility: `ArmAssessment.findings` is left out of `decision_digest` while empty, and `selection_report_digest` is added to the selection record only when a report exists, so earlier sealed bundles and golden fixtures verify unchanged (the existing W3 and controller tests pass untouched).

## Behaviour

- Leakage: a candidate whose `proposal_inputs` (configuration or proposal input text) contain a held-out reference (validation scenario id, input text of at least 8 characters, dataset digest, or an explicit marker) is rejected whatever it scores.
- Overfitting: a candidate that improves on the tuning data (first prioritised criterion) must reproduce at least `reproduction_ratio` of that improvement on the validation partition, and the validation improvement must be positive.
- Noise: the improvement of the means over the main run plus repeat runs must exceed `noise_multiplier` times the larger sample standard deviation.
- A missing validation run or missing repeat runs is an `INSUFFICIENT` finding; when it leaves no improving candidate the decision is `INSUFFICIENT_EVIDENCE` (abstention). Unknown values stay None. Tuning and validation partitions sharing a scenario are refused.
- The pairwise comparator remains advisory and is not consulted by any robustness check.

## Acceptance map

Tests: `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_selection_robustness.py` (R) and `test_ahs_w3_04_controller_report.py` (C).

| Acceptance clause | Test |
|---|---|
| A tie keeps the baseline | R `test_tie_keeps_the_baseline` |
| Negative and adversarial results feed the per-run report | R `test_negative_and_adversarial_results_feed_the_report` |
| Mandatory failure is never selected | R `test_mandatory_failure_is_never_selected_even_when_it_scores_higher` |
| Permuting candidate order changes nothing | R `test_permuting_candidate_order_does_not_change_selection_or_report` (all 24 orders: selection, decision digest, report digest) |
| Insufficient evidence abstains or falls back | R `test_insufficient_evidence_abstains` (validation and variance), `test_relaxed_policy_without_robustness_evidence_falls_back_to_a_plain_selection` |
| Seeded leakage rejected with reason | R `test_seeded_leakage_candidate_is_rejected_with_reason`, `test_explicit_held_out_marker_is_a_leak` |
| Seeded overfitting rejected with reason | R `test_seeded_overfitting_candidate_is_rejected_with_reason` |
| Seeded noise-only rejected with reason | R `test_seeded_noise_only_candidate_is_rejected_with_reason` |
| Report lists every candidate with outcome and reason | R `test_report_lists_every_arm_with_outcome_and_reason`; C `test_search_emits_a_sealed_report_and_records_its_digest` |
| Report retrievable after restart | R `test_report_round_trips_after_restart`, `test_stored_report_is_write_once_and_tamper_evident` |
| Earlier digests reproducible | R `test_decision_digest_is_unchanged_without_robustness`, `test_selection_record_adds_report_digest_only_when_given` |

Also run and green: `test_adas_w3_selection.py`, the W3-01, W3-02 and W3-03 tests, `test_search_controller_wiring.py`, `test_search_controller_gaps.py`, `test_w1_aud08_type_witness.py`, the W3-03 integration test. ruff clean; pyright reports no new error (the two remaining reports are in untouched code: a set of `EvalRevisionRef` in `candidate_selection.py`, and `search_controller.py` near line 1413).

## Residuals

- The controller evaluates one candidate on the tuning dataset only. It does not yet produce a validation run, repeat runs or `proposal_inputs`, so a `RobustnessPolicy` set on `AdasSelectionSettings` with the default `require_validation`/`require_variance` abstains; a controller-side evidence supplier is open work.
- Leakage detection is textual containment of declared held-out references; paraphrased leakage is not detected.
- Overfitting and noise use the first prioritised criterion only; the thresholds (`reproduction_ratio` 0.5, `noise_multiplier` 2.0) are defaults, not calibrated against measured data.
- Overfitting and noise checks need an acceptable baseline; with a failing baseline only the leakage check applies.
- W3-03 enforces rubric-version mixing at function level only (inherited).
- Report persistence is a standalone SQLite store; it is not yet part of the Execution or Memory owner storage path.
- Independent qualification (H7) and a V-PROD run are not performed here.
