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
| Per-run report (`SelectionReport`, 30.10), W1 and W3 builders, in-memory and `SQLiteSelectionReportStore` (30.11) | `selection_report.py` (new) |
| Default report emission (`report_store`), `AdasSelectionSettings.robustness` and `report_sink`; `selection_report_digest` and `robustness` in the sealed selection record | `search_controller.py` |

Compatibility: `ArmAssessment.findings` is left out of `decision_digest` while empty, and `selection_report_digest` is added to the selection record only when a report exists, so earlier sealed bundles and golden fixtures verify unchanged (the existing W3 and controller tests pass untouched).

## Behaviour

- Every controller search builds a per-run report and persists it through a default sink: `AgentDesignSearchController(report_store=...)` (default `InMemorySelectionReportStore`, readable as `controller.selection_reports`; `SQLiteSelectionReportStore` is the durable alternative; `AdasSelectionSettings.report_sink` overrides it). A search with W3 settings reports its W3 decision (`basis=w3_selection`); one without reports the W1 comparison outcome (`basis=w1_comparison`). The report carries the final search outcome, and for W3 its digest is sealed in the selection record (`selection_report_digest`). It is persisted only after the evidence bundle is sealed.
- Leakage: a candidate whose `proposal_inputs` contain a held-out reference is rejected whatever it scores. Matching is case-insensitive, folds separators and whitespace, is token-bounded, reads nested payload values, and ignores scenario ids shorter than 4 characters and payload texts shorter than 8. The controller supplies the draft rationale and the draft serialisation as proposal inputs.
- Unchecked leakage (no proposal inputs, or no held-out reference declared) is `LEAKAGE_UNCHECKED`, an `INSUFFICIENT` finding that abstains when `require_leakage_check` (default) is set. It is judged only for candidates that would be selected, so a candidate that cannot win does not force an abstention.
- Overfitting and noise are checked for every candidate that would be selected over the baseline, the advisory path (`gain == 0` with an advisory gain) included. Overfitting: the tuning improvement must be reproduced on the validation partition at `reproduction_ratio`, positively; supplied validation evidence is used even when `require_validation` is off.
- Noise: the improvement of the means over the main run plus repeat runs must exceed `noise_multiplier` times the larger sample standard deviation. Repeat runs must be independent (distinct `run_id` from the primary run and from each other, e.g. a different seed); duplicates leave the variance unmeasured, which abstains.
- A missing validation run or repeat runs is an `INSUFFICIENT` finding; when it leaves no improving candidate the decision is `INSUFFICIENT_EVIDENCE` (abstention). Unknown values stay None. Tuning and validation partitions sharing a scenario are refused.
- The `RobustnessPolicy` thresholds, validation dataset digest and a digest of the held-out references (no held-out content) are bound into the selection record under `robustness`.
- The pairwise comparator remains advisory and is not consulted by any robustness check.

## Acceptance map

Tests: `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_selection_robustness.py` (R) and `test_ahs_w3_04_controller_report.py` (C).

| Acceptance clause | Test |
|---|---|
| A tie keeps the baseline | R `test_tie_keeps_the_baseline` |
| Negative and adversarial results feed the per-run report | R `test_negative_and_adversarial_results_feed_the_report`; C `test_default_search_without_settings_persists_a_report` |
| Mandatory failure is never selected | R `test_mandatory_failure_is_never_selected_even_when_it_scores_higher` |
| Permuting candidate order changes nothing | R `test_permuting_candidate_order_does_not_change_selection_or_report` (two equally good winners, tie broken, every seventh of the 120 orders: selection, decision digest, report digest) |
| Insufficient evidence abstains or falls back | R `test_insufficient_evidence_abstains`, `test_unchecked_leakage_abstains_instead_of_passing`, `test_non_independent_repeat_runs_leave_variance_unmeasured`, `test_relaxed_policy_without_robustness_evidence_falls_back_to_a_plain_selection` |
| Seeded leakage rejected with reason | R `test_seeded_leakage_candidate_is_rejected_with_reason`, `test_explicit_held_out_marker_is_a_leak`, `test_leakage_matching_is_normalised_and_token_bounded` |
| Seeded overfitting rejected with reason | R `test_seeded_overfitting_candidate_is_rejected_with_reason`, `test_supplied_validation_evidence_is_used_even_when_not_required` |
| Seeded noise-only rejected with reason | R `test_seeded_noise_only_candidate_is_rejected_with_reason` |
| Advisory-admitted candidate is checked too | R `test_candidate_admitted_by_the_advisory_path_is_also_checked` |
| Every search emits a report by default | C `test_default_search_without_settings_persists_a_report`, `test_injected_store_replaces_the_default` |
| Report lists every candidate with outcome and reason | R `test_report_lists_every_arm_with_outcome_and_reason`; C `test_w3_report_is_sealed_in_the_bundle_and_persisted_after_sealing` |
| Report retrievable after restart | R `test_report_round_trips_after_restart`, `test_stored_report_is_write_once_and_tamper_evident` (value tamper: digest error; key tamper: schema error) |
| Earlier digests reproducible; thresholds bound | R `test_decision_digest_is_unchanged_without_robustness`, `test_selection_record_adds_report_digest_only_when_given`, `test_selection_record_binds_the_robustness_thresholds` |

Also run and green: `test_adas_w3_selection.py`, the W3-01, W3-02 and W3-03 tests, `test_search_controller.py`, `test_search_controller_wiring.py`, `test_search_controller_gaps.py`, `test_w1_gap_closure.py`, `test_w1_aud08_type_witness.py`, the W3-03 integration test. ruff clean on the touched paths; pyright reports no new error (the two remaining reports are in untouched code: a set of `EvalRevisionRef` in `candidate_selection.py`, and `search_controller.py` near line 1456).

## Residuals

- The controller evaluates one candidate on the tuning dataset only. It does not yet produce a validation run or repeat runs, so a `RobustnessPolicy` on `AdasSelectionSettings` with the default `require_validation`/`require_variance` abstains; a controller-side evidence supplier is open work.
- Leakage detection is normalised token containment of declared held-out references; paraphrased or semantically equivalent leakage is not detected.
- The default report store is in memory and is lost with the process; durable retention needs an injected `SQLiteSelectionReportStore`. It is not yet part of the Execution or Memory owner storage path.
- A report is built only for a search that reaches the evaluation; a search that fails or is cancelled before it has no comparison to report.
- The report is persisted after the evidence is sealed; a persistence failure is logged and does not undo the sealed evidence, so a failing sink can leave a sealed bundle whose `selection_report_digest` has no stored report.
- Overfitting and noise use the first prioritised criterion only; the thresholds are defaults, not calibrated against measured data.
- Overfitting and noise checks need an acceptable baseline; with a failing baseline only the leakage coverage applies.
- W3-03 enforces rubric-version mixing at function level only (inherited).
- Independent qualification (H7) and a V-PROD run are not performed here.
